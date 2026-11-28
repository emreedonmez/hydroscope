"""Shared evidence schema for recorded-system experiments."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Dataset
from .features import columns_for
from .models import Calibrated, fit_temperature, load_registry
from .schema import COSTS, NORMAL, SEED, SEVERE, TARGETS


@dataclass(frozen=True)
class Target:
    name: str
    labels: tuple[str, ...]
    severity: tuple[int, ...]


@dataclass(frozen=True)
class System:
    name: str
    groups: tuple[str, ...]
    prices: tuple[int, ...]
    columns: tuple[tuple[int, ...], ...]
    targets: tuple[Target, ...]

    @property
    def full_mask(self) -> int:
        return (1 << len(self.groups)) - 1

    def price(self, mask: int) -> int:
        return sum(price for index, price in enumerate(self.prices) if mask & (1 << index))


@dataclass(frozen=True)
class Observed:
    mask: int
    features: np.ndarray
    probabilities: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class Evidence:
    system: System
    case_ids: np.ndarray
    features: np.ndarray
    predict: Callable[[int, np.ndarray], tuple[np.ndarray, ...]]
    predictions: dict[int, tuple[np.ndarray, ...]] | None = None

    def cached(self) -> "Evidence":
        # Batch models once. Policies receive only the entry for their acquired mask.
        table = {
            mask: self.predict(mask, self.features[:, columns])
            for mask, columns in enumerate(self.system.columns)
        }
        return replace(self, predictions=table)

    def observe(self, rows: np.ndarray, mask: int) -> Observed:
        columns = self.system.columns[mask]
        values = self.features[np.ix_(rows, columns)]
        p = (
            self.predict(mask, values)
            if self.predictions is None
            else tuple(item[rows] for item in self.predictions[mask])
        )
        return Observed(mask, values, p)


@dataclass(frozen=True)
class Corpus:
    system: System
    features: np.ndarray
    labels: np.ndarray
    blocks: np.ndarray
    partitions: dict[str, np.ndarray]
    fingerprint: str
    model_id: str
    predict: Callable[[int, np.ndarray], tuple[np.ndarray, ...]]
    legacy_reference: np.ndarray | None = None

    def evidence(self, partition: str) -> Evidence:
        ids = self.partitions[partition]
        return Evidence(self.system, ids, self.features[ids], self.predict)


def study_partitions(parts: dict[str, np.ndarray], blocks: np.ndarray) -> dict[str, np.ndarray]:
    primary = {name: np.asarray(rows, dtype=int) for name, rows in parts.items()}
    groups = np.unique(blocks[primary["policy"]])
    if len(groups) < 3:
        raise ValueError("At least three independent policy-development groups are required")
    order = np.random.default_rng(SEED + 2).permutation(groups)
    for name, subset in zip(
        ("reference", "selection", "conformal"), np.array_split(order, 3), strict=True
    ):
        primary[name] = primary["policy"][np.isin(blocks[primary["policy"]], subset)]
    validate_partitions(primary, blocks)
    return primary


def validate_partitions(parts: dict[str, np.ndarray], blocks: np.ndarray) -> None:
    seen_groups = set()
    for name in ("train", "calibration", "reference", "selection", "conformal", "test"):
        ids = parts[name]
        groups = set(blocks[ids])
        if not groups or len(ids) != len(set(ids)) or groups & seen_groups:
            raise ValueError(f"Partition {name} is empty, duplicated or shares a group")
        seen_groups |= groups


def uci_corpus() -> Corpus:
    data = Dataset()
    registry, manifest = load_registry()
    system = System(
        "uci",
        tuple(COSTS),
        tuple(COSTS.values()),
        tuple(columns_for(mask) for mask in range(16)),
        tuple(
            Target(
                name,
                tuple(str(label) for label in labels),
                tuple(
                    0 if value == NORMAL[name] else 2 if value == SEVERE[name] else 1
                    for value in labels
                ),
            )
            for name, labels in TARGETS.items()
        ),
    )
    blocks = np.arange(len(data.profile)) // manifest["split"]["block_size"]
    parts = study_partitions(manifest["split"]["partitions"], blocks)
    labels = np.column_stack(
        [
            np.searchsorted(codes, data.profile[:, index])
            for index, codes in enumerate(TARGETS.values())
        ]
    )

    def predict(mask, x):
        table = registry.predict(mask, x)
        return tuple(table[name] for name in TARGETS)

    return Corpus(
        system,
        data.features,
        labels,
        blocks,
        parts,
        manifest["dataset"],
        manifest["bundle_sha256"],
        predict,
        registry.scale,
    )


def fit_mask_models(
    system: System,
    x: np.ndarray,
    labels: np.ndarray,
    train: np.ndarray,
    calibration: np.ndarray | None,
) -> Callable[[int, np.ndarray], tuple[np.ndarray, ...]]:
    priors = []
    models: dict[int, list[Calibrated]] = {}
    for index, target in enumerate(system.targets):
        counts = np.bincount(labels[train, index], minlength=len(target.labels)) + 1
        priors.append(counts / counts.sum())
    for mask in range(1, system.full_mask + 1):
        columns = system.columns[mask]
        models[mask] = []
        for index, target in enumerate(system.targets):
            y = labels[:, index]
            codes = tuple(range(len(target.labels)))
            fitted = make_pipeline(StandardScaler(), LogisticRegression(C=0.8, max_iter=600))
            fitted.fit(x[np.ix_(train, columns)], y[train])
            if tuple(fitted.classes_) != codes:
                raise ValueError(f"{target.name} loses a class in training")
            temperature = (
                1.0
                if calibration is None
                else fit_temperature(
                    fitted.predict_proba(x[np.ix_(calibration, columns)]), y[calibration], codes
                )
            )
            models[mask].append(Calibrated(fitted, temperature))

    def predict(mask, observed):
        if mask == 0:
            return tuple(np.broadcast_to(p, (len(observed), len(p))) for p in priors)
        return tuple(model.predict(observed) for model in models[mask])

    return predict
