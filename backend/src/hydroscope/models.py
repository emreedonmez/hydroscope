import json
import pickle
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import SHA256, Dataset, sha256, write_json
from .features import COLUMNS, columns_for
from .schema import ARTIFACTS, SEED, TARGETS
from .splits import Split, make_split, selection_folds

FAMILIES = ("dummy", "logistic", "forest", "histogram", "mlp")
BUNDLE = ARTIFACTS / "models.joblib"
MANIFEST = ARTIFACTS / "models.json"
MIN_PROBABILITY = 1e-9


@dataclass(frozen=True)
class Preprocessing:
    imputation: str = "median"
    variance_threshold: float = 1e-12
    standardize: bool = True


def estimator(
    family: str, preprocessing: Preprocessing = Preprocessing(), parameters: dict | None = None
) -> Pipeline:
    algorithms = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(C=0.8, max_iter=800),
        "forest": RandomForestClassifier(
            n_estimators=64, max_features="sqrt", min_samples_leaf=2, n_jobs=1, random_state=SEED
        ),
        "histogram": HistGradientBoostingClassifier(
            max_iter=85, max_leaf_nodes=15, learning_rate=0.1, random_state=SEED
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(32,),
            alpha=0.02,
            solver="lbfgs",
            max_iter=700,
            random_state=SEED,
        ),
    }
    model = algorithms[family]
    if parameters:
        model.set_params(**parameters)
    return Pipeline(
        [
            ("simpleimputer", SimpleImputer(strategy=preprocessing.imputation)),
            ("variancethreshold", VarianceThreshold(threshold=preprocessing.variance_threshold)),
            ("standardscaler", StandardScaler() if preprocessing.standardize else "passthrough"),
            (type(model).__name__.lower(), model),
        ]
    )


def selection_scores(
    family: str,
    x: np.ndarray,
    y: np.ndarray,
    classes: tuple[int, ...],
    folds: list[tuple[np.ndarray, np.ndarray]],
    preprocessing: Preprocessing,
    parameters: dict | None = None,
) -> list[float]:
    scores = []
    for fit, validation in folds:
        model = estimator(family, preprocessing, parameters).fit(x[fit], y[fit])
        scores.append(
            float(
                f1_score(
                    y[validation],
                    model.predict(x[validation]),
                    labels=classes,
                    average="macro",
                )
            )
        )
    return scores


def scale_probabilities(p: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(np.log(np.clip(p, MIN_PROBABILITY, 1)) / temperature, axis=1)


def fit_temperature(p: np.ndarray, y: np.ndarray, classes: tuple[int, ...]) -> float:
    indexes = np.searchsorted(classes, y)
    if set(y) != set(classes):
        raise ValueError("Calibration partition lacks a class")
    if np.array_equal(p, np.broadcast_to(p[0], p.shape)):
        return 1.0

    def loss(log_temperature: float) -> float:
        scaled = scale_probabilities(p, float(np.exp(log_temperature)))
        return float(-np.log(scaled[np.arange(len(y)), indexes]).mean())

    result = minimize_scalar(loss, bounds=(-2.3, 2.3), method="bounded")
    if not result.success:
        raise ValueError("Temperature fitting did not converge")
    return float(np.exp(result.x)) if result.fun < loss(0) else 1.0


@dataclass
class Calibrated:
    model: Pipeline
    temperature: float

    def predict(self, x: np.ndarray, calibrated: bool = True) -> np.ndarray:
        raw = self.model.predict_proba(x)
        return scale_probabilities(raw, self.temperature if calibrated else 1.0)


@dataclass
class Registry:
    selected: dict[str, str]
    models: dict[int, dict[str, Calibrated]]
    candidates: dict[str, dict[str, Calibrated]]
    priors: dict[str, np.ndarray]
    reference: np.ndarray
    scale: np.ndarray
    reference_predictions: dict[int, dict[str, np.ndarray]]
    training_stats: dict[str, dict]

    def predict(self, mask: int, x: np.ndarray) -> dict[str, np.ndarray]:
        if x.ndim != 2 or x.shape[1] != len(columns_for(mask)):
            raise ValueError("Input dimensions do not match the observed mask")
        if mask == 0:
            return {
                target: np.broadcast_to(p, (len(x), len(p))) for target, p in self.priors.items()
            }
        return {target: model.predict(x) for target, model in self.models[mask].items()}


def _fit(
    family: str, x: np.ndarray, y: np.ndarray, classes, train, cal, preprocessing: Preprocessing
) -> tuple[Calibrated, float]:
    start = perf_counter()
    model = estimator(family, preprocessing).fit(x[train], y[train])
    if tuple(model.classes_) != classes:
        raise ValueError("Model class order does not match the documented schema")
    temp = fit_temperature(model.predict_proba(x[cal]), y[cal], classes)
    return Calibrated(model, temp), perf_counter() - start


def train_registry(
    x: np.ndarray,
    labels: np.ndarray,
    split: Split,
    *,
    fixed_families: dict[str, str] | None = None,
    all_masks: bool = True,
    preprocessing: Preprocessing = Preprocessing(),
) -> Registry:
    train, cal, policy = (split.rows[name] for name in ("train", "calibration", "policy"))
    selected = {}
    candidates: dict[str, dict[str, Calibrated]] = {}
    models: dict[int, dict[str, Calibrated]] = {15: {}}
    priors = {}
    stats: dict[str, dict] = {}
    folds = selection_folds(split, labels, blocked=split.size > 1) if fixed_families is None else []
    with threadpool_limits(limits=1):
        for index, (target, classes) in enumerate(TARGETS.items()):
            y = labels[:, index]
            candidates[target] = {}
            stats[target] = {}
            for family in FAMILIES if fixed_families is None else (fixed_families[target],):
                scores = selection_scores(family, x, y, classes, folds, preprocessing)
                fitted, elapsed = _fit(family, x, y, classes, train, cal, preprocessing)
                candidates[target][family] = fitted
                stats[target][family] = {
                    "validation_macro_f1": float(np.mean(scores)) if scores else None,
                    "training_and_calibration_seconds": elapsed,
                    "artifact_bytes": len(pickle.dumps(fitted, protocol=5)),
                    "temperature": fitted.temperature,
                    "estimator_parameters": fitted.model.steps[-1][1].get_params(),
                }
            selected[target] = (
                fixed_families[target]
                if fixed_families is not None
                else max(FAMILIES, key=lambda family: stats[target][family]["validation_macro_f1"])
            )
            print(f"{target}: selected {selected[target]}", flush=True)
            models[15][target] = candidates[target][selected[target]]
            counts = np.array([(y[train] == c).sum() + 1 for c in classes])
            priors[target] = counts / counts.sum()
        if all_masks:
            for mask in range(1, 15):
                subset = x[:, columns_for(mask)]
                models[mask] = {
                    target: _fit(
                        selected[target], subset, labels[:, j], classes, train, cal, preprocessing
                    )[0]
                    for j, (target, classes) in enumerate(TARGETS.items())
                }
        scale = x[train].std(axis=0)
        registry = Registry(
            selected,
            models,
            candidates,
            priors,
            x[policy].copy(),
            np.where(scale > 1e-9, scale, 1),
            {},
            stats,
        )
        registry.reference_predictions = {
            mask: registry.predict(mask, registry.reference[:, columns_for(mask)])
            for mask in registry.models
        }
    return registry


def save(registry: Registry, split: Split, data: Dataset, preprocessing: Preprocessing) -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    staging = BUNDLE.with_suffix(".tmp")
    joblib.dump(registry, staging, compress=3, protocol=5)
    staging.replace(BUNDLE)
    manifest = {
        "format": 1,
        "dataset": SHA256,
        "bundle_sha256": sha256(BUNDLE),
        "bundle_size": BUNDLE.stat().st_size,
        "python": platform.python_version(),
        "software": {
            name: version(name)
            for name in ("hydroscope", "numpy", "scipy", "scikit-learn", "joblib")
        },
        "features": COLUMNS,
        "preprocessing": asdict(preprocessing),
        "seed": SEED,
        "selected": registry.selected,
        "training": registry.training_stats,
        "split": split.manifest(data.profile),
    }
    write_json(MANIFEST, manifest)
    return manifest


def load_registry(path: Path = BUNDLE) -> tuple[Registry, dict]:
    if path.resolve() != BUNDLE.resolve():
        raise ValueError("The registry accepts only the application-owned model path")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if (
        manifest["format"] != 1
        or manifest["dataset"] != SHA256
        or tuple(manifest["features"]) != COLUMNS
        or manifest["bundle_sha256"] != sha256(path)
        or any(version(name) != installed for name, installed in manifest["software"].items())
    ):
        raise ValueError("Local model manifest, dependency versions or bundle hash mismatch")
    return joblib.load(path), manifest


def train(preprocessing: Preprocessing = Preprocessing()) -> None:
    data = Dataset()
    split = make_split(data.profile)
    registry = train_registry(data.features, data.profile, split, preprocessing=preprocessing)
    manifest = save(registry, split, data, preprocessing)
    print(f"Saved model bundle {manifest['bundle_sha256'][:12]}")
