from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .schema import SEED, TARGETS

PARTITIONS = ("train", "calibration", "policy", "test")


@dataclass(frozen=True)
class Split:
    rows: dict[str, np.ndarray]
    block: np.ndarray
    size: int
    excluded: np.ndarray

    def manifest(self, labels: np.ndarray) -> dict:
        return {
            "block_size": self.size,
            "seed": SEED,
            "partitions": {name: ids.tolist() for name, ids in self.rows.items()},
            "excluded": self.excluded.tolist(),
            "support": {
                name: {
                    target: {str(c): int((labels[ids, j] == c).sum()) for c in values}
                    for j, (target, values) in enumerate(TARGETS.items())
                }
                for name, ids in self.rows.items()
            },
        }


def supported(labels: np.ndarray, ids: np.ndarray) -> bool:
    return all(set(labels[ids, i]) == set(classes) for i, classes in enumerate(TARGETS.values()))


def make_split(labels: np.ndarray, size: int = 25, reserved: np.ndarray | None = None) -> Split:
    ids = np.arange(len(labels))
    block = ids // size
    blocks = np.unique(block)
    random = np.random.default_rng(SEED)
    count = len(blocks)
    limits = np.rint(np.array([0.55, 0.70, 0.85]) * count).astype(int)
    for _ in range(128):
        order = random.permutation(blocks)
        partition = np.empty(count, dtype=int)
        for j, group in enumerate(np.split(order, limits)):
            partition[group] = j
        assignment = partition[block].copy()
        if reserved is not None:
            assignment[np.isin(block, np.unique(block[reserved]))] = 4
        boundary = np.flatnonzero(assignment[:-1] != assignment[1:])
        valid = np.ones(len(ids), dtype=bool)
        valid[np.r_[boundary, boundary + 1]] = False
        rows = {name: ids[valid & (assignment == j)] for j, name in enumerate(PARTITIONS)}
        required = PARTITIONS if reserved is None else PARTITIONS[:3]
        if all(supported(labels, rows[name]) for name in required):
            if reserved is not None:
                rows["test"] = np.intersect1d(reserved, ids[valid & (assignment == 4)])
            return Split(rows, block, size, np.setdiff1d(ids, np.concatenate(list(rows.values()))))
    raise ValueError(f"No supported split found for {size}-row blocks")


def selection_folds(
    split: Split, labels: np.ndarray, blocked: bool = True
) -> list[tuple[np.ndarray, np.ndarray]]:
    ids = split.rows["train"]
    groups = split.block[ids] if blocked else ids
    splitter = GroupShuffleSplit(n_splits=48, test_size=0.25, random_state=SEED)
    folds = []
    for fit, validation in splitter.split(ids, groups=groups):
        fit_ids, validation_ids = ids[fit], ids[validation]
        if blocked:
            adjacent = np.isin(np.r_[fit_ids - 1, fit_ids + 1], validation_ids).reshape(2, -1)
            fit_ids = fit_ids[~adjacent.any(axis=0)]
        if supported(labels, fit_ids) and supported(labels, validation_ids):
            folds.append((fit_ids, validation_ids))
        if len(folds) == 2:
            return folds
    raise ValueError("Insufficient train-only selection folds")


def random_comparison(labels: np.ndarray) -> Split:
    ids = np.arange(len(labels))
    combo = np.unique(labels[:, :4], axis=0, return_inverse=True)[1]
    train, rest = train_test_split(ids, test_size=0.45, random_state=SEED, stratify=combo)
    cal, rest = train_test_split(rest, test_size=2 / 3, random_state=SEED, stratify=combo[rest])
    policy, test = train_test_split(rest, test_size=0.5, random_state=SEED, stratify=combo[rest])
    rows = dict(zip(PARTITIONS, [train, cal, policy, test], strict=True))
    if not all(supported(labels, rows[name]) for name in PARTITIONS):
        raise ValueError("Joint-class stratification lacks marginal support")
    return Split(rows, ids, 1, np.empty(0, dtype=int))
