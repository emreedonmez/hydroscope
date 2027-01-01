"""Equal-cost batch scheduling with a fixed, training-only classifier family."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from .features import columns_for
from .schema import BITS, COSTS, SEED, SEVERE, TARGETS
from .splits import Split

QUOTAS = (0, 25, 50, 75, 100)
CANDIDATES = ("temperature", "flow_power")


def schedule(scores: np.ndarray, quota: int, *, ranked: bool) -> np.ndarray:
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Expected finite pressure scores")
    if not 0 <= quota <= len(scores):
        raise ValueError("Invalid quota")
    selected = np.zeros(len(scores), dtype=bool)
    if quota:
        order = (
            np.argsort(-scores, kind="stable")[:quota]
            if ranked
            else ((2 * np.arange(quota) + 1) * len(scores) // (2 * quota))
        )
        selected[order] = True
    return selected


def score(y: np.ndarray, pred: np.ndarray) -> dict:
    match = y == pred
    severe = y == np.asarray([SEVERE[k] for k in TARGETS])
    f1 = [
        f1_score(y[:, j], pred[:, j], labels=labels, average="macro", zero_division=0)
        for j, labels in enumerate(TARGETS.values())
    ]
    return {
        "correct": int(match.sum()),
        "accuracy": float(match.mean()),
        "macro_f1": float(np.mean(f1)),
        "severe_recall": float(match[severe].mean()) if severe.any() else None,
        "severe_total": int(severe.sum()),
        "components": dict(zip(TARGETS, match.sum(axis=0).tolist(), strict=True)),
    }


def compare(y, pressure, upgrade, uncertainty, blocks, quota):
    n = len(y)
    fixed = schedule(uncertainty, quota, ranked=False)
    active = schedule(uncertainty, quota, ranked=True)

    def classify(selection):
        return np.where(selection[:, None], upgrade, pressure)

    first, second = classify(fixed), classify(active)
    delta = (second == y).sum(axis=1) - (first == y).sum(axis=1)
    ids = np.unique(blocks)
    if len(ids) < 2:
        raise ValueError("At least two blocks are required")
    leave = [float(delta[blocks != block].mean() * 100 / y.shape[1]) for block in ids]
    rng = np.random.default_rng(SEED)
    random_mean = np.mean([(classify(rng.permutation(fixed)) == y).mean() for _ in range(200)])
    return (
        {
            "upgrades": quota,
            "cost": n * COSTS["pressure"] + quota * COSTS["temperature"],
            "fixed": score(y, first),
            "ranked": score(y, second),
            "random_accuracy": float(random_mean),
            "delta_pp": float(delta.mean() * 100 / y.shape[1]),
            "block_range": [min(leave), max(leave)],
            "wins": int((delta > 0).sum()),
            "ties": int((delta == 0).sum()),
            "losses": int((delta < 0).sum()),
        },
        fixed,
        active,
        delta,
    )


def fit(x, y, train, mask):
    columns = columns_for(mask)
    features = x[np.ix_(train, columns)]
    models = [
        RandomForestClassifier(
            n_estimators=120, min_samples_leaf=2, random_state=SEED, n_jobs=1
        ).fit(features, y[train, j])
        for j in range(len(TARGETS))
    ]

    def predict(rows):
        features = x[np.ix_(rows, columns)]
        probabilities = [model.predict_proba(features) for model in models]
        predictions = np.column_stack(
            [
                model.classes_[p.argmax(axis=1)]
                for model, p in zip(models, probabilities, strict=True)
            ]
        )
        uncertainty = np.mean([1 - p.max(axis=1) for p in probabilities], axis=0)
        return predictions, uncertainty

    return predict


def run(x: np.ndarray, y: np.ndarray, split: Split) -> tuple[dict, list]:
    train, policy, test = [split.rows[name] for name in ("train", "policy", "test")]
    if len(np.unique(split.block[np.concatenate([train, policy, test])])) != sum(
        len(np.unique(split.block[rows])) for rows in (train, policy, test)
    ):
        raise ValueError("Overlapping development and test blocks")
    if COSTS["temperature"] != COSTS["flow_power"]:
        raise ValueError("Incomparable sensor costs")
    base = fit(x, y, train, BITS["pressure"])
    groups = {g: fit(x, y, train, BITS["pressure"] | BITS[g]) for g in CANDIDATES}
    validation = {g: float((model(policy)[0] == y[policy]).mean()) for g, model in groups.items()}
    chosen = max(CANDIDATES, key=lambda g: validation[g])
    pressure, risk = base(test)
    upgrade, _ = groups[chosen](test)
    blocks = split.block[test]
    cases: list[tuple[int, int, int, int, int, int]] = []
    results = []
    for pct in QUOTAS:
        row, fixed, active, delta = compare(
            y[test], pressure, upgrade, risk, blocks, len(test) * pct // 100
        )
        results.append({"percent": pct, **row})
        cases.extend(
            (pct, int(i + 1), int(blocks[j]), int(fixed[j]), int(active[j]), int(delta[j]))
            for j, i in enumerate(test)
        )
    return {
        "protocol": "uci-batch-v1",
        "seed": SEED,
        "cycles": len(test),
        "blocks": len(np.unique(blocks)),
        "training_cycles": len(train),
        "policy_cycles": len(policy),
        "policy_accuracy": validation,
        "extra": chosen,
        "rows": results,
    }, cases
