"""Empirical split-conformal coverage and a separate held-combination novelty experiment."""

from math import ceil

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from .policy_study import Study
from .research_data import Corpus, fit_mask_models
from .risk_policy import Policy
from .schema import SEED

ALPHAS = (0.05, 0.10, 0.20)


def cutoff(scores: np.ndarray, alpha: float) -> float:
    if not len(scores) or not 0 < alpha < 1 or not np.isfinite(scores).all():
        raise ValueError("Conformal scores and alpha must be finite and nonempty")
    rank = ceil((len(scores) + 1) * (1 - alpha))
    return float(np.sort(scores)[rank - 1]) if rank <= len(scores) else 1.0


def prediction_sets(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    return (1 - probabilities) <= threshold


def conformal_metrics(
    calibration: np.ndarray, cal_y: np.ndarray, test: np.ndarray, test_y: np.ndarray
) -> list[dict]:
    scores = 1 - calibration[np.arange(len(cal_y)), cal_y]
    rows = []
    for alpha in ALPHAS:
        q = cutoff(scores, alpha)
        included = prediction_sets(test, q)
        correct = included[np.arange(len(test_y)), test_y]
        sizes = included.sum(axis=1)
        singleton = sizes == 1
        rows.append(
            {
                "nominal_coverage": 1 - alpha,
                "coverage": float(correct.mean()),
                "quantile": q,
                "mean_set_size": float(sizes.mean()),
                "empty_rate": float((sizes == 0).mean()),
                "singleton_coverage": float(singleton.mean()),
                "singleton_risk": 1 - float(correct[singleton].mean()) if singleton.any() else None,
            }
        )
    return rows


def conformal_study(study: Study, config: dict) -> dict:
    corpus = study.corpus
    cal = corpus.evidence("conformal").cached()
    test = corpus.evidence("test").cached()
    budget = study.total_budget
    chosen = next(
        item
        for item in config["hard_budget"]
        if item["name"] == "risk_aware" and item["budget"] == budget
    )
    result = {
        "calibration_count": len(cal.case_ids),
        "test_count": len(test.case_ids),
        "policies": {},
    }
    for policy in (Policy("pressure", budget), Policy("all", budget), Policy(**chosen)):
        p_cal = study.run(cal, policy).probabilities
        p_test = study.run(test, policy).probabilities
        result["policies"][policy.name] = {
            target.name: conformal_metrics(
                p_cal[j], corpus.labels[cal.case_ids, j], p_test[j], corpus.labels[test.case_ids, j]
            )
            for j, target in enumerate(corpus.system.targets)
        }
    return result


def novelty_partitions(corpus: Corpus, combination: np.ndarray) -> dict[str, np.ndarray]:
    y, blocks = corpus.labels, corpus.blocks
    unknown = np.flatnonzero(np.all(y == combination, axis=1))
    affected = np.unique(blocks[unknown])
    available = np.setdiff1d(np.unique(blocks), affected)
    rng = np.random.default_rng(SEED + 83)
    for _ in range(128):
        order = rng.permutation(available)
        limits = np.rint(len(order) * np.array([0.6, 0.8])).astype(int)
        split = {}
        assignment = np.full(len(y), -1)
        for j, part in enumerate(np.split(order, limits)):
            assignment[np.isin(blocks, part)] = j
        borders = np.flatnonzero(assignment[:-1] != assignment[1:])
        allowed = np.ones(len(y), dtype=bool)
        allowed[np.r_[borders, borders + 1]] = False
        for j, key in enumerate(("train", "calibration", "known")):
            split[key] = np.flatnonzero(allowed & (assignment == j))
        split["unknown"] = unknown[allowed[unknown]]
        if all(len(ids) for ids in split.values()) and all(
            len(np.unique(y[split[key], j])) == len(target.labels)
            for key in ("train", "calibration")
            for j, target in enumerate(corpus.system.targets)
        ):
            return split
    raise ValueError("No supported known/unknown proxy block split")


def novelty_study(corpus: Corpus) -> dict:
    # This complete configuration was reserved in the published V1 sensitivity study.
    combination = ("100", "100", "0", "90")
    encoded = np.array(
        [t.labels.index(value) for t, value in zip(corpus.system.targets, combination, strict=True)]
    )
    ids = novelty_partitions(corpus, encoded)
    x, y = corpus.features, corpus.labels
    train, cal, known, unknown = (
        ids[name] for name in ("train", "calibration", "known", "unknown")
    )
    anomaly = IsolationForest(n_estimators=160, max_samples=256, random_state=SEED, n_jobs=1).fit(
        x[train]
    )

    def score(rows):
        return -anomaly.score_samples(x[rows])

    cal_score = score(cal)
    threshold = float(np.quantile(cal_score, 0.95, method="higher"))
    known_score, unknown_score = score(known), score(unknown)
    flagged_known, flagged_unknown = known_score > threshold, unknown_score > threshold
    marker = np.r_[np.zeros(len(known)), np.ones(len(unknown))]
    scores = np.r_[known_score, unknown_score]
    predict = fit_mask_models(corpus.system, x, y, train, cal)
    mask = corpus.system.full_mask
    p = predict(mask, x[known])
    correct = np.column_stack([values.argmax(axis=1) for values in p]) == y[known]
    kept = ~flagged_known
    known_curve = []
    for q in (0.75, 0.85, 0.9, 0.95, 0.99, 1):
        limit = np.quantile(cal_score, q, method="higher")
        retain = known_score <= limit
        known_curve.append(
            {
                "calibration_quantile": q,
                "known_coverage": float(retain.mean()),
                "unknown_recall": float((unknown_score > limit).mean()),
                "known_selective_error": 1 - float(correct[retain].mean())
                if retain.any()
                else None,
            }
        )
    return {
        "combination": combination,
        "partitions": {key: rows.tolist() for key, rows in ids.items()},
        "group_counts": {
            key: int(len(np.unique(corpus.blocks[rows]))) for key, rows in ids.items()
        },
        "threshold": threshold,
        "known_false_alarm": float(flagged_known.mean()),
        "unknown_recall": float(flagged_unknown.mean()),
        "auroc": float(roc_auc_score(marker, scores)),
        "average_precision": float(average_precision_score(marker, scores)),
        "known_coverage": float(kept.mean()),
        "known_accuracy": float(correct.mean()),
        "known_selective_error": 1 - float(correct[kept].mean()) if kept.any() else None,
        "threshold_sensitivity": known_curve,
    }
