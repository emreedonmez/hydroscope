"""Independent recording-level method replication without inventing target calibration splits."""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from .aviation import CHANNELS, LABELS, SHA256, SYSTEM, PumpData, folds
from .policy_study import metrics
from .research_data import Evidence, fit_mask_models
from .risk_policy import LEGACY, Loss, Outcomes, Policy, Reference, execute
from .schema import SEED
from .study_replay import snapshots


def join_outcomes(rows: list[Outcomes], indices: np.ndarray) -> Outcomes:
    return Outcomes(
        np.concatenate([r.mask for r in rows])[indices],
        np.concatenate([r.cost for r in rows])[indices],
        (np.concatenate([r.probabilities[0] for r in rows])[indices],),
        np.concatenate([r.actions for r in rows])[indices],
        np.concatenate([r.expected_loss for r in rows])[indices],
        np.concatenate([r.visited for r in rows])[indices],
    )


def replicate(data: PumpData) -> tuple[dict, list[dict]]:
    loss = Loss()
    cap = SYSTEM.price(SYSTEM.full_mask)
    cases = []
    tests = []
    policy_outcomes: dict[tuple[str, int], list[Outcomes]] = {}
    fold_details = []
    reference_comparison: dict[str, list] = {"prior": [], "logistic": [], "random_forest": []}
    for train, test in folds(data):
        predict = fit_mask_models(SYSTEM, data.features, data.labels, train, None)
        known = Evidence(SYSTEM, train, data.features[train], predict).cached()
        held = Evidence(SYSTEM, test, data.features[test], predict).cached()
        scale = data.features[train].std(axis=0)
        scale = np.where(scale > 1e-8, scale, 1)
        risk = Reference(known, scale, loss)
        legacy = Reference(known, scale, LEGACY, operational=False)
        tests.append(test)
        fold_details.append(
            {
                "train": [data.recording_names[i] for i in np.unique(data.groups[train])],
                "test": [data.recording_names[i] for i in np.unique(data.groups[test])],
            }
        )
        for name in (
            "pressure",
            "all",
            "cheapest",
            "fixed_order",
            "random",
            "pressure_first",
            "adaptive_v1",
            "risk_aware",
        ):
            caps = (
                [cap]
                if name == "all"
                else range(3 if name in {"pressure", "pressure_first"} else 0, cap + 1)
            )
            for budget in caps:
                policy = Policy(name, budget, neighbors=32 if name == "adaptive_v1" else 16)
                outcome = execute(held, policy, loss, legacy if name == "adaptive_v1" else risk)
                policy_outcomes.setdefault((name, budget), []).append(outcome)
        reference_comparison["logistic"].append(held.predictions[7][0].argmax(axis=1))
        for name, classifier in {
            "prior": DummyClassifier(strategy="prior"),
            "random_forest": RandomForestClassifier(
                n_estimators=60, min_samples_leaf=4, random_state=SEED, n_jobs=1
            ),
        }.items():
            classifier.fit(data.features[train], data.labels[train, 0])
            reference_comparison[name].append(classifier.predict(data.features[test]))
        for j in np.unique(data.labels[test, 0]):
            sample = test[data.labels[test, 0] == j]
            row = int(sample[len(sample) // 2])
            single = Evidence(SYSTEM, np.array([row]), data.features[row : row + 1], predict)
            cases.append(
                {
                    **data.source(row),
                    "label": f"Window {row + 1:04}",
                    "signals": {
                        key: {**data.signal(row, key), "group": channel[3]}
                        for key, channel in CHANNELS.items()
                    },
                    "forecasts": {"balanced": snapshots(single, risk, Policy("risk_aware", cap))},
                }
            )
    ids = np.concatenate(tests)
    order = np.argsort(ids)
    ids = ids[order]
    assert len(set(ids)) == len(data.features)
    y = data.labels[ids]
    all_results = []
    for (name, budget), values in policy_outcomes.items():
        observed = join_outcomes(values, order)
        result = metrics(observed, y, SYSTEM, loss, detail=budget == cap)
        correct = observed.probabilities[0].argmax(axis=1) == y[:, 0]
        result["mean_recording_accuracy"] = float(
            np.mean([correct[data.groups[ids] == group].mean() for group in np.unique(data.groups)])
        )
        all_results.append({"policy": name, "budget": budget, **result})
    model_comparisons = {}
    for name, values in reference_comparison.items():
        p = np.concatenate(values)[order]
        matrix = confusion_matrix(y[:, 0], p, labels=np.arange(len(LABELS)))
        tp = np.diag(matrix)
        f1 = 2 * tp / np.maximum(matrix.sum(axis=0) + matrix.sum(axis=1), 1)
        model_comparisons[name] = {
            "accuracy": float((p == y[:, 0]).mean()),
            "macro_f1": float(f1.mean()),
            "confusion": matrix.tolist(),
        }
    return {
        "sha256": SHA256,
        "files": len(data.recording_names),
        "unique_windows": len(data.features),
        "excluded_duplicate_windows": data.duplicates,
        "groups": list(SYSTEM.groups),
        "group_costs": list(SYSTEM.prices),
        "window_seconds": 5,
        "folds": fold_details,
        "policy_curves": all_results,
        "models": model_comparisons,
        "labels": LABELS,
        "calibration": "Unavailable with two independent healthy recordings. Probabilities are uncalibrated.",
        "zero_shot": {
            "status": "infeasible",
            "reason": "UCI leakage targets and induced aviation wear target different faults, and shared signals do not define a validated common target.",
        },
        "few_shot": {
            "status": "infeasible",
            "reason": "Two healthy recordings cannot support disjoint adaptation, calibration and final test with healthy-class representation.",
        },
    }, sorted(cases, key=lambda item: item["id"])
