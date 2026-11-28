from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from threadpoolctl import threadpool_limits

from .data import Dataset, write_json
from .diagnostics import Settings, diagnose, feature_reader, reference_losses
from .features import COLUMNS, columns_for
from .models import Preprocessing, Registry, load_registry, train_registry
from .robustness import KINDS, corrupted_features
from .schema import BENCHMARKS, BITS, COSTS, GROUPS, SEED, SEVERE, TARGETS
from .splits import make_split, random_comparison

BUDGETS = (0, 1, 2, 3, 4, 5, 6, 7, 8)
CONFIDENCES = (0.0, 0.55, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99, 1.0)


def latency(values: list[float]) -> dict:
    return {
        "median_ms": float(np.median(values)) * 1000,
        "p95_ms": float(np.quantile(values, 0.95)) * 1000,
    }


def metrics(y: np.ndarray, p: np.ndarray, target: str) -> dict:
    classes = TARGETS[target]
    predicted = np.array(classes)[p.argmax(axis=1)]
    confidences = p.max(axis=1)
    correct = predicted == y
    severe = y == SEVERE[target]
    bins = []
    for lo, hi in zip(np.arange(10) / 10, np.arange(1, 11) / 10, strict=True):
        selected = (confidences >= lo) & ((confidences < hi) | ((hi == 1) & (confidences == 1)))
        if selected.any():
            bins.append(
                {
                    "lower": float(lo),
                    "upper": float(hi),
                    "count": int(selected.sum()),
                    "mean_confidence": float(confidences[selected].mean()),
                    "accuracy": float(correct[selected].mean()),
                }
            )
    report = classification_report(y, predicted, labels=classes, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(
            np.mean([report[str(c)]["recall"] for c in classes if np.any(y == c)])
        ),
        "macro_f1": float(f1_score(y, predicted, labels=classes, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, p, labels=classes)),
        "brier": float(np.square(p - (y[:, None] == np.array(classes))).sum(axis=1).mean()),
        "ece": sum(abs(b["accuracy"] - b["mean_confidence"]) * b["count"] / len(y) for b in bins),
        "severe_recall": float(correct[severe].mean()) if severe.any() else None,
        "confusion": confusion_matrix(y, predicted, labels=classes).tolist(),
        "classes": list(classes),
        "report": report,
        "reliability": bins,
        "unsupported": [c for c in classes if not np.any(y == c)],
    }


def block_interval(y: np.ndarray, p: np.ndarray, block: np.ndarray, target: str) -> list[float]:
    classes = TARGETS[target]
    predicted = np.array(classes)[p.argmax(axis=1)]
    groups = [np.flatnonzero(block == key) for key in np.unique(block)]
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(300):
        ix = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        samples.append(
            f1_score(y[ix], predicted[ix], labels=classes, average="macro", zero_division=0)
        )
    return np.quantile(samples, [0.025, 0.975]).tolist()


def model_comparison(registry: Registry, x: np.ndarray, y: np.ndarray, blocks: np.ndarray) -> dict:
    results: dict[str, dict] = {}
    for j, target in enumerate(TARGETS):
        results[target] = {}
        for family, model in registry.candidates[target].items():
            times = []
            for row in x[:40]:
                start = perf_counter()
                model.predict(row[None, :])
                times.append(perf_counter() - start)
            p = model.predict(x)
            summary = metrics(y[:, j], p, target)
            if family == registry.selected[target]:
                summary["macro_f1_block_interval"] = block_interval(y[:, j], p, blocks, target)
            results[target][family] = {
                "calibrated": summary,
                "uncalibrated": metrics(y[:, j], model.predict(x, calibrated=False), target),
                "latency": latency(times),
                **registry.training_stats[target][family],
            }
    return results


def all_predictions(registry: Registry, x: np.ndarray, masks=range(16)) -> dict:
    return {mask: registry.predict(mask, x[:, columns_for(mask)]) for mask in masks}


def summaries(records: list[dict], y: np.ndarray) -> dict:
    per_target = {}
    correct, confidence, accepted = [], [], []
    for j, target in enumerate(TARGETS):
        components = [record["components"][j] for record in records]
        p = np.array(
            [[item["probability"] for item in component["classes"]] for component in components]
        )
        per_target[target] = metrics(y[:, j], p, target)
        correct.append(np.array([c["predicted"] for c in components]) == y[:, j])
        confidence.append([c["confidence"] for c in components])
        accepted.append([c["accepted"] for c in components])
    correct, confidence, accepted = map(np.array, (correct, confidence, accepted))
    selective = []
    for limit in CONFIDENCES:
        keep = confidence >= limit
        selective.append(
            {
                "threshold": limit,
                "coverage": float(keep.mean()),
                "risk": 1 - float(correct[keep].mean()) if keep.any() else None,
            }
        )
    return {
        "cases": len(y),
        "mean_cost": float(np.mean([r["cost"] for r in records])),
        "accuracy": float(correct.mean()),
        "coverage": float(accepted.mean()),
        "abstention": 1 - float(accepted.mean()),
        "case_abstention": 1 - float(np.mean([r["accepted"] for r in records])),
        "selective_risk": 1 - float(correct[accepted].mean()) if accepted.any() else None,
        "macro_f1": float(np.mean([row["macro_f1"] for row in per_target.values()])),
        "severe_recall": float(
            np.mean(
                [
                    row["severe_recall"]
                    for row in per_target.values()
                    if row["severe_recall"] is not None
                ]
            )
        ),
        "log_loss": float(np.mean([row["log_loss"] for row in per_target.values()])),
        "brier": float(np.mean([row["brier"] for row in per_target.values()])),
        "ece": float(np.mean([row["ece"] for row in per_target.values()])),
        "mean_normalized_entropy": float(
            np.mean([c["entropy"] for r in records for c in r["components"]])
        ),
        "per_target": per_target,
        "risk_coverage": selective,
    }


def run_policy(
    registry: Registry,
    x: np.ndarray,
    y: np.ndarray,
    settings: Settings,
    table: dict | None,
    name: str = "adaptive",
    measure_live: bool = False,
) -> dict:
    post = reference_losses(registry, settings.costs.matrix())
    random = np.random.default_rng(SEED)
    orders = {
        "cheapest": tuple(sorted(GROUPS, key=lambda group: COSTS[group])),
        "fixed": tuple(GROUPS),
    }
    records = []
    for i, row in enumerate(x):
        order = tuple(random.permutation(list(GROUPS))) if name == "random" else orders.get(name)

        def predict(mask: int, index: int = i) -> dict:
            return {target: p[index : index + 1] for target, p in table[mask].items()}

        records.append(
            diagnose(
                registry,
                feature_reader(row),
                settings,
                order=order,
                predictions=predict if table is not None else None,
                post_losses=post,
            )
        )
    result = summaries(records, y)
    if measure_live:
        times = []
        for row in x[:40]:
            start = perf_counter()
            diagnose(registry, feature_reader(row), settings, post_losses=post)
            times.append(perf_counter() - start)
        result["diagnosis_latency"] = latency(times)
    return result


def policy_benchmark(registry: Registry, x: np.ndarray, y: np.ndarray, table: dict) -> dict:
    curves, main = {}, {}
    for name in ("adaptive", "cheapest", "fixed", "random"):
        curve = []
        for budget in BUDGETS:
            result = run_policy(registry, x, y, Settings(budget=budget), table, name)
            curve.append(
                {
                    "budget": budget,
                    **{
                        k: result[k]
                        for k in ("mean_cost", "accuracy", "macro_f1", "coverage", "selective_risk")
                    },
                }
            )
        main[name] = result
        curves[name] = curve
    for name, mask in {"all": 15, **BITS}.items():
        main[name] = run_policy(registry, x, y, Settings(initial=mask, adaptive=False), table)
    return {"cost_curves": curves, "at_budget_8": main}


def importance(registry: Registry, x: np.ndarray, y: np.ndarray) -> dict:
    rng = np.random.default_rng(SEED)
    perturbations = [(name, (j,)) for j, name in enumerate(COLUMNS)]
    perturbations.extend((group, columns_for(bit)) for group, bit in BITS.items())
    ordered = {}
    for j, target in enumerate(TARGETS):
        model = registry.models[15][target]
        classes = TARGETS[target]
        base = metrics(y[:, j], model.predict(x), target)["macro_f1"]
        items = []
        for name, columns in perturbations:
            copied = x.copy()
            copied[:, columns] = x[rng.permutation(len(x))][:, columns]
            p = model.predict(copied)
            prediction = np.array(classes)[p.argmax(axis=1)]
            f1 = f1_score(y[:, j], prediction, labels=classes, average="macro", zero_division=0)
            items.append(
                {
                    "name": name,
                    "kind": "group" if name in GROUPS else "feature",
                    "macro_f1_drop": float(base - f1),
                }
            )
        ordered[target] = sorted(items, key=lambda entry: -entry["macro_f1_drop"])
    return ordered


def sensitivity(data: Dataset, registry: Registry, preprocessing: Preprocessing) -> dict:
    results = {}
    for name, get_split in [
        ("block_12", lambda: make_split(data.profile, 12)),
        ("block_50", lambda: make_split(data.profile, 50)),
        ("random_joint", lambda: random_comparison(data.profile)),
    ]:
        try:
            split = get_split()
        except ValueError as exc:
            results[name] = {"status": "infeasible", "reason": str(exc)}
            continue
        model = train_registry(
            data.features,
            data.profile,
            split,
            fixed_families=registry.selected,
            all_masks=False,
            preprocessing=preprocessing,
        )
        ids = split.rows["test"]
        p = model.predict(15, data.features[ids])
        results[name] = {
            "status": "completed",
            "split": split.manifest(data.profile),
            "metrics": {t: metrics(data.profile[ids, j], p[t], t) for j, t in enumerate(TARGETS)},
        }
    labels = data.profile[:, :4]
    combos, counts = np.unique(labels, axis=0, return_counts=True)
    results["held_out_combination"] = {
        "status": "infeasible",
        "reason": "No eligible combination after block and class support checks.",
    }
    for index in np.argsort(-counts, kind="stable"):
        if counts[index] < 20:
            break
        combo = combos[index]
        reserved = np.flatnonzero(np.all(labels == combo, axis=1))
        try:
            split = make_split(data.profile, 25, reserved)
        except ValueError:
            continue
        ids = split.rows["test"]
        if len(ids) < 20:
            continue
        model = train_registry(
            data.features,
            data.profile,
            split,
            fixed_families=registry.selected,
            all_masks=False,
            preprocessing=preprocessing,
        )
        predictions = model.predict(15, data.features[ids])
        results["held_out_combination"] = {
            "status": "completed",
            "combination": combo.tolist(),
            "split": split.manifest(data.profile),
            "per_target_accuracy": {
                target: float((np.asarray(TARGETS[target])[p.argmax(axis=1)] == combo[j]).mean())
                for j, (target, p) in enumerate(predictions.items())
            },
        }
        break
    return results


def benchmark() -> dict:
    data = Dataset()
    registry, manifest = load_registry()
    preprocessing = Preprocessing(**manifest.get("preprocessing", {}))
    ids = np.array(manifest["split"]["partitions"]["test"])
    x, y = data.features[ids], data.profile[ids, :4]
    with threadpool_limits(limits=1):
        print("Evaluating the full-sensor models and calibration", flush=True)
        comparison = model_comparison(registry, x, y, ids // manifest["split"]["block_size"])
        table = all_predictions(registry, x)
        stability = {}
        profile = pd.DataFrame(y, columns=list(TARGETS)).assign(stability=data.profile[ids, 4])
        for flag, cohort in profile.groupby("stability", sort=True):
            rows = cohort.index.to_numpy(dtype=int)
            stability["stable" if flag == 0 else "transition"] = {
                "cases": len(rows),
                "targets": {
                    target: metrics(y[rows, index], table[15][target][rows], target)
                    for index, target in enumerate(TARGETS)
                },
            }
        print("Evaluating acquisition and mask ablation", flush=True)
        policies = policy_benchmark(registry, x, y, table)
        ablations = {
            str(mask): {
                target: metrics(y[:, j], table[mask][target], target)
                for j, target in enumerate(TARGETS)
            }
            for mask in range(1, 16)
        }
        print("Running paired sensor perturbations", flush=True)
        settings = Settings()
        robustness = {"recorded": run_policy(registry, x, y, settings, table, measure_live=True)}
        for kind in KINDS:
            perturbed = corrupted_features(data, ids, "PS1", kind, 1)
            robustness[kind] = run_policy(
                registry,
                perturbed,
                y,
                settings,
                all_predictions(registry, perturbed),
                measure_live=True,
            )
        robustness["pressure_group_loss"] = run_policy(
            registry,
            x,
            y,
            replace(settings, unavailable=BITS["pressure"]),
            table,
            measure_live=True,
        )
        print("Running held-out permutation and split sensitivity", flush=True)
        result = {
            "format": 1,
            "dataset": manifest["dataset"],
            "model_sha256": manifest["bundle_sha256"],
            "selected": registry.selected,
            "split": manifest["split"],
            "software": manifest["software"],
            "models": comparison,
            "policies": policies,
            "ablations": ablations,
            "stability_subgroups": stability,
            "preprocessing": {
                "imputation": preprocessing.imputation,
                "standardize": preprocessing.standardize,
                "variance_threshold": preprocessing.variance_threshold,
            },
            "robustness": robustness,
            "importance": importance(registry, x, y),
            "sensitivity": sensitivity(data, registry, preprocessing),
        }
    write_json(BENCHMARKS / "results.json", result)
    print("Saved benchmarks/results.json", flush=True)
    return result
