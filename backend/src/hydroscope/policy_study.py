"""Development-only selection, retrospective test evaluation and paired block summaries."""

from dataclasses import asdict
from itertools import product

import numpy as np
from sklearn.metrics import f1_score

from .fitted_q import FittedQ
from .research_data import Corpus, Evidence, System
from .risk_policy import LEGACY, Loss, Outcomes, Policy, Reference, execute
from .schema import SEED

BUDGET_TARGET = 5.6
BOOTSTRAPS = 1000
POLICY_NAMES = (
    "pressure",
    "all",
    "random",
    "cheapest",
    "fixed_order",
    "pressure_first",
    "adaptive_v1",
    "risk_aware",
    "fitted_q",
)


def candidates(name: str, budget: int, system: System) -> list[Policy]:
    if name in {"pressure", "pressure_first"} and budget < system.price(1):
        return []
    if name == "all" and budget < system.price(system.full_mask):
        return []
    if name == "risk_aware":
        return [
            Policy(name, budget, neighbors=k, min_gain=gain)
            for k, gain in product((16, 32), (0.02, 0.05))
        ]
    if name == "fitted_q":
        return [Policy(name, budget, q_depth=depth) for depth in (3, 5)]
    if name == "pressure_first":
        return [
            Policy(name, budget, confidence=confidence) for confidence in (0.7, 0.8, 0.9, 0.98, 1.0)
        ]
    return [Policy(name, budget, neighbors=32)]


def case_scores(outcome: Outcomes, labels: np.ndarray, system: System, loss: Loss) -> dict:
    prediction = np.column_stack([p.argmax(axis=1) for p in outcome.probabilities])
    confidence = np.column_stack([p.max(axis=1) for p in outcome.probabilities])
    truth_loss = np.column_stack(
        [
            loss.matrix(target)[outcome.actions[:, j], labels[:, j]]
            for j, target in enumerate(system.targets)
        ]
    )
    severe = np.column_stack(
        [np.asarray(target.severity)[labels[:, j]] == 2 for j, target in enumerate(system.targets)]
    )
    return {
        "prediction": prediction,
        "confidence": confidence,
        "correct": prediction == labels,
        "covered": outcome.actions != 3,
        "severe": severe,
        "expected": outcome.expected_loss,
        "loss": truth_loss,
        "cost": outcome.cost,
    }


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> float | None:
    return float(numerator.sum() / denominator.sum()) if denominator.any() else None


def metrics(
    outcome: Outcomes, labels: np.ndarray, system: System, loss: Loss, *, detail: bool = False
) -> dict:
    s = case_scores(outcome, labels, system, loss)
    f1 = [
        float(
            f1_score(
                labels[:, j],
                s["prediction"][:, j],
                labels=list(range(len(target.labels))),
                average="macro",
                zero_division=0,
            )
        )
        for j, target in enumerate(system.targets)
    ]
    result = {
        "cost": float(s["cost"].mean()),
        "max_cost": int(s["cost"].max()),
        "accuracy": float(s["correct"].mean()),
        "macro_f1": float(np.mean(f1)),
        "severe_recall": ratio(s["correct"] & s["severe"], s["severe"]),
        "severe_intervention_recall": ratio((outcome.actions == 2) & s["severe"], s["severe"]),
        "expected_loss": float(s["expected"].mean()),
        "realized_loss": float(s["loss"].mean()),
        "total_loss": float(s["loss"].mean() + loss.acquisition * s["cost"].mean()),
        "abstention": float((~s["covered"]).mean()),
        "coverage": float(s["covered"].mean()),
        "selective_error": ratio(~s["correct"] & s["covered"], s["covered"]),
    }
    if detail:
        result["frequency"] = {
            name: float(((outcome.mask & (1 << i)) != 0).mean())
            for i, name in enumerate(system.groups)
        }
        result["components"] = {
            target.name: {
                "macro_f1": f1[j],
                "accuracy": float(s["correct"][:, j].mean()),
                "severe_recall": ratio(s["correct"][:, j] & s["severe"][:, j], s["severe"][:, j]),
                "realized_loss": float(s["loss"][:, j].mean()),
                "coverage": float(s["covered"][:, j].mean()),
            }
            for j, target in enumerate(system.targets)
        }
        result["selective"] = [
            {
                "threshold": threshold,
                "coverage": float((s["confidence"] >= threshold).mean()),
                "error": ratio(
                    ~s["correct"] & (s["confidence"] >= threshold), s["confidence"] >= threshold
                ),
            }
            for threshold in (0, 0.5, 0.65, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 1)
        ]
    return result


def matched_mix(points: list[tuple[Policy, float, float]], target: float) -> dict | None:
    """Pick nearest bracketing points using only development cost and realized total loss."""
    low = [point for point in points if point[1] <= target]
    high = [point for point in points if point[1] >= target]
    if not low or not high:
        return None
    a = min(low, key=lambda row: (-row[1], row[2]))
    b = min(high, key=lambda row: (row[1], row[2]))
    share = 0 if a[1] == b[1] else (target - a[1]) / (b[1] - a[1])
    return {
        "low": asdict(a[0]),
        "high": asdict(b[0]),
        "high_probability": share,
        "development_low_cost": a[1],
        "development_high_cost": b[1],
    }


def mixing_draw(case_ids: np.ndarray) -> np.ndarray:
    return np.array([np.random.default_rng([SEED, 45, int(case)]).random() for case in case_ids])


def paired(
    left: Outcomes,
    right: Outcomes,
    y: np.ndarray,
    system: System,
    loss: Loss,
    blocks: np.ndarray,
    ids: np.ndarray,
) -> tuple[dict, list[dict]]:
    a, b = case_scores(left, y, system, loss), case_scores(right, y, system, loss)
    gains = a["correct"].sum(axis=1) - b["correct"].sum(axis=1)
    extra = a["cost"] - b["cost"]
    loss_difference = (a["loss"] - b["loss"]).mean(axis=1)
    values = {
        "accuracy": gains / y.shape[1],
        "cost": extra,
        "realized_loss": loss_difference,
        "total_loss": loss_difference + loss.acquisition * extra,
    }
    groups = [np.flatnonzero(blocks == key) for key in np.unique(blocks)]
    samples = {name: [] for name in [*values, "severe_recall"]}
    rng = np.random.default_rng(SEED + 71)
    severe_delta = (a["correct"] & a["severe"]).sum(axis=1) - (b["correct"] & b["severe"]).sum(
        axis=1
    )
    severe_count = a["severe"].sum(axis=1)
    if len(groups) >= 5:
        for _ in range(BOOTSTRAPS):
            idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
            for name, change in values.items():
                samples[name].append(float(change[idx].mean()))
            if severe_count[idx].sum():
                samples["severe_recall"].append(
                    float(severe_delta[idx].sum() / severe_count[idx].sum())
                )
    estimate = {key: float(value.mean()) for key, value in values.items()}
    estimate["severe_recall"] = ratio(severe_delta, severe_count)
    result = {
        "cases": len(y),
        "blocks": len(groups),
        "difference": estimate,
        "interval_95": {
            key: np.quantile(data, [0.025, 0.975]).tolist() if len(data) >= 100 else None
            for key, data in samples.items()
        },
        "severe_bootstrap_replicates": len(samples["severe_recall"]),
        "improved_cases": int((gains > 0).sum()),
        "worsened_cases": int((gains < 0).sum()),
        "extra_cost_no_measured_improvement": int(
            ((extra > 0) & (gains <= 0) & (loss_difference >= 0)).sum()
        ),
    }
    return result, [
        {
            "cycle": int(row),
            "block": int(blocks[j]),
            "policy_mask": int(left.mask[j]),
            "baseline_mask": int(right.mask[j]),
            "extra_cost": int(extra[j]),
            "correct_components_difference": int(gains[j]),
            "action_loss_difference": float(loss_difference[j]),
        }
        for j, row in enumerate(ids)
    ]


def pareto(curves: list[dict], objective: str, *, minimize: bool = False) -> list[dict]:
    valid = [row for row in curves if row[objective] is not None]
    return [
        point
        for point in valid
        if not any(
            other["cost"] <= point["cost"]
            and (
                other[objective] <= point[objective]
                if minimize
                else other[objective] >= point[objective]
            )
            and (other["cost"] < point["cost"] or other[objective] != point[objective])
            for other in valid
        )
    ]


class Study:
    def __init__(self, corpus: Corpus, loss: Loss):
        self.corpus = corpus
        self.loss = loss
        s = corpus.system
        self.train = corpus.evidence("reference").cached()
        scale = corpus.features[corpus.partitions["train"]].std(axis=0)
        self.reference = Reference(self.train, np.where(scale > 1e-8, scale, 1), loss)
        old = corpus.evidence("policy").cached()
        self.v1 = Reference(
            old,
            corpus.legacy_reference
            if corpus.legacy_reference is not None
            else self.reference.scale,
            LEGACY,
            operational=False,
        )
        self.learners: dict[tuple[int, int], FittedQ] = {}
        self.total_budget = s.price(s.full_mask)

    def run(self, evidence: Evidence, policy: Policy) -> Outcomes:
        name = policy.name
        reference = (
            self.v1 if name == "adaptive_v1" else self.reference if name == "risk_aware" else None
        )
        learner = None
        if name == "fitted_q":
            key = (policy.budget, policy.q_depth)
            if key not in self.learners:
                y = self.corpus.labels[self.train.case_ids]
                self.learners[key] = FittedQ(self.train, y, self.loss, *key)
            learner = self.learners[key]
        return execute(evidence, policy, self.loss, reference, learner)

    def select(self) -> dict:
        dev = self.corpus.evidence("selection").cached()
        labels = self.corpus.labels[dev.case_ids]
        per_cap = []
        by_family: dict[str, list] = {}
        for name in POLICY_NAMES:
            by_family[name] = []
            for cap in range(self.total_budget + 1):
                settings = candidates(name, cap, self.corpus.system)
                points = []
                for policy in settings:
                    outcome = self.run(dev, policy)
                    s = case_scores(outcome, labels, self.corpus.system, self.loss)
                    mean_cost = float(outcome.cost.mean())
                    points.append(
                        (
                            policy,
                            mean_cost,
                            float(s["loss"].mean()) + self.loss.acquisition * mean_cost,
                        )
                    )
                if points:
                    per_cap.append(asdict(min(points, key=lambda p: (p[2], p[1]))[0]))
                    by_family[name].extend(points)
        by_family["pressure_all_mix"] = [
            by_family["pressure"][0],
            by_family["all"][0],
        ]
        # These reserve full evidence for a randomized subset of cases. Keep them distinct.
        for name in ("adaptive_v1", "risk_aware", "fitted_q"):
            options = [point for point in by_family[name] if point[0].budget == self.total_budget]
            anchor = min(options, key=lambda point: (point[2], point[1]))
            by_family[name + "_with_full"] = [anchor, by_family["all"][0]]
        return {
            "hard_budget": per_cap,
            "matched": {
                name: matched_mix(points, BUDGET_TARGET) for name, points in by_family.items()
            },
        }

    def evaluate(self, config: dict) -> tuple[dict, list[dict]]:
        test = self.corpus.evidence("test").cached()
        system = test.system
        y = self.corpus.labels[test.case_ids]
        draw = mixing_draw(test.case_ids)
        curves = []
        for entry in config["hard_budget"]:
            p = Policy(**entry)
            outcome = self.run(test, p)
            curves.append(
                {"policy": p.name, "budget": p.budget, **metrics(outcome, y, system, self.loss)}
            )
        matched = {}
        outcomes = {}
        for name, mix in config["matched"].items():
            if mix is None:
                matched[name] = {
                    "status": "infeasible",
                    "reason": "Development costs do not bracket target",
                }
                continue
            lower = self.run(test, Policy(**mix["low"]))
            upper = self.run(test, Policy(**mix["high"]))
            final = lower.choose(upper, draw < mix["high_probability"])
            outcomes[name] = final
            scored = metrics(final, y, system, self.loss, detail=True)
            share = mix["high_probability"]
            a, b = (
                case_scores(lower, y, system, self.loss),
                case_scores(upper, y, system, self.loss),
            )
            matched[name] = {
                "status": "evaluated",
                **scored,
                "cost_deviation": scored["cost"] - BUDGET_TARGET,
                "expected_test_cost": float(
                    (1 - share) * a["cost"].mean() + share * b["cost"].mean()
                ),
                "expected_test_accuracy": float(
                    (1 - share) * a["correct"].mean() + share * b["correct"].mean()
                ),
            }
        comparisons, rows = {}, []
        baseline = outcomes.get("pressure_first", outcomes["pressure_all_mix"])
        baseline_name = "pressure_first" if "pressure_first" in outcomes else "pressure_all_mix"
        for name, alternative in outcomes.items():
            if name == baseline_name:
                continue
            key = f"{name}_minus_{baseline_name}"
            comparisons[key], cases = paired(
                alternative,
                baseline,
                y,
                system,
                self.loss,
                self.corpus.blocks[test.case_ids],
                test.case_ids,
            )
            rows.extend({"comparison": key, **case} for case in cases)
        pressure = self.run(test, Policy("pressure", self.total_budget))
        for name in ("adaptive_v1", "risk_aware", "fitted_q"):
            entry = next(
                p
                for p in config["hard_budget"]
                if p["name"] == name and p["budget"] == self.total_budget
            )
            outcome = self.run(test, Policy(**entry))
            key = f"{name}_cap8_minus_pressure"
            comparisons[key], cases = paired(
                outcome,
                pressure,
                y,
                system,
                self.loss,
                self.corpus.blocks[test.case_ids],
                test.case_ids,
            )
            rows.extend({"comparison": key, **case} for case in cases)
        return {
            "curves": curves,
            "matched": matched,
            "paired": comparisons,
            "frontiers": {
                objective: pareto(
                    curves, objective, minimize=objective in {"expected_loss", "realized_loss"}
                )
                for objective in (
                    "accuracy",
                    "macro_f1",
                    "severe_recall",
                    "expected_loss",
                    "realized_loss",
                )
            },
        }, rows
