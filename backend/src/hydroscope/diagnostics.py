from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

from .features import COLUMNS, columns_for
from .models import Registry
from .schema import BITS, CONDITIONS, COSTS, GROUPS, NORMAL, SEVERE, TARGETS

ACTIONS = ("Normal", "Inspection recommended", "High-priority inspection")


class DecisionCosts(BaseModel):
    missed_severe: float = Field(default=12, ge=1, le=100)
    unnecessary_inspection: float = Field(default=1, gt=0, le=20)
    acquisition_weight: float = Field(default=0.025, ge=0, le=1)

    def matrix(self) -> np.ndarray:
        return np.array(
            [
                [0, 4, self.missed_severe],
                [self.unnecessary_inspection, 0, self.missed_severe * 5 / 12],
                [3 * self.unnecessary_inspection, 2, 0],
            ]
        )


class AcquisitionCosts(BaseModel):
    pressure: int = Field(default=3, ge=1, le=25)
    flow_power: int = Field(default=2, ge=1, le=25)
    temperature: int = Field(default=2, ge=1, le=25)
    vibration: int = Field(default=1, ge=1, le=25)


@dataclass(frozen=True)
class Settings:
    budget: int = 8
    initial: int = 0
    unavailable: int = 0
    confidence: float = 0.80
    min_gain: float = 0.02
    costs: DecisionCosts = field(default_factory=DecisionCosts)
    adaptive: bool = True
    group_costs: dict[str, int] = field(default_factory=lambda: COSTS.copy())


def cost(mask: int, group_costs: dict[str, int] | None = None) -> int:
    prices = COSTS if group_costs is None else group_costs
    return sum(prices[group] for group, bit in BITS.items() if mask & bit)


def losses(p: np.ndarray, target: str, matrix: np.ndarray) -> np.ndarray:
    severity = [
        0 if label == NORMAL[target] else 2 if label == SEVERE[target] else 1
        for label in TARGETS[target]
    ]
    return p @ matrix[:, severity].T


def summarize(probabilities: dict[str, np.ndarray], threshold: float, matrix: np.ndarray) -> dict:
    components = []
    for target, labels in TARGETS.items():
        p = probabilities[target][0]
        predicted = labels[int(p.argmax())]
        confidence = float(p.max())
        expected = losses(p, target, matrix)
        action = int(expected.argmin())
        accepted = confidence >= threshold
        components.append(
            {
                "key": target,
                "predicted": predicted,
                "condition": CONDITIONS[target][predicted],
                "classes": [
                    {
                        "label": label,
                        "condition": CONDITIONS[target][label],
                        "probability": float(prob),
                    }
                    for label, prob in zip(labels, p, strict=True)
                ],
                "confidence": confidence,
                "entropy": float(-np.sum(p * np.log(np.clip(p, 1e-300, 1))) / np.log(len(p))),
                "risk": float(expected[action]),
                "expected_losses": dict(zip(ACTIONS, expected.tolist(), strict=True)),
                "action": ACTIONS[action] if accepted else "Uncertain",
                "rule": (
                    f"Minimum expected action loss selects {ACTIONS[action].lower()}."
                    if accepted
                    else f"Confidence {confidence:.1%} is below {threshold:.0%}. Additional evidence required."
                ),
                "accepted": accepted,
            }
        )
    return {
        "components": components,
        "accepted": all(c["accepted"] for c in components),
        "risk": float(np.mean([c["risk"] for c in components])),
    }


def reference_losses(registry: Registry, matrix: np.ndarray) -> dict[int, np.ndarray]:
    return {
        mask: np.mean(
            [losses(p, target, matrix).min(axis=1) for target, p in table.items()], axis=0
        )
        for mask, table in registry.reference_predictions.items()
    }


def neighbors(registry: Registry, mask: int, observed: np.ndarray, k: int = 32) -> np.ndarray:
    valid = np.isfinite(observed)
    if not valid.any():
        return np.arange(len(registry.reference))
    ix = np.asarray(columns_for(mask))[valid]
    distance = np.mean(
        ((registry.reference[:, ix] - observed[valid]) / registry.scale[ix]) ** 2, axis=1
    )
    return np.argsort(distance, kind="stable")[:k]


def evaluate_state(
    registry: Registry,
    mask: int,
    observed: np.ndarray,
    settings: Settings,
    post_losses: dict[int, np.ndarray],
    predictions: dict[str, np.ndarray] | None = None,
) -> dict:
    probabilities = (
        registry.predict(mask, observed[None, :]) if predictions is None else predictions
    )
    result = summarize(probabilities, settings.confidence, settings.costs.matrix())
    similar = neighbors(registry, mask, observed)
    spent = cost(mask, settings.group_costs)
    scores = []
    for group, bit in BITS.items():
        if (mask | settings.unavailable) & bit:
            continue
        price = settings.group_costs[group]
        post_risk = float(post_losses[mask | bit][similar].mean())
        gain = result["risk"] - post_risk
        scores.append(
            {
                "group": group,
                "bit": bit,
                "cost": price,
                "post_risk": post_risk,
                "gain": gain,
                "utility": gain - settings.costs.acquisition_weight * price,
                "affordable": spent + price <= settings.budget,
            }
        )
    candidates = sorted(scores, key=lambda entry: (-entry["utility"], entry["bit"]))
    return {
        **result,
        "mask": mask,
        "cost": spent,
        "candidates": candidates,
        "observed": [group for group, bit in BITS.items() if mask & bit],
        "missing": [group for group, bit in BITS.items() if not mask & bit],
        "unavailable": [group for group, bit in BITS.items() if settings.unavailable & bit],
    }


Reader = Callable[[str], np.ndarray]
Predictor = Callable[[int], dict[str, np.ndarray]]


def diagnose(
    registry: Registry,
    reader: Reader,
    settings: Settings = Settings(),
    *,
    order: tuple[str, ...] | None = None,
    predictions: Predictor | None = None,
    post_losses: dict[int, np.ndarray] | None = None,
) -> dict:
    if (
        settings.initial & settings.unavailable
        or cost(settings.initial, settings.group_costs) > settings.budget
    ):
        raise ValueError("The initial sensor set must be available and within budget")
    values = np.full(len(COLUMNS), np.nan)
    mask = 0
    trace: list[dict] = []
    future = (
        post_losses
        if post_losses is not None
        else reference_losses(registry, settings.costs.matrix())
    )

    def acquire(group: str) -> None:
        nonlocal mask
        bit = BITS[group]
        ix = list(columns_for(bit))
        measured = np.asarray(reader(group))
        if measured.shape != (len(ix),) or np.isinf(measured).any():
            raise ValueError(f"Invalid feature vector for {group}")
        values[ix] = measured
        mask |= bit

    for group in GROUPS:
        if settings.initial & BITS[group]:
            acquire(group)
    while True:
        state = evaluate_state(
            registry,
            mask,
            values[list(columns_for(mask))],
            settings,
            future,
            predictions(mask) if predictions else None,
        )
        step = {**state, "acquire": None, "reason": ""}
        trace.append(step)
        affordable = [entry for entry in state["candidates"] if entry["affordable"]]
        if not settings.adaptive:
            step["reason"] = "Requested evidence evaluated."
        elif state["accepted"]:
            step["reason"] = "All components meet the confidence threshold."
        elif not affordable:
            step["reason"] = "No affordable available sensor group remains."
        elif order is not None:
            next_item = next(
                (entry for name in order for entry in affordable if entry["group"] == name), None
            )
            if next_item is not None:
                step["acquire"] = next_item["group"]
            step["reason"] = "Fixed acquisition order." if next_item else "Fixed order exhausted."
        else:
            best = affordable[0]
            if best["utility"] > 0 and best["gain"] >= settings.min_gain:
                step["acquire"] = best["group"]
                step["reason"] = (
                    f"Estimated loss reduction {best['gain']:.3f}, "
                    f"cost-adjusted value {best['utility']:.3f}."
                )
            else:
                step["reason"] = "No affordable group has sufficient estimated improvement."
        if step["acquire"] is None:
            return {
                **state,
                "trace": trace,
                "stop_reason": step["reason"],
                "budget": settings.budget,
            }
        acquire(step["acquire"])


def feature_reader(row: np.ndarray) -> Reader:
    def read(group: str) -> np.ndarray:
        return row[list(columns_for(BITS[group]))]

    return read
