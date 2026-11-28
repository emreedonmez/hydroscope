"""Budget-bounded policy execution. The engine alone reveals the selected sensor groups."""

from dataclasses import dataclass, fields
from math import isfinite

import numpy as np
from scipy.spatial.distance import cdist

from .research_data import Evidence, Observed, System, Target
from .schema import SEED

STOP = -1
ABSTAIN = -2
ACTIONS = ("Normal", "Inspect", "High-priority inspection", "Abstain")


@dataclass(frozen=True)
class Loss:
    unnecessary: float = 1
    missed_minor: float = 4
    underestimated: float = 5
    missed_severe: float = 12
    acquisition: float = 0.05
    abstention: float = 1.5

    def __post_init__(self) -> None:
        for item in fields(self):
            cost = getattr(self, item.name)
            if not isinstance(cost, (int, float)) or not isfinite(cost) or cost < 0:
                raise ValueError(f"{item.name} must be a finite non-negative cost")

    def matrix(self, target: Target, *, operational: bool = True) -> np.ndarray:
        matrix = np.asarray(
            [
                [0, self.missed_minor, self.missed_severe],
                [self.unnecessary, 0, self.underestimated],
                [3 * self.unnecessary, 2 * self.unnecessary, 0],
                [self.abstention] * 3,
            ]
        )
        return matrix[: 4 if operational else 3, list(target.severity)]


LOSSES = {
    "balanced": Loss(),
    "severe_sensitive": Loss(missed_minor=5, underestimated=9, missed_severe=24, abstention=2),
    "inspection_sensitive": Loss(
        unnecessary=3, missed_minor=3, underestimated=4, missed_severe=12, abstention=1.8
    ),
}
LEGACY = Loss(acquisition=0.025)


def action_loss(
    probabilities: tuple[np.ndarray, ...], system: System, loss: Loss, *, operational: bool = True
) -> np.ndarray:
    return np.stack(
        [
            p @ loss.matrix(target, operational=operational).T
            for p, target in zip(probabilities, system.targets, strict=True)
        ],
        axis=1,
    )


class Reference:
    def __init__(
        self, evidence: Evidence, scale: np.ndarray, loss: Loss, *, operational: bool = True
    ):
        self.evidence = evidence
        self.scale = scale
        self.loss = loss
        self.operational = operational
        self.states = {
            mask: evidence.observe(np.arange(len(evidence.case_ids)), mask)
            for mask in range(evidence.system.full_mask + 1)
        }
        self.risks = {
            mask: action_loss(state.probabilities, evidence.system, loss, operational=operational)
            .min(axis=2)
            .mean(axis=1)
            for mask, state in self.states.items()
        }

    def gain(self, state: Observed, next_masks: list[int], k: int) -> np.ndarray:
        cols = list(self.evidence.system.columns[state.mask])
        if cols:
            scale = self.scale[cols]
            distances = cdist(
                state.features / scale, self.states[state.mask].features / scale, "sqeuclidean"
            )
            indices = np.argsort(distances, axis=1, kind="stable")[:, :k]
            future = np.column_stack(
                [self.risks[mask][indices].mean(axis=1) for mask in next_masks]
            )
        else:
            future = np.array([self.risks[mask].mean() for mask in next_masks])[None, :]
        current = (
            action_loss(
                state.probabilities, self.evidence.system, self.loss, operational=self.operational
            )
            .min(axis=2)
            .mean(axis=1)
        )
        return current[:, None] - future


@dataclass(frozen=True)
class Policy:
    name: str
    budget: int
    confidence: float = 0.8
    neighbors: int = 16
    min_gain: float = 0.02
    fixed_mask: int = 0
    q_depth: int = 4


@dataclass
class Outcomes:
    mask: np.ndarray
    cost: np.ndarray
    probabilities: tuple[np.ndarray, ...]
    actions: np.ndarray
    expected_loss: np.ndarray
    visited: np.ndarray

    def choose(self, other: "Outcomes", select_other: np.ndarray) -> "Outcomes":
        return Outcomes(
            np.where(select_other, other.mask, self.mask),
            np.where(select_other, other.cost, self.cost),
            tuple(
                np.where(select_other[:, None], b, a)
                for a, b in zip(self.probabilities, other.probabilities, strict=True)
            ),
            np.where(select_other[:, None], other.actions, self.actions),
            np.where(select_other[:, None], other.expected_loss, self.expected_loss),
            np.where(select_other[:, None], other.visited, self.visited),
        )


def feasible(system: System, mask: int, budget: int, unavailable: int = 0) -> list[int]:
    return [
        bit
        for bit in (1 << index for index in range(len(system.groups)))
        if not (mask | unavailable) & bit and system.price(mask | bit) <= budget
    ]


def _actions(
    policy: Policy,
    state: Observed,
    affordable: list[int],
    ids: np.ndarray,
    system: System,
    reference: Reference | None,
    learner,
) -> np.ndarray:
    n = len(ids)
    stop = np.full(n, STOP, dtype=int)
    if policy.name in {"pressure", "all", "fixed_mask"}:
        return stop
    if policy.name == "fitted_q":
        return learner.choose(state, affordable)
    if not affordable:
        return stop
    confident = (
        np.min(np.column_stack([p.max(axis=1) for p in state.probabilities]), axis=1)
        >= policy.confidence
    )
    if policy.name == "pressure_first" and state.mask == 0 and 1 in affordable:
        return np.full(n, 1)
    if policy.name in {"adaptive_v1", "risk_aware"}:
        assert reference is not None
        gain = reference.gain(state, [state.mask | bit for bit in affordable], policy.neighbors)
        prices = np.array([system.price(bit) for bit in affordable])
        if policy.name == "risk_aware":
            scores = gain / prices - reference.loss.acquisition
        else:
            scores = gain - reference.loss.acquisition * prices
        best = scores.argmax(axis=1)
        j = np.arange(n)
        qualifies = (scores[j, best] > 0) & (gain[j, best] >= policy.min_gain)
        if policy.name == "adaptive_v1":
            qualifies &= ~confident
        return np.where(qualifies, np.asarray(affordable)[best], stop)
    if policy.name == "random":
        chosen = np.asarray(
            [
                next(
                    bit
                    for bit in np.random.default_rng([SEED, int(row)]).permutation(
                        [1 << j for j in range(len(system.groups))]
                    )
                    if bit in affordable
                )
                for row in ids
            ]
        )
        # The seeded permutations are case-independent of evidence and stable across caps.
        return np.where(confident, stop, chosen)
    if policy.name == "cheapest":
        bit = min(affordable, key=lambda group: (system.price(group), group))
    elif policy.name == "pressure_first":
        preferred = [1, 2, 8, 4]
        bit = next(candidate for candidate in preferred if candidate in affordable)
    else:
        bit = affordable[0]
    return np.where(confident, stop, bit)


def execute(
    evidence: Evidence,
    policy: Policy,
    loss: Loss,
    reference: Reference | None = None,
    learner=None,
    unavailable: int = 0,
) -> Outcomes:
    system = evidence.system
    n = len(evidence.case_ids)
    starting = {"pressure": 1, "all": system.full_mask, "fixed_mask": policy.fixed_mask}.get(
        policy.name, 0
    )
    if starting & unavailable or system.price(starting) > policy.budget:
        raise ValueError("Initial measurement exceeds budget or includes an offline group")
    mask = np.full(n, starting, dtype=int)
    probabilities = tuple(np.empty((n, len(target.labels))) for target in system.targets)
    actions = np.full((n, len(system.targets)), -1, dtype=int)
    expected = np.empty(actions.shape)
    visited = np.zeros((n, system.full_mask + 1), dtype=bool)
    for current in range(system.full_mask + 1):
        rows = np.flatnonzero((mask == current) & (actions[:, 0] < 0))
        if not len(rows):
            continue
        state = evidence.observe(rows, current)
        visited[rows, current] = True
        available = feasible(system, current, policy.budget, unavailable)
        decisions = _actions(
            policy, state, available, evidence.case_ids[rows], system, reference, learner
        )
        next_groups = decisions > 0
        if not set(decisions).issubset({STOP, ABSTAIN, *available}):
            raise ValueError("Policy selected unavailable or unaffordable evidence")
        mask[rows[next_groups]] |= decisions[next_groups]
        terminal = ~next_groups
        final_rows = rows[terminal]
        if not len(final_rows):
            continue
        p = tuple(values[terminal] for values in state.probabilities)
        values = action_loss(p, system, loss)
        action = values.argmin(axis=2)
        if policy.name == "fitted_q":
            action = np.where(
                decisions[terminal, None] == ABSTAIN, 3, values[:, :, :3].argmin(axis=2)
            )
        elif policy.name != "risk_aware":
            confidence = np.column_stack([item.max(axis=1) for item in p])
            action = np.where(confidence >= policy.confidence, action, 3)
        actions[final_rows] = action
        expected[final_rows] = np.take_along_axis(values, action[:, :, None], axis=2)[:, :, 0]
        for dest, src in zip(probabilities, p, strict=True):
            dest[final_rows] = src
    if (actions < 0).any():
        raise RuntimeError("Policy did not terminate")
    return Outcomes(
        mask,
        np.array([system.price(value) for value in mask]),
        probabilities,
        actions,
        expected,
        visited,
    )
