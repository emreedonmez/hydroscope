"""Finite-horizon fitted Q iteration over the monotone sensor acquisition graph."""

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from .research_data import Evidence, Observed
from .risk_policy import ABSTAIN, STOP, Loss, action_loss, feasible
from .schema import SEED


def state_vector(state: Observed, remaining: int) -> np.ndarray:
    entropy = [
        (-p * np.log(np.clip(p, 1e-12, 1))).sum(axis=1) / np.log(p.shape[1])
        for p in state.probabilities
    ]
    return np.column_stack(
        [*state.probabilities, *entropy, np.full(len(state.features), remaining)]
    )


class FittedQ:
    def __init__(self, evidence: Evidence, labels: np.ndarray, loss: Loss, budget: int, depth: int):
        self.system = evidence.system
        self.budget = budget
        self.models: dict[int, dict[int, DecisionTreeRegressor]] = {}
        value: dict[int, np.ndarray] = {}
        rows = np.arange(len(evidence.case_ids))
        for mask in range(self.system.full_mask, -1, -1):
            price = self.system.price(mask)
            if price > budget:
                continue
            state = evidence.observe(rows, mask)
            inputs = state_vector(state, budget - price)
            choice = action_loss(state.probabilities, self.system, loss, operational=False).argmin(
                axis=2
            )
            realized = np.column_stack(
                [
                    loss.matrix(target)[choice[:, j], labels[:, j]]
                    for j, target in enumerate(self.system.targets)
                ]
            ).mean(axis=1)
            targets = {STOP: realized, ABSTAIN: np.full(len(rows), loss.abstention)}
            for bit in feasible(self.system, mask, budget):
                targets[bit] = loss.acquisition * self.system.price(bit) + value[mask | bit]
            self.models[mask] = {
                action: DecisionTreeRegressor(
                    max_depth=depth, min_samples_leaf=8, random_state=SEED
                ).fit(inputs, target)
                for action, target in targets.items()
            }
            value[mask] = np.column_stack(
                [tree.predict(inputs) for tree in self.models[mask].values()]
            ).min(axis=1)

    def choose(self, state: Observed, affordable: list[int]) -> np.ndarray:
        inputs = state_vector(state, self.budget - self.system.price(state.mask))
        actions = [STOP, ABSTAIN, *affordable]
        q = np.column_stack([self.models[state.mask][a].predict(inputs) for a in actions])
        return np.asarray(actions)[q.argmin(axis=1)]
