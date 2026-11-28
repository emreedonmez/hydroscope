from types import SimpleNamespace

import numpy as np
import pytest

from hydroscope.diagnostics import (
    DecisionCosts,
    Settings,
    cost,
    diagnose,
    losses,
    neighbors,
    summarize,
)
from hydroscope.features import COLUMNS, columns_for
from hydroscope.schema import BITS, NORMAL, SEVERE, TARGETS


@pytest.fixture
def registry():
    def predict(mask, x):
        assert x.shape[1] == len(columns_for(mask))
        return {
            target: np.full((len(x), len(labels)), 1 / len(labels))
            for target, labels in TARGETS.items()
        }

    probabilities = {}
    for mask in range(1, 16):
        probabilities[mask] = {}
        for target, labels in TARGETS.items():
            rows = np.zeros((40, len(labels)))
            rows[:, labels.index(NORMAL[target])] = 1
            probabilities[mask][target] = rows
    return SimpleNamespace(
        reference=np.zeros((40, len(COLUMNS))),
        scale=np.ones(len(COLUMNS)),
        reference_predictions=probabilities,
        predict=predict,
    )


def test_budget_unavailable_and_no_hidden_observations(registry):
    acquired = []

    def read(group):
        if group != "flow_power":
            pytest.fail(f"Unexpected read of hidden {group}")
        acquired.append(group)
        return np.zeros(len(columns_for(BITS[group])))

    config = Settings(budget=2, unavailable=BITS["vibration"] | BITS["temperature"])
    result = diagnose(registry, read, config)
    assert acquired == ["flow_power"]
    assert result["cost"] == 2
    assert [step["mask"] for step in result["trace"]] == [0, BITS["flow_power"]]
    assert result["stop_reason"] == "No affordable available sensor group remains."
    assert not result["accepted"]
    assert all(component["action"] == "Uncertain" for component in result["components"])
    assert diagnose(registry, read, config) == result


def test_manual_and_initial_groups(registry):
    acquired = []

    def read(group):
        acquired.append(group)
        return np.zeros(len(columns_for(BITS[group])))

    result = diagnose(registry, read, Settings(initial=3, adaptive=False))
    assert acquired == ["pressure", "flow_power"]
    assert result["cost"] == cost(3)
    assert result["trace"][0]["reason"] == "Requested evidence evaluated."
    with pytest.raises(ValueError, match="within budget"):
        diagnose(registry, read, Settings(budget=0, initial=1))
    with pytest.raises(ValueError, match="available"):
        diagnose(registry, read, Settings(initial=1, unavailable=1))


def test_zero_budget_and_value_threshold_do_not_read(registry):
    def never(_):
        pytest.fail("The policy read an unacquired group")

    assert diagnose(registry, never, Settings(budget=0))["cost"] == 0
    assert (
        "sufficient estimated improvement"
        in diagnose(registry, never, Settings(min_gain=10))["stop_reason"]
    )


def test_configured_group_price_changes_affordability(registry):
    config = Settings(
        budget=1,
        group_costs={
            "pressure": 1,
            "flow_power": 3,
            "temperature": 3,
            "vibration": 3,
        },
    )
    result = diagnose(registry, lambda group: np.zeros(len(columns_for(BITS[group]))), config)
    assert result["observed"] == ["pressure"]
    assert result["cost"] == 1


def test_fixed_order_uses_only_feasible_groups(registry):
    result = diagnose(
        registry,
        lambda group: np.zeros(len(columns_for(BITS[group]))),
        Settings(budget=3),
        order=("flow_power", "pressure", "vibration", "temperature"),
    )
    assert [step["acquire"] for step in result["trace"]] == ["flow_power", "vibration", None]


def test_reference_similarity_drops_missing_coordinates(registry):
    assert len(neighbors(registry, 0, np.empty(0))) == 40
    width = len(columns_for(8))
    results = neighbors(registry, 8, np.r_[np.nan, np.zeros(width - 1)])
    assert np.array_equal(results, np.arange(32))


def test_expected_loss_uses_documented_labels_and_costs():
    probabilities = {}
    for target, labels in TARGETS.items():
        rows = np.zeros((1, len(labels)))
        rows[:, labels.index(SEVERE[target])] = 1
        probabilities[target] = rows
    settings = DecisionCosts()
    answer = summarize(probabilities, 0.8, settings.matrix())
    assert answer["accepted"]
    assert all(row["action"] == "High-priority inspection" for row in answer["components"])
    assert np.array_equal(losses(probabilities["pump"], "pump", settings.matrix()), [[12, 5, 0]])
