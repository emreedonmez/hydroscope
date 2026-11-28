import json
from itertools import combinations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from hydroscope.api import app
from hydroscope.aviation import FILES, GROUPS, SYSTEM, PumpData, aligned_signal, folds
from hydroscope.fitted_q import FittedQ
from hydroscope.policy_study import case_scores, matched_mix, mixing_draw, paired
from hydroscope.research_api import REPLAY_PATH, frames
from hydroscope.research_data import Evidence, System, Target, study_partitions
from hydroscope.risk_policy import Loss, Policy, Reference, execute
from hydroscope.uncertainty import cutoff, prediction_sets


def evidence(size=32):
    spec = System(
        "test",
        ("pressure", "vibration"),
        (3, 1),
        ((), (0,), (1,), (0, 1)),
        (Target("condition", ("normal", "severe"), (0, 2)),),
    )
    labels = (np.arange(size) % 2).reshape(-1, 1)
    x = np.column_stack([labels[:, 0], labels[:, 0]])

    def predict(mask, values):
        p = values[:, 0] * 0.98 + 0.01 if mask else np.full(len(values), 0.5)
        return (np.column_stack([1 - p, p]),)

    return Evidence(spec, np.arange(size), x, predict), labels


def test_aviation_adapter_keeps_whole_recordings():
    rows = list(FILES.values())
    data = PumpData(
        np.zeros((len(rows), 3)),
        np.array([j for j, _ in rows])[:, None],
        np.arange(len(rows)),
        np.array([n for _, n in rows]),
        np.zeros(len(rows)),
        np.empty(0),
        0,
        tuple(FILES),
    )
    assert GROUPS == ("pressure", "flow", "vibration")
    assert len(SYSTEM.columns[7]) == 7 * 16
    results = folds(data)
    assert set(np.concatenate([test for _, test in results])) == set(range(11))
    for train, test in results:
        assert not (set(data.groups[train]) & set(data.groups[test]))
    assert np.array_equal(
        aligned_signal(np.array([0, 0.01, np.nan]), np.array([1, 2, np.nan]), 100), [1, 2]
    )
    with pytest.raises(ValueError, match="availability"):
        aligned_signal(np.array([0, 0.01]), np.array([1, np.nan]), 100)
    with pytest.raises(ValueError, match="grid"):
        aligned_signal(np.array([0, 0.02]), np.array([1, 2]), 100)


def test_partitions_reject_shared_groups():
    blocks = np.repeat(np.arange(9), 4)
    split = {
        "train": np.arange(8),
        "calibration": np.arange(8, 12),
        "policy": np.arange(12, 28),
        "test": np.arange(28, 36),
    }
    parts = study_partitions(split, blocks)
    names = ("train", "calibration", "reference", "selection", "conformal", "test")
    for a, b in combinations(names, 2):
        assert not (set(blocks[parts[a]]) & set(blocks[parts[b]]))
    with pytest.raises(ValueError, match="shares a group"):
        study_partitions({**split, "test": np.r_[12, split["test"]]}, blocks)


def test_risk_policy_cannot_read_hidden_or_offline_evidence():
    reference, labels = evidence()
    ref = Reference(reference, np.ones(2), Loss())
    observed_masks = []

    class Audited:
        system = reference.system
        case_ids = reference.case_ids

        def observe(self, rows, mask):
            assert mask in (0, 2)
            observed_masks.append(mask)
            return reference.observe(rows, mask)

    outcome = execute(Audited(), Policy("risk_aware", 1), Loss(), ref, unavailable=1)
    assert observed_masks == [0, 2]
    assert (outcome.cost == 1).all()
    assert (outcome.mask == 2).all()
    np.testing.assert_array_equal(
        case_scores(outcome, labels, reference.system, Loss())["correct"], True
    )
    np.testing.assert_array_equal(
        case_scores(outcome, 1 - labels, reference.system, Loss())["correct"], False
    )
    assert len(observed_masks) == 2, "Evaluation labels must not trigger sensor reads"


def test_fitted_q_is_deterministic_and_respects_hard_cap():
    ref, labels = evidence()
    settings = Policy("fitted_q", 1)
    policy = FittedQ(ref, labels, Loss(), 1, 3)
    a = execute(ref, settings, Loss(), learner=policy)
    b = execute(ref, settings, Loss(), learner=FittedQ(ref, labels, Loss(), 1, 3))
    assert (a.cost <= 1).all()
    assert (a.mask == 2).all()
    np.testing.assert_array_equal(a.mask, b.mask)
    np.testing.assert_array_equal(a.actions, b.actions)
    assert np.all(execute(ref, settings, Loss(), learner=policy, unavailable=2).cost == 0)


def test_mixture_is_calibrated_on_inputs_and_draws_follow_case_ids():
    low = Policy("pressure_first", 3)
    high = Policy("pressure_first", 8)
    assert matched_mix([(low, 3, 1)], 5.6) is None
    plan = matched_mix([(low, 3, 1), (high, 7, 0.5)], 5.6)
    assert plan is not None
    assert plan["high_probability"] == pytest.approx(0.65)
    np.testing.assert_allclose(mixing_draw(np.array([5, 19])), mixing_draw(np.array([19, 5]))[::-1])


def test_conformal_uses_finite_sample_rank():
    scores = np.arange(1, 11) / 10
    assert cutoff(scores, 0.2) == 0.9
    assert cutoff(scores[:3], 0.05) == 1.0
    np.testing.assert_array_equal(prediction_sets(np.array([[0.8, 0.2]]), 0.25), [[True, False]])


def test_paired_uncertainty_preserves_common_group_order():
    ref, labels = evidence()
    full = execute(ref, Policy("all", 4), Loss())
    none = execute(ref, Policy("fixed_mask", 0), Loss())
    result, rows = paired(
        full, none, labels, ref.system, Loss(), np.arange(len(labels)) // 4, ref.case_ids
    )
    assert result["difference"]["accuracy"] == 0.5
    assert result["interval_95"]["accuracy"] == [0.5, 0.5]
    assert len(rows) == len(labels)


def test_websocket_replays_a_bounded_recording():
    catalog = json.loads(REPLAY_PATH.read_text(encoding="utf-8"))
    case = catalog["systems"]["aviation"]["cases"][0]
    channel, signal = next(iter(case["signals"].items()))
    with TestClient(app) as client:
        response = client.get("/api/v2/replay")
        assert response.status_code == 200
        url = f"/api/v2/replay/stream?dataset=aviation&case={case['id']}&channel={channel}&speed=16"
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(url, headers={"origin": "https://unrelated.invalid"}),
        ):
            pytest.fail("Untrusted WebSocket origin was accepted")
        with client.websocket_connect(
            url,
            headers={"origin": "http://testserver"},
        ) as socket:
            metadata = socket.receive_json()
            assert metadata["mode"] == "recorded"
            assert metadata["frames"] <= 20
            chunks = [socket.receive_json() for _ in range(metadata["frames"])]
            assert [chunk["points"] for chunk in chunks] == frames(signal["points"])
            assert socket.receive_json() == {"kind": "complete"}
