import csv
import json

import numpy as np
import pytest

from hydroscope.budget import run
from hydroscope.features import COLUMNS
from hydroscope.schema import BENCHMARKS, TARGETS
from hydroscope.splits import Split


def test_training_and_mask_choice_do_not_depend_on_test_labels():
    rng = np.random.default_rng(447)
    features = rng.normal(size=(80, len(COLUMNS)))
    labels = np.column_stack([np.resize(c, 80) for c in TARGETS.values()])
    rows = dict(
        train=np.arange(40),
        calibration=np.arange(40, 50),
        policy=np.arange(50, 60),
        test=np.arange(60, 80),
    )
    split = Split(rows, np.arange(80) // 10, 10, np.array([]))
    result, cases = run(features, labels, split)
    altered = labels.copy()
    altered[60:] = altered[60:][::-1]
    other, alternates = run(features, altered, split)
    assert result["policy_accuracy"] == other["policy_accuracy"]
    assert result["extra"] == other["extra"]
    assert [c[:5] for c in cases] == [c[:5] for c in alternates]
    assert len(cases) == 100
    with pytest.raises(ValueError, match="Overlapping"):
        run(features, labels, Split(rows, np.zeros(80), 10, np.array([])))


def test_committed_evidence_balances_every_quota():
    report = json.loads((BENCHMARKS / "equal_budget.json").read_text())
    with (BENCHMARKS / "equal_budget.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert report["cycles"] == 284
    assert len(rows) == 284 * 5
    for record in report["rows"]:
        subset = [r for r in rows if int(r["quota_percent"]) == record["percent"]]
        assert len({r["cycle"] for r in subset}) == len(subset) == 284
        assert len({r["block"] for r in subset}) == report["blocks"]
        assert sum(int(r["fixed_upgrade"]) for r in subset) == record["upgrades"]
        assert sum(int(r["ranked_upgrade"]) for r in subset) == record["upgrades"]
        difference = sum(int(r["correct_components_difference"]) for r in subset)
        assert record["cost"] == 3 * 284 + 2 * record["upgrades"]
        assert record["ranked"]["correct"] - record["fixed"]["correct"] == difference
        assert record["delta_pp"] == pytest.approx(100 * difference / (284 * 4))
        assert record["wins"] + record["ties"] + record["losses"] == 284
        if record["percent"] in (0, 100):
            assert record["fixed"] == record["ranked"]
