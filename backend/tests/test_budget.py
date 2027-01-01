import numpy as np
import pytest

from hydroscope.budget import compare, schedule, score


def test_exact_quota_and_tie_breaks():
    values = np.array([0.5, 0.8, 0.8, 0.1, 0.7])
    assert np.flatnonzero(schedule(values, 1, ranked=True)).tolist() == [1]
    assert np.flatnonzero(schedule(values, 2, ranked=False)).tolist() == [1, 3]
    for k in range(6):
        assert schedule(values, k, ranked=True).sum() == k
        assert schedule(values, k, ranked=False).sum() == k


@pytest.mark.parametrize(("scores", "n"), [([1.0], -1), ([0.5], 2), ([np.nan], 0), ([], 0)])
def test_bad_inputs(scores, n):
    with pytest.raises(ValueError):
        schedule(np.asarray(scores), n, ranked=True)


def test_paired_counts_and_endpoints():
    truth = np.tile([3, 73, 2, 90], (4, 1))
    pressure = np.tile([20, 80, 1, 100], (4, 1))
    extra = pressure.copy()
    extra[0] = truth[0]

    def run(k):
        return compare(
            truth, pressure, extra, np.array([1, 0.4, 0.2, 0.1]), np.array([1, 1, 2, 2]), k
        )[0]

    assert run(0)["delta_pp"] == run(4)["delta_pp"] == 0
    mid = run(2)
    assert mid["cost"] == 16
    assert mid["delta_pp"] == 25
    assert mid["block_range"] == [0, 50]
    assert mid["wins"] == 1 and mid["ties"] == 3
    assert mid["ranked"]["severe_recall"] == 0.25
    assert score(pressure, pressure)["severe_recall"] is None
