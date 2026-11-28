from itertools import combinations

import numpy as np
import pytest

from hydroscope.models import fit_temperature, scale_probabilities
from hydroscope.robustness import KINDS, corrupt
from hydroscope.schema import TARGETS
from hydroscope.splits import PARTITIONS, make_split, selection_folds


@pytest.fixture
def labels():
    return np.column_stack([np.resize(classes, 2205) for classes in TARGETS.values()])


def test_proxy_blocks_and_folds_are_disjoint(labels):
    split = make_split(labels)
    assert np.array_equal(split.rows["test"], make_split(labels).rows["test"])
    for a, b in combinations(PARTITIONS, 2):
        left, right = split.rows[a], split.rows[b]
        assert not np.intersect1d(left, right).size
        assert not np.intersect1d(split.block[left], split.block[right]).size
        assert not np.intersect1d(np.r_[left - 1, left + 1], right).size
    for fit, valid in selection_folds(split, labels):
        assert set(fit) | set(valid) <= set(split.rows["train"])
        assert not np.intersect1d(split.block[fit], split.block[valid]).size


def test_held_out_rows_use_disjoint_blocks(labels):
    reserved = np.arange(100, 142)
    split = make_split(labels, reserved=reserved)
    assert set(split.rows["test"]) <= set(reserved)
    for name in PARTITIONS[:3]:
        assert not np.intersect1d(split.block[split.rows[name]], split.block[reserved]).size


def test_calibration_preserves_order_and_normalizes_probabilities():
    p = np.array([[0.96, 0.03, 0.01], [0.10, 0.80, 0.10], [0.30, 0.10, 0.60], [0.90, 0.10, 0]])
    labels = np.array([3, 20, 100, 100])
    temperature = fit_temperature(p, labels, (3, 20, 100))
    calibrated = scale_probabilities(p, temperature)
    assert np.allclose(calibrated.sum(axis=1), 1)
    assert np.array_equal(p.argmax(axis=1), calibrated.argmax(axis=1))
    assert temperature > 1
    with pytest.raises(ValueError, match="lacks a class"):
        fit_temperature(p[:2], labels[:2], (3, 20, 100))


@pytest.mark.parametrize("kind", KINDS)
def test_corruption_is_reproducible_and_immutable(kind):
    signal = np.linspace(-2, 8, 600)
    signal[-1] = 50
    original = signal.copy()
    change = corrupt(signal, kind, 1, 447)
    assert np.array_equal(change, corrupt(signal, kind, 1, 447), equal_nan=True)
    assert np.array_equal(signal, original)
    assert not np.array_equal(change, signal)
    if kind != "missing":
        assert np.array_equal(corrupt(signal, kind, 0, 447), signal)
