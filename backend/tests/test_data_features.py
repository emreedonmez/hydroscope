from zipfile import ZipFile

import numpy as np
import pytest

from hydroscope.data import EXPECTED, read_matrix, validate_members
from hydroscope.features import COLUMNS, columns_for, extract, names
from hydroscope.schema import BITS, CHANNELS, DERIVED, ROWS


def test_archive_manifest_requires_exact_members(tmp_path):
    path = tmp_path / "fixture.zip"
    with ZipFile(path, "w") as archive:
        for name in EXPECTED:
            archive.writestr(name, "")
    with ZipFile(path) as archive:
        validate_members(archive)
    with ZipFile(path, "a") as archive:
        archive.writestr("unexpected.txt", "")
    with ZipFile(path) as archive, pytest.raises(ValueError, match="filenames"):
        validate_members(archive)


@pytest.mark.parametrize("text", ["1\t2\t3\n", "1\tnan\n", "1\tinf\n"])
def test_sensor_width_and_finite_values(tmp_path, text):
    path = tmp_path / "fixture.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("PS1.txt", text * ROWS)
    with ZipFile(path) as archive, pytest.raises(ValueError, match="expected"):
        read_matrix(archive, "PS1", 2)


def test_spectral_feature_finds_physical_frequency():
    time = np.arange(600) / 10
    x = np.sin(2 * np.pi * 2 * time)[None, :]
    result = dict(zip(names("FS1"), extract(x, 10)[0], strict=True))
    assert result["FS1.dominant_hz"] == pytest.approx(2)
    assert result["FS1.rms"] == pytest.approx(np.sqrt(0.5))
    assert all("hz" not in name for name in names("TS1"))


def test_constant_and_incorrect_shapes():
    result = dict(zip(names("PS1"), extract(np.full((1, 6000), 18), 100)[0], strict=True))
    assert result["PS1.mean"] == 18
    assert result["PS1.dominant_hz"] == 0
    assert result["PS1.kurtosis"] == 0
    with pytest.raises(ValueError, match="60-second"):
        extract(np.ones((1, 60)), 100)


def test_mask_schema_contains_only_observed_physical_channels():
    pressure = [COLUMNS[index].split(".")[0] for index in columns_for(BITS["pressure"])]
    assert set(pressure) == {f"PS{i}" for i in range(1, 7)}
    assert not set(COLUMNS) & set(DERIVED)
    assert {name.split(".")[0] for name in COLUMNS} == set(CHANNELS)
    assert len(columns_for(15)) == len(COLUMNS)
    assert columns_for(0) == ()
