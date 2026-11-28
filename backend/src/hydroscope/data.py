import hashlib
import json
import shutil
import stat
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from .features import COLUMNS, FEATURE_VERSION, extract
from .schema import CHANNELS, DATA, DERIVED, ROWS, SECONDS, TARGETS

URL = "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"
SHA256 = "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"
ARCHIVE = DATA / "uci447.zip"
CACHE = DATA / f"uci447-features-v{FEATURE_VERSION}"
EXPECTED = {f"{name}.txt" for name in CHANNELS | DERIVED} | {
    "profile.txt",
    "description.txt",
    "documentation.txt",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object, *, newline: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline=newline,
    )
    temp.replace(path)


def validate_members(archive: ZipFile) -> None:
    entries = archive.infolist()
    if len(entries) != len(EXPECTED) or {entry.filename for entry in entries} != EXPECTED:
        raise ValueError("UCI archive filenames differ from the official release")
    for entry in entries:
        if (
            entry.is_dir()
            or stat.S_ISLNK(entry.external_attr >> 16)
            or entry.file_size > 100_000_000
        ):
            raise ValueError(f"Invalid archive member: {entry.filename}")


def verify(path: Path) -> None:
    if not path.is_file() or sha256(path) != SHA256:
        raise ValueError(f"Missing or invalid UCI 447 archive: {path}")
    with ZipFile(path) as archive:
        validate_members(archive)


def download(source: Path | None = None) -> Path:
    if source is None and ARCHIVE.exists():
        verify(ARCHIVE)
        return ARCHIVE
    DATA.mkdir(parents=True, exist_ok=True)
    temp = ARCHIVE.with_suffix(".part")
    try:
        if source is not None:
            verify(source)
            if source.resolve() == ARCHIVE.resolve():
                return ARCHIVE
            shutil.copyfile(source, temp)
        else:
            with urlopen(URL, timeout=60) as response, temp.open("wb") as destination:
                total = 0
                while block := response.read(1024 * 1024):
                    total += len(block)
                    if total > 90_000_000:
                        raise ValueError("UCI archive exceeds the transfer limit")
                    destination.write(block)
        verify(temp)
        temp.replace(ARCHIVE)
    finally:
        temp.unlink(missing_ok=True)
    return ARCHIVE


def read_matrix(archive: ZipFile, name: str, width: int) -> np.ndarray:
    with archive.open(f"{name}.txt") as stream:
        matrix = np.loadtxt(stream, delimiter="\t", dtype=np.float32, ndmin=2, comments=None)
    if matrix.shape != (ROWS, width) or not np.isfinite(matrix).all():
        raise ValueError(f"{name}: expected ({ROWS}, {width}) finite entries, found {matrix.shape}")
    return matrix


def prepare() -> None:
    verify(ARCHIVE)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "manifest.json").unlink(missing_ok=True)
    batches = []
    with ZipFile(ARCHIVE) as archive:
        profile = read_matrix(archive, "profile", 5)
        for index, classes in enumerate([*TARGETS.values(), (0, 1)]):
            if set(profile[:, index]) != set(classes):
                raise ValueError(f"Unexpected profile classes in column {index}")
        for channel, (rate, _) in (CHANNELS | DERIVED).items():
            print(f"Validating {channel} at {rate} Hz", flush=True)
            x = read_matrix(archive, channel, rate * SECONDS)
            if channel in CHANNELS:
                np.save(CACHE / f"{channel}.npy", x, allow_pickle=False)
                batches.append(
                    np.vstack([extract(x[i : i + 128], rate) for i in range(0, ROWS, 128)])
                )
    np.save(CACHE / "features.npy", np.column_stack(batches), allow_pickle=False)
    np.save(CACHE / "profile.npy", profile.astype(np.int16), allow_pickle=False)
    write_json(
        CACHE / "manifest.json",
        {
            "version": "UCI 447 (2018 distribution)",
            "sha256": SHA256,
            "rows": ROWS,
            "feature_version": FEATURE_VERSION,
            "columns": COLUMNS,
            "source": URL,
        },
    )


class Dataset:
    def __init__(self) -> None:
        self.manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
        self.features = np.load(CACHE / "features.npy", mmap_mode="r", allow_pickle=False)
        self.profile = np.load(CACHE / "profile.npy", mmap_mode="r", allow_pickle=False)
        if (
            self.manifest["sha256"] != SHA256
            or tuple(self.manifest["columns"]) != COLUMNS
            or self.manifest["feature_version"] != FEATURE_VERSION
            or self.features.shape != (ROWS, len(COLUMNS))
            or self.profile.shape != (ROWS, 5)
            or not np.isfinite(self.features).all()
        ):
            raise ValueError("Feature cache schema mismatch. Run prepare_data.py.")
        self.signals = {
            channel: np.load(CACHE / f"{channel}.npy", mmap_mode="r", allow_pickle=False)
            for channel in CHANNELS
        }
        for channel, values in self.signals.items():
            if values.shape != (ROWS, CHANNELS[channel][0] * SECONDS):
                raise ValueError(f"Incorrect cached dimensions for {channel}")
