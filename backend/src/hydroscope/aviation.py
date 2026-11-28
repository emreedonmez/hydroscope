"""Adapter for the versioned Mendeley aviation pump archive. One ZIP member is one group."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256 as digest
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .data import sha256
from .features import SPECTRAL, STATISTICS, extract
from .research_data import System, Target
from .schema import DATA

URL = (
    "https://data.mendeley.com/public-files/datasets/xw8gjjk9km/files/"
    "76881f33-1750-4fc3-8d6b-e348dfa9b495/file_downloaded"
)
SHA256 = "65499ab3d3fb79c012cb3792024105290d6860d773778c9028b02e93c68ab8d9"
BYTES = 196394316
ARCHIVE = DATA / "aviation-v1.zip"
CACHE = DATA / "aviation-features-v2.npz"
PREFIX = "Experimental Data Processing_Retaining Valid Segments"
LABELS = (
    "Healthy state",
    "Wear of the regulation valve",
    "Wear of the servo piston",
    "Wear of the swashplate bearing bush",
)
FILES = {
    f"{PREFIX}/{label}/{recording}.csv": (j, recording)
    for j, label in enumerate(LABELS)
    for recording in range(1, 3 if j == 0 else 4)
}
HEADER = (
    "Inlet pressure",
    "Control port pressure",
    "Drain pressure",
    "Output pressure",
    "X vibration",
    "Y vibration",
    "Z vibration",
    "Output flow",
    "Drain flow",
    "Speed",
    "Torque",
)
# Source Table 2 and timestamps disagree for inlet/output pressure in some files. Exclude both.
CHANNELS = {
    "Control port pressure": (1, 2000, "MPa", "pressure"),
    "Drain pressure": (2, 100, "MPa", "pressure"),
    "Output flow": (7, 100, "recorded units", "flow"),
    "Drain flow": (8, 100, "recorded units", "flow"),
    "X vibration": (4, 1000, "recorded units", "vibration"),
    "Y vibration": (5, 1000, "recorded units", "vibration"),
    "Z vibration": (6, 1000, "recorded units", "vibration"),
}
SECONDS = 5
PREVIEW = 150
GROUPS = ("pressure", "flow", "vibration")
WIDTH = len(STATISTICS + SPECTRAL)
SYSTEM = System(
    "aviation",
    GROUPS,
    (3, 2, 1),
    tuple(
        tuple(
            feature
            for i, channel in enumerate(CHANNELS.values())
            if mask & (1 << GROUPS.index(channel[3]))
            for feature in range(i * WIDTH, (i + 1) * WIDTH)
        )
        for mask in range(8)
    ),
    (Target("pump_condition", LABELS, (0, 1, 1, 1)),),
)


def verify_archive(path: Path) -> None:
    if path.stat().st_size != BYTES or sha256(path) != SHA256:
        raise ValueError("Aviation archive does not match the official version 1")
    with ZipFile(path) as source:
        members = [entry for entry in source.infolist() if not entry.is_dir()]
        if len(members) != len(FILES) or {entry.filename for entry in members} != FILES.keys():
            raise ValueError("Unexpected aviation archive members")
        if any(entry.file_size > 125_000_000 for entry in members):
            raise ValueError("Aviation archive member exceeds size limit")


def download() -> Path:
    if ARCHIVE.is_file():
        verify_archive(ARCHIVE)
        return ARCHIVE
    DATA.mkdir(parents=True, exist_ok=True)
    part = ARCHIVE.with_suffix(".zip.part")
    try:
        with urlopen(URL, timeout=60) as stream, part.open("wb") as out:
            count = 0
            while chunk := stream.read(1024 * 1024):
                count += len(chunk)
                if count > BYTES:
                    raise ValueError("Aviation archive exceeded its official byte count")
                out.write(chunk)
        verify_archive(part)
        part.replace(ARCHIVE)
    finally:
        part.unlink(missing_ok=True)
    return ARCHIVE


def aligned_signal(time: np.ndarray, signal: np.ndarray, rate: int) -> np.ndarray:
    time_valid = np.isfinite(time)
    if not np.array_equal(time_valid, np.isfinite(signal)):
        raise ValueError("Signal and timestamp availability disagree")
    n = int(time_valid.sum())
    if n == 0 or not time_valid[:n].all():
        raise ValueError("Unexpected gap or empty channel in aviation recording")
    if not np.allclose(time[:n], np.arange(n) / rate, atol=1e-5, rtol=0):
        raise ValueError(f"Timestamp grid does not match the selected {rate} Hz channel")
    return signal[:n]


def read_recording(source: ZipFile, name: str) -> dict[str, np.ndarray]:
    with source.open(name) as stream:
        frame = pd.read_csv(stream, dtype=np.float64)
    header = tuple(str(item) for item in frame.columns[1::2])
    english = header == HEADER and all(
        str(item).split(".")[0] == "Time" for item in frame.columns[::2]
    )
    suffixes = (
        "PT2_MPa",
        "PT3_MPa",
        "PT4_MPa",
        "PT5_MPa",
        "X_m/s2",
        "Y_m/s2",
        "Z_m/s2",
        "FM1_L/h",
        "FM2_L/h",
        "_RPM",
        "_N.M",
    )
    localized = (
        name.endswith("Wear of the swashplate bearing bush/2.csv")
        and len(header) == len(suffixes)
        and all(a.endswith(b) for a, b in zip(header, suffixes, strict=True))
        and all(str(item).endswith("_Time") for item in frame.columns[::2])
    )
    if not (english or localized):
        raise ValueError("Aviation CSV header does not match the dataset documentation")
    out = {}
    for channel, (index, rate, _, _) in CHANNELS.items():
        out[channel] = aligned_signal(
            frame.iloc[:, 2 * index].to_numpy(), frame.iloc[:, 2 * index + 1].to_numpy(), rate
        )
    return out


@dataclass(frozen=True)
class PumpData:
    features: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    numbers: np.ndarray
    windows: np.ndarray
    previews: np.ndarray
    duplicates: int
    recording_names: tuple[str, ...]

    def signal(self, case: int, channel: str) -> dict:
        i = tuple(CHANNELS).index(channel)
        _, rate, unit, _ = CHANNELS[channel]
        x, y = self.previews[case, i].T
        return {
            "channel": channel,
            "rate": rate,
            "unit": unit,
            "samples": rate * SECONDS,
            "points": np.column_stack([x, y]).tolist(),
        }

    def source(self, case: int) -> dict:
        return {
            "id": case,
            "recording": self.recording_names[self.groups[case]],
            "start": int(self.windows[case] * SECONDS),
            "duration": SECONDS,
        }


def prepare(path: Path = ARCHIVE, cache: Path = CACHE) -> PumpData:
    verify_archive(path)
    matrix, labels, groups, numbers, spans, fingerprints, previews = [], [], [], [], [], [], []
    with ZipFile(path) as archive:
        for group, (name, (label, number)) in enumerate(FILES.items()):
            signals = read_recording(archive, name)
            windows = min(
                len(signal) // (CHANNELS[key][1] * SECONDS) for key, signal in signals.items()
            )
            if not windows:
                raise ValueError(f"No complete windows in {name}")
            subrows, previews_for_file, raw_windows = [], [], []
            for channel, signal in signals.items():
                rate = CHANNELS[channel][1]
                width = rate * SECONDS
                windows_signal = signal[: windows * width].reshape(windows, width)
                raw_windows.append(windows_signal)
                subrows.append(
                    np.vstack(
                        [
                            extract(batch, rate, SECONDS)
                            for batch in np.array_split(windows_signal, 4)
                        ]
                    )
                )
                ix = np.linspace(0, width - 1, PREVIEW, dtype=int)
                previews_for_file.append(
                    np.stack(
                        [np.broadcast_to(ix / rate, (windows, PREVIEW)), windows_signal[:, ix]],
                        axis=2,
                    )
                )
            for row in range(windows):
                hasher = digest()
                for signal in raw_windows:
                    hasher.update(signal[row].astype("<f8", copy=False).tobytes())
                fingerprints.append(hasher.hexdigest())
            matrix.append(np.column_stack(subrows))
            labels.extend([label] * windows)
            groups.extend([group] * windows)
            numbers.extend([number] * windows)
            spans.extend(range(windows))
            previews.append(np.stack(previews_for_file, axis=1).astype("float32"))
            print(f"Aviation recording {group + 1}/11: {windows} complete windows", flush=True)
    counts = Counter(fingerprints)
    keep = np.array([counts[key] == 1 for key in fingerprints])
    if not keep.any():
        raise ValueError("No unique aviation windows")
    stored = {
        "features": np.concatenate(matrix)[keep],
        "labels": np.array(labels)[keep, None],
        "groups": np.array(groups)[keep],
        "numbers": np.array(numbers)[keep],
        "windows": np.array(spans)[keep],
        "previews": np.concatenate(previews)[keep],
        "duplicates": np.array((~keep).sum()),
        "sha256": np.array(SHA256),
    }
    with cache.with_suffix(".part").open("wb") as output:
        np.savez_compressed(output, **stored)
    cache.with_suffix(".part").replace(cache)
    return load(cache)


def load(cache: Path = CACHE) -> PumpData:
    with np.load(cache, allow_pickle=False) as data:
        if str(data["sha256"]) != SHA256:
            raise ValueError("Aviation feature cache fingerprint does not match")
        return PumpData(
            *(
                data[name]
                for name in ("features", "labels", "groups", "numbers", "windows", "previews")
            ),
            int(data["duplicates"]),
            tuple(path.removeprefix(PREFIX + "/") for path in FILES),
        )


def folds(data: PumpData) -> list[tuple[np.ndarray, np.ndarray]]:
    # Alternate additional third recordings; the first two Healthy files go to different folds.
    bucket = np.where(data.numbers <= 2, data.numbers - 1, data.labels[:, 0] % 2)
    indexes = np.arange(len(bucket))
    result = [(indexes[bucket != fold], indexes[bucket == fold]) for fold in range(2)]
    for train, test in result:
        if set(data.groups[train]) & set(data.groups[test]):
            raise ValueError("Aviation group overlap")
        if any(set(data.labels[ids, 0]) != set(range(len(LABELS))) for ids in (train, test)):
            raise ValueError("Aviation fold does not support all four categories")
    return result
