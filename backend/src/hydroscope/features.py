from functools import lru_cache

import numpy as np

from .schema import BITS, CHANNELS, GROUPS, SECONDS

STATISTICS = (
    "mean",
    "median",
    "std",
    "min",
    "max",
    "rms",
    "q10",
    "q90",
    "range",
    "skew",
    "kurtosis",
    "slope_per_second",
    "energy",
)
SPECTRAL = ("dominant_hz", "spectral_centroid_hz", "power_above_1hz")
FEATURE_VERSION = 1


def names(channel: str) -> tuple[str, ...]:
    rate, _ = CHANNELS[channel]
    return tuple(
        f"{channel}.{feature}" for feature in STATISTICS + (SPECTRAL if rate >= 10 else ())
    )


COLUMNS = tuple(column for channel in CHANNELS for column in names(channel))


@lru_cache(maxsize=16)
def columns_for(mask: int) -> tuple[int, ...]:
    channels = {
        channel for group, members in GROUPS.items() if mask & BITS[group] for channel in members
    }
    return tuple(index for index, column in enumerate(COLUMNS) if column.split(".")[0] in channels)


def extract(signal: np.ndarray, rate: int, seconds: int = SECONDS) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != rate * seconds or not np.isfinite(x).all():
        raise ValueError(f"Expected finite complete {seconds}-second cycles")
    mean = x.mean(axis=1)
    centered = x - mean[:, None]
    std = centered.std(axis=1)
    z = centered / np.where(std > 1e-12, std, 1)[:, None]
    q10, median, q90 = np.quantile(x, [0.1, 0.5, 0.9], axis=1)
    lo, hi = x.min(axis=1), x.max(axis=1)
    energy = np.square(x).sum(axis=1)
    time = (np.arange(x.shape[1]) - (x.shape[1] - 1) / 2) / rate
    result = [
        mean,
        median,
        std,
        lo,
        hi,
        np.sqrt(energy / x.shape[1]),
        q10,
        q90,
        hi - lo,
        (z**3).mean(axis=1),
        np.where(std > 1e-12, (z**4).mean(axis=1) - 3, 0),
        np.einsum("ij,j->i", centered, time) / np.square(time).sum(),
        energy,
    ]
    if rate >= 10:
        bins = np.fft.rfftfreq(x.shape[1], d=1 / rate)[1:]
        power = np.abs(np.fft.rfft(centered * np.hanning(x.shape[1]), axis=1)[:, 1:]) ** 2
        total = power.sum(axis=1)
        denominator = np.where(total > 0, total, 1)
        result.extend(
            [
                np.where(total > 0, bins[power.argmax(axis=1)], 0),
                np.einsum("ij,j->i", power, bins) / denominator,
                power[:, bins >= 1].sum(axis=1) / denominator,
            ]
        )
    return np.column_stack(result)
