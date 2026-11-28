import numpy as np

from .data import Dataset
from .features import COLUMNS, extract, names
from .schema import CHANNELS, SEED

KINDS = ("missing", "noise", "bias", "drift", "stuck", "clip")


def corrupt(signal: np.ndarray, kind: str, intensity: float, seed: int) -> np.ndarray:
    if kind not in KINDS or not 0 <= intensity <= 3:
        raise ValueError("Unknown corruption or intensity outside [0, 3]")
    x = np.asarray(signal, dtype=np.float64)
    if kind == "missing":
        return np.full_like(x, np.nan)
    if intensity == 0:
        return x.copy()
    midpoint = np.median(x, axis=-1, keepdims=True)
    scale = np.maximum(x.std(axis=-1, keepdims=True), 0.005 * np.maximum(np.abs(midpoint), 1))
    if kind == "noise":
        return x + np.random.default_rng(seed).normal(size=x.shape) * intensity * scale
    if kind == "bias":
        return x + intensity * scale
    if kind == "drift":
        return x + np.linspace(0, 1, x.shape[-1]) * intensity * scale
    if kind == "stuck":
        point = max(0, x.shape[-1] - int(np.ceil(x.shape[-1] * intensity / 3)))
        output = x.copy()
        output[..., point:] = x[..., point : point + 1]
        return output
    width = scale * (3.25 - intensity)
    return np.clip(x, midpoint - width, midpoint + width)


def corrupted_features(
    data: Dataset,
    ids: np.ndarray,
    channel: str,
    kind: str,
    intensity: float,
    seed: int = SEED,
) -> np.ndarray:
    x = np.array(data.features[ids], copy=True)
    indexes = [COLUMNS.index(name) for name in names(channel)]
    if kind == "missing":
        x[:, indexes] = np.nan
    else:
        signals = corrupt(data.signals[channel][ids], kind, intensity, seed)
        x[:, indexes] = extract(signals, CHANNELS[channel][0])
    return x
