from dataclasses import dataclass

import numpy as np

from .data import Dataset
from .features import extract, names
from .models import Registry, load_registry
from .robustness import corrupt
from .schema import CHANNELS, SEED


def telemetry(data: Dataset, cycle: int, channel: str, points: int) -> dict:
    rate, unit = CHANNELS[channel]
    x = data.signals[channel][cycle]
    indices = np.linspace(0, len(x) - 1, min(points, len(x)), dtype=int)
    return {
        "channel": channel,
        "rate": rate,
        "unit": unit,
        "samples": len(x),
        "points": [[float(i / rate), float(x[i])] for i in indices],
        "features": dict(zip(names(channel), extract(x[None, :], rate)[0].tolist(), strict=True)),
    }


def paired_signal(
    data: Dataset, cycle: int, channel: str, kind: str, intensity: float, seed: int = SEED
) -> dict:
    recorded = telemetry(data, cycle, channel, 240)
    x = data.signals[channel][cycle]
    changed = corrupt(x, kind, intensity, seed)
    ix = np.linspace(0, len(x) - 1, min(240, len(x)), dtype=int)
    simulated = (
        [[float(j / recorded["rate"]), float(changed[j])] for j in ix] if kind != "missing" else []
    )
    return {**recorded, "simulated": simulated, "kind": kind, "intensity": intensity, "seed": seed}


@dataclass
class Service:
    data: Dataset
    registry: Registry
    manifest: dict

    @classmethod
    def load(cls) -> "Service":
        data = Dataset()
        registry, manifest = load_registry()
        return cls(data, registry, manifest)

    @property
    def model_id(self) -> str:
        return str(self.manifest["bundle_sha256"])

    def cases(self, offset: int, limit: int) -> list[dict]:
        return [
            {"cycle": cycle, "partition": "test", "stable": bool(self.data.profile[cycle, 4] == 0)}
            for cycle in self.manifest["split"]["partitions"]["test"][offset : offset + limit]
        ]
