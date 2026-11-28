import json

import numpy as np
from threadpoolctl import threadpool_limits

from .diagnostics import Settings, diagnose, evaluate_state, feature_reader, reference_losses
from .features import columns_for
from .robustness import KINDS, corrupted_features
from .schema import BENCHMARKS, CHANNELS, ROOT, SEED
from .service import Service, paired_signal, telemetry


def export() -> None:
    service = Service.load()
    target = ROOT / "frontend" / "public"
    benchmark = BENCHMARKS / "results.json"
    if not benchmark.is_file():
        raise FileNotFoundError("Run scripts/benchmark.py before exporting replay")
    provenance = json.loads(benchmark.read_text(encoding="utf-8"))
    if provenance["model_sha256"] != service.model_id:
        raise ValueError(
            "Benchmark results belong to a different model. Re-run scripts/benchmark.py."
        )
    target.mkdir(parents=True, exist_ok=True)
    ids = service.manifest["split"]["partitions"]["test"]
    settings = Settings()
    post = reference_losses(service.registry, settings.costs.matrix())
    cases = []
    with threadpool_limits(limits=1):
        for i in np.linspace(0, len(ids) - 1, 5, dtype=int):
            cycle = ids[i]
            raw = service.data.features[cycle]
            baseline = diagnose(service.registry, feature_reader(raw), settings, post_losses=post)
            robustness = {}
            for kind in KINDS:
                row = corrupted_features(service.data, np.array([cycle]), "PS1", kind, 1, SEED)[0]
                robustness[kind] = {
                    "before": baseline,
                    "after": diagnose(
                        service.registry, feature_reader(row), settings, post_losses=post
                    ),
                    "signal": paired_signal(service.data, cycle, "PS1", kind, 1, SEED),
                }
            cases.append(
                {
                    "cycle": cycle,
                    "stable": bool(service.data.profile[cycle, 4] == 0),
                    "partition": "test",
                    "telemetry": {
                        channel: telemetry(service.data, cycle, channel, 240)
                        for channel in CHANNELS
                    },
                    "states": {
                        mask: evaluate_state(
                            service.registry, mask, raw[list(columns_for(mask))], settings, post
                        )
                        for mask in range(16)
                    },
                    "robustness": robustness,
                }
            )
    descriptor = {
        "format": 1,
        "dataset": service.data.manifest["sha256"],
        "model": service.model_id,
        "cases": cases,
        "policy": {"confidence": settings.confidence, "min_gain": settings.min_gain},
        "source": "UCI 447, Helwig, Pignanelli and Schütze. CC BY 4.0.",
    }
    (target / "replay.json").write_text(
        json.dumps(descriptor, separators=(",", ":"), ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Exported {len(cases)} recorded cases with 16 observed masks each.")
