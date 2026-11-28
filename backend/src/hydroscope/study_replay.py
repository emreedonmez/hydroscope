"""Export observed-state decision evidence without exposing held-out labels to policies."""

import json

import numpy as np

from .research_data import Evidence, System
from .risk_policy import ACTIONS, Policy, Reference, action_loss, execute, feasible
from .schema import ROOT


def groups(system: System) -> list[dict]:
    return [
        {"key": name, "bit": 1 << j, "cost": system.prices[j]}
        for j, name in enumerate(system.groups)
    ]


def snapshots(evidence: Evidence, reference: Reference, settings: Policy) -> dict:
    system = evidence.system
    states = {}
    for mask in range(system.full_mask + 1):
        observed = evidence.observe(np.array([0]), mask)
        choices = feasible(system, mask, system.price(system.full_mask))
        gain = (
            reference.gain(observed, [mask | bit for bit in choices], settings.neighbors)[0]
            if choices
            else []
        )
        components = []
        risks = action_loss(observed.probabilities, system, reference.loss)
        for index, target in enumerate(system.targets):
            p = observed.probabilities[index][0]
            components.append(
                {
                    "key": target.name,
                    "condition": target.labels[int(p.argmax())],
                    "confidence": float(p.max()),
                    "action": ACTIONS[int(risks[0, index].argmin())],
                    "risk": float(risks[0, index].min()),
                    "probabilities": dict(zip(target.labels, p.tolist(), strict=True)),
                }
            )
        states[str(mask)] = {
            "mask": mask,
            "cost": system.price(mask),
            "components": components,
            "candidates": [
                {
                    "bit": bit,
                    "cost": system.price(bit),
                    "gain": float(gain[i]),
                    "score": float(gain[i] / system.price(bit) - reference.loss.acquisition),
                    "group": system.groups[bit.bit_length() - 1],
                }
                for i, bit in enumerate(choices)
            ],
        }
    decision = execute(evidence, settings, reference.loss, reference)
    return {
        "states": states,
        "min_gain": settings.min_gain,
        "default_path": np.flatnonzero(decision.visited[0]).tolist(),
    }


def uci_samples(studies: dict, selections: dict) -> dict:
    path = ROOT / "frontend/public/replay.json"
    base = json.loads(path.read_text(encoding="utf-8"))
    corpus = studies["balanced"].corpus
    if base["dataset"] != corpus.fingerprint:
        raise ValueError("The V1 replay and UCI corpus have different dataset fingerprints")
    if not {case["cycle"] for case in base["cases"]} <= set(corpus.partitions["test"]):
        raise ValueError("Replay samples must belong to the UCI test partition")
    samples = []
    for case in base["cases"]:
        row = case["cycle"]
        evidence = Evidence(
            corpus.system, np.array([row]), corpus.features[row : row + 1], corpus.predict
        )
        forecasts = {}
        for name, study in studies.items():
            settings = next(
                p
                for p in selections[name]["hard_budget"]
                if p["name"] == "risk_aware" and p["budget"] == 8
            )
            forecasts[name] = snapshots(evidence, study.reference, Policy(**settings))
        channels = {
            "PS1": "pressure",
            "FS1": "flow_power",
            "TS1": "temperature",
            "VS1": "vibration",
        }
        samples.append(
            {
                "id": row,
                "label": f"Cycle {row + 1:04}",
                "duration": 60,
                "recording": "UCI 447",
                "signals": {
                    key: {**case["telemetry"][key], "group": group}
                    for key, group in channels.items()
                },
                "forecasts": forecasts,
            }
        )
    return {
        "title": "UCI hydraulic test rig",
        "calibrated": True,
        "groups": groups(corpus.system),
        "cases": samples,
    }
