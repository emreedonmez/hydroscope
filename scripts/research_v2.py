import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from hydroscope.research import run
from hydroscope.risk_policy import LOSSES

parser = argparse.ArgumentParser(
    description="Execute the HydroScope V2 research protocol"
)
parser.add_argument(
    "--loss-config",
    type=Path,
    help="JSON overrides keyed by the predefined scenario names",
)
parser.add_argument(
    "--output-dir",
    type=Path,
    help="Store a separate experiment outside the published export paths",
)
args = parser.parse_args()

if args.loss_config:
    try:
        raw = json.loads(args.loss_config.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not set(raw) <= set(LOSSES):
            raise ValueError("Unknown cost scenario")
        overrides = {}
        for name, profile in LOSSES.items():
            fields = raw.get(name, {})
            if (
                not isinstance(fields, dict)
                or not set(fields) <= asdict(profile).keys()
            ):
                raise ValueError(f"Unknown cost in {name}")
            overrides[name] = replace(profile, **fields)
        if args.output_dir is None:
            raise ValueError("--output-dir is required for cost overrides")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    run(overrides, args.output_dir)
else:
    run(output_dir=args.output_dir)
