import argparse
from pathlib import Path

from hydroscope.aviation import download, prepare

parser = argparse.ArgumentParser(
    description="Verify and prepare aviation pump dataset version 1"
)
parser.add_argument(
    "--archive", type=Path, help="Use a separately downloaded official archive"
)
args = parser.parse_args()
data = prepare(args.archive or download())
print(f"{len(data.features)} unique windows from {len(set(data.groups))} recordings.")
