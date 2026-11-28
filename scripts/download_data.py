import argparse
from pathlib import Path

from hydroscope.data import download

parser = argparse.ArgumentParser(
    description="Cache the checksum-pinned UCI 447 archive"
)
parser.add_argument(
    "--archive", type=Path, help="Copy a manually downloaded official ZIP"
)
args = parser.parse_args()
print(download(args.archive))
