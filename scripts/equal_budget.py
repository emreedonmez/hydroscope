import argparse
import csv
import io
import json

from hydroscope.budget import run
from hydroscope.data import Dataset
from hydroscope.schema import BENCHMARKS
from hydroscope.splits import make_split


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the UCI equal-budget experiment"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    dataset = Dataset()
    labels = dataset.profile[:, :4]
    results, rows = run(dataset.features, labels, make_split(labels))
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "quota_percent",
            "cycle",
            "block",
            "fixed_upgrade",
            "ranked_upgrade",
            "correct_components_difference",
        ]
    )
    writer.writerows(rows)
    for name, content in [
        ("equal_budget.json", json.dumps(results, indent=2, allow_nan=False) + "\n"),
        ("equal_budget.csv", stream.getvalue()),
    ]:
        path = BENCHMARKS / name
        if args.check:
            if content.encode() != path.read_bytes():
                raise SystemExit("Mismatch in " + name)
        else:
            path.write_bytes(content.encode())
    print(results["extra"], results["cycles"], results["blocks"])
    for row in results["rows"]:
        print(
            row["percent"],
            row["cost"],
            row["fixed"]["correct"],
            row["ranked"]["correct"],
            round(row["delta_pp"], 3),
        )


if __name__ == "__main__":
    main()
