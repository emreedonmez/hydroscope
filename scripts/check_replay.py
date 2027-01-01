"""Cross-check the published batch comparison without downloads or model fitting."""

import csv
import json
import math
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
QUOTAS = (0, 25, 50, 75, 100)


def check_replay(folder=BENCHMARKS):
    data = json.loads((folder / "equal_budget.json").read_text(encoding="utf-8"))
    if data["protocol"] != "uci-batch-v1" or [
        r["percent"] for r in data["rows"]
    ] != list(QUOTAS):
        raise ValueError("Expected all five UCI batch v1 quotas in order")
    n = data["cycles"]
    if n <= 0:
        raise ValueError("Empty replay")
    groups = {q: {} for q in QUOTAS}
    with (folder / "equal_budget.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            q = int(row["quota_percent"])
            cycle = int(row["cycle"])
            if q not in groups or cycle in groups[q]:
                raise ValueError(
                    f"Unexpected or duplicate row at {q}% for cycle {cycle}"
                )
            fixed = int(row["fixed_upgrade"])
            ranked = int(row["ranked_upgrade"])
            delta = int(row["correct_components_difference"])
            if fixed not in (0, 1) or ranked not in (0, 1) or abs(delta) > 4:
                raise ValueError(f"Invalid decision at {q}% for cycle {cycle}")
            if fixed == ranked and delta:
                raise ValueError(
                    f"Identical decisions disagree at {q}% for cycle {cycle}"
                )
            groups[q][cycle] = (int(row["block"]), fixed, ranked, delta)

    reference = {cycle: value[0] for cycle, value in groups[0].items()}
    if len(reference) != n or len(set(reference.values())) != data["blocks"]:
        raise ValueError("Cycle or block count mismatch")
    lines = []
    for row in data["rows"]:
        q = row["percent"]
        cases = groups[q]
        if {cycle: value[0] for cycle, value in cases.items()} != reference:
            raise ValueError(f"Cycle or block mismatch at {q}%")
        upgrades = n * q // 100
        _, fixed, ranked, changes = zip(*cases.values(), strict=True)
        if not sum(fixed) == sum(ranked) == row["upgrades"] == upgrades:
            raise ValueError(f"Unequal or incorrect upgrade counts at {q}%")
        if row["cost"] != 3 * n + 2 * upgrades:
            raise ValueError(f"Cost mismatch at {q}%")
        diff = sum(changes)
        wins = sum(d > 0 for d in changes)
        losses = sum(d < 0 for d in changes)
        if (wins, changes.count(0), losses) != (
            row["wins"],
            row["ties"],
            row["losses"],
        ):
            raise ValueError(f"Paired cycle outcomes disagree at {q}%")
        if diff != row["ranked"]["correct"] - row["fixed"][
            "correct"
        ] or not math.isclose(diff * 100 / (4 * n), row["delta_pp"], abs_tol=1e-10):
            raise ValueError(f"Correct prediction difference disagrees at {q}%")
        lines.append(
            f"{q:3}% | {upgrades:3} upgrades | {wins:2} wins | {losses:2} losses | {diff:+} correct"
        )
    return lines


if __name__ == "__main__":
    for line in check_replay():
        print(line)
