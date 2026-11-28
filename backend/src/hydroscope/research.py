"""Execute all V2 studies and export verified numerical artifacts."""

import csv
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from threadpoolctl import threadpool_limits

from .aviation import SYSTEM as AVIATION_SYSTEM
from .aviation import load
from .aviation_study import replicate
from .data import write_json
from .policy_study import BOOTSTRAPS, BUDGET_TARGET, Study
from .research_data import uci_corpus
from .risk_policy import LOSSES, Loss
from .schema import BENCHMARKS, ROOT, SEED
from .study_replay import groups, uci_samples
from .uncertainty import conformal_study, novelty_study

RESULTS = BENCHMARKS / "v2_results.json"
CASES = BENCHMARKS / "v2_paired_cases.csv"
METRICS = BENCHMARKS / "v2_metrics.csv"
SELECTION = BENCHMARKS / "v2_selection.json"
REPLAY = ROOT / "frontend/public/research-replay.json"


def run(losses: dict[str, Loss] | None = None, output_dir: Path | None = None) -> dict:
    profiles = LOSSES if losses is None else losses
    if losses is not None and output_dir is None:
        raise ValueError("Custom penalty profiles require a separate output directory")
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        results_path = output_dir / RESULTS.name
        selection_path = output_dir / SELECTION.name
        csv_path = output_dir / CASES.name
        metrics_path = output_dir / METRICS.name
        replay_path = output_dir / REPLAY.name
    else:
        results_path, selection_path, csv_path, replay_path = RESULTS, SELECTION, CASES, REPLAY
        metrics_path = METRICS
    with threadpool_limits(limits=1):
        corpus = uci_corpus()
        data = load()
        studies = {name: Study(corpus, loss) for name, loss in profiles.items()}
        print("Selecting policy settings on development blocks", flush=True)
        selection = {
            "model_sha256": corpus.model_id,
            "dataset_sha256": corpus.fingerprint,
            "seed": SEED,
            "target_mean_cost": BUDGET_TARGET,
            "bootstrap_draws": BOOTSTRAPS,
            "partitions": {key: ids.tolist() for key, ids in corpus.partitions.items()},
            "proxy_block_size": 25,
            "losses": {name: asdict(loss) for name, loss in profiles.items()},
            "policy_selection": {name: study.select() for name, study in studies.items()},
        }
        write_json(selection_path, selection, newline="\n")
        print("Evaluating frozen UCI policies on the original test partition", flush=True)
        all_rows, policies = [], {}
        for name, study in studies.items():
            policies[name], rows = study.evaluate(selection["policy_selection"][name])
            all_rows.extend({"loss_scenario": name, **row} for row in rows)
        print("Measuring coverage and held-combination novelty", flush=True)
        uncertainty = conformal_study(
            studies["balanced"], selection["policy_selection"]["balanced"]
        )
        novelty = novelty_study(corpus)
        print("Replicating on separate aviation pump recording groups", flush=True)
        aviation, cases = replicate(data)
        replay = {
            "format": 2,
            "fingerprints": {"uci": corpus.fingerprint, "aviation": aviation["sha256"]},
            "model_sha256": corpus.model_id,
            "systems": {
                "uci": uci_samples(studies, selection["policy_selection"]),
                "aviation": {
                    "title": "Aviation piston pump",
                    "calibrated": False,
                    "groups": groups(AVIATION_SYSTEM),
                    "cases": cases,
                },
            },
        }
    result = {
        "format": 2,
        "software": {
            package: version(package) for package in ("numpy", "scipy", "pandas", "scikit-learn")
        },
        "uci": {
            "dataset_sha256": corpus.fingerprint,
            "model_sha256": corpus.model_id,
            "test_count": len(corpus.partitions["test"]),
            "target_mean_cost": BUDGET_TARGET,
            "retrospective": True,
            "losses": selection["losses"],
            "policy_studies": policies,
            "conformal": uncertainty,
            "novelty": novelty,
        },
        "aviation": aviation,
    }
    write_json(results_path, result, newline="\n")
    replay_path.write_text(
        json.dumps(
            replay,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    columns = (
        "cost",
        "accuracy",
        "macro_f1",
        "severe_recall",
        "severe_intervention_recall",
        "expected_loss",
        "realized_loss",
        "total_loss",
        "coverage",
        "abstention",
    )
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "dataset",
                "loss",
                "comparison",
                "policy",
                "hard_budget",
                "cost_deviation",
                *columns,
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        for dataset, scenarios in (
            ("uci", policies),
            ("aviation", {"balanced": {"curves": aviation["policy_curves"], "matched": {}}}),
        ):
            for name, study in scenarios.items():
                for point in study["curves"]:
                    writer.writerow(
                        {
                            "dataset": dataset,
                            "loss": name,
                            "comparison": "hard_cap",
                            "policy": point["policy"],
                            "hard_budget": point["budget"],
                            **{key: point[key] for key in columns},
                        }
                    )
                for label, point in study["matched"].items():
                    if point["status"] == "evaluated":
                        writer.writerow(
                            {
                                "dataset": dataset,
                                "loss": name,
                                "comparison": "matched",
                                "policy": label,
                                "hard_budget": 8,
                                "cost_deviation": point["cost_deviation"],
                                **{key: point[key] for key in columns},
                            }
                        )
    print(f"Saved V2 results and {len(all_rows)} paired case rows.", flush=True)
    return result
