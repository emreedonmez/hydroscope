# HydroScope

HydroScope is a CPU-only diagnostic workstation for hydraulic test rigs. It estimates the condition of four components from multivariate time series and uses expected diagnostic loss to decide which sensor group to inspect next.

[![Release candidate](https://img.shields.io/badge/status-V2%20release%20candidate-14766b)](CHANGELOG.md)
[![Software license: MIT](https://img.shields.io/badge/software-MIT-blue)](LICENSE)
[![Dataset license: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)

**[Explore the recorded-case demo](https://emreedonmez.github.io/hydroscope/)**

![HydroScope overview with four component diagnoses and the hydraulic circuit schematic](docs/images/overview.png)

## Equal-budget replay

[Compare the five budgets](https://emreedonmez.github.io/hydroscope/?study=budget#benchmarks) · [Evaluation protocol](docs/BUDGET_PROTOCOL.md) · [Metrics](benchmarks/equal_budget.json) · [Paired cycles](benchmarks/equal_budget.csv)

**Check the published numbers in one command.** From a checkout, run `python scripts/check_replay.py` with Python 3.10 or newer. It uses only the standard library. Compare the 50% row with the [interactive replay](https://emreedonmez.github.io/hydroscope/?study=budget#benchmarks). The script cross-checks the CSV against the JSON across five budgets. It cannot establish whether the underlying predictions are correct. [Reproduce the model run](docs/BUDGET_PROTOCOL.md)

How should a batch of 284 cycles share 142 additional readings? Using the same simulated cost of 1,136 units, regular intervals produced 1,032 correct component predictions and uncertainty ranking produced 1,045 out of 1,136. The latter improved 16 cycles and worsened six. Pump and accumulator gained 10 and seven correct predictions respectively. Valve lost four. The two policies coincide when the quota is zero or full.

This exploratory replay uses newly fitted forests and the previously studied UCI split. It schedules measurements across a batch. It does not establish performance on future equipment. [Data attribution](DATA_LICENSE.md)

## V2 research results

V2 adds development-matched cost comparisons, asymmetric action losses, split-conformal coverage measurements, held-combination novelty detection and a fitted-Q benchmark. The V2 workstation includes both recorded systems and downloadable experimental evidence.

| Study | Measured outcome |
| --- | --- |
| UCI pressure-first cascade | 92.69% accuracy at 5.80 mean cost units |
| UCI risk-aware reserve mixture | 90.14% accuracy, 94.00% severe recall at 5.99 units |
| Aviation recording holdout | 91.69% window accuracy across 11 held-out recording files using random forest |
| UCI full-mask prediction sets | Observed coverage ranged from 38.03% to 89.44% at nominal 90% |

The UCI comparisons are retrospective. Average costs were targeted on development data and differed on test rows. Aviation uses native wear labels and recording-level folds. The two corpora support separate method evaluation. [Research report](docs/RESEARCH_REPORT.md), [policy benchmarks](docs/POLICY_BENCHMARKS.md) and [aviation evaluation](docs/CROSS_DATASET_EVALUATION.md)

![V2 Benchmark Center showing UCI cost and performance curves](docs/images/v2-benchmarks.png)

## What HydroScope does

- **Diagnostic Workbench** shows calibrated probabilities for the cooler, valve, pump and accumulator across 15 sensor masks. Each acquisition step records the estimated reduction in loss, its cost and the reason for stopping.
- **Sensor Explorer** plots recorded signals with sampling-rate metadata, zoom, channel comparisons and per-cycle feature summaries.
- **Robustness Laboratory** compares diagnoses before and after controlled noise, bias, drift, clipping, stuck readings, channel loss or group outages.
- **Benchmark Center** compares model families, calibration, sensor ablations, permutation importance and acquisition policies.
- **History and reports** saves local diagnostic sessions in SQLite and exports the evidence and decision trace as JSON.

The local V1 workbench computes predictions from the model bundle. The V2 replay streams selected UCI and aviation recordings over a local WebSocket. Its static build plays the same exported cases and decision states in the browser.

## V1 held-out results

The primary benchmark uses 284 held-out cycles assigned in 25-cycle proxy blocks. Accuracy pools predictions across the four components. Costs are relative simulation units.

| Policy | Mean sensor cost | Accuracy |
| --- | ---: | ---: |
| Adaptive acquisition | 5.60 | 91.55% |
| All sensor groups | 8.00 | 93.05% |
| Pressure only | 3.00 | 90.85% |

| Component | Selected model | Macro F1 | Severe recall | Calibrated log loss |
| --- | --- | ---: | ---: | ---: |
| Cooler | Logistic regression | 0.9862 | 0.9694 | 0.1665 |
| Valve | Histogram gradient boosting | 0.9735 | 1.0000 | 0.1061 |
| Pump | Histogram gradient boosting | 0.9149 | 1.0000 | 0.0913 |
| Accumulator | Random forest | 0.8212 | 0.7600 | 0.4310 |

Adaptive acquisition reduced mean cost by 2.40 units relative to all-sensor inference, with a 1.50 percentage-point drop in accuracy. Fixed-order and seeded-random policies achieved higher accuracy at higher mean cost. Cooler test log loss increased after calibration. [Benchmark report](docs/BENCHMARKS.md) and [machine-readable results](benchmarks/results.json)

## Quick start

Install Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/) and Node.js 24. From the repository root, prepare the data and train the local model bundle.

```sh
uv sync --project backend --locked --python 3.12
uv run --project backend --locked python scripts/download_data.py
uv run --project backend --locked python scripts/prepare_data.py
uv run --project backend --locked python scripts/train.py
npm --prefix frontend ci
```

Start these commands in separate terminals.

```sh
uv run --project backend --locked uvicorn hydroscope.api:app --host 127.0.0.1 --port 8765
npm --prefix frontend run dev
```

Open the [local workstation](http://127.0.0.1:5173/) or the [OpenAPI explorer](http://127.0.0.1:8765/docs). On Windows PowerShell, use `npm.cmd` if script execution is restricted. After setup, the app runs offline. Committed V2 exports are ready for the Benchmark Center and Recorded Replay. Manual data placement and single-port serving are covered in the [operations guide](docs/OPERATIONS.md).

## Dataset and method

The UCI hydraulic condition-monitoring dataset contains 2,205 load cycles from one controlled rig. HydroScope validates all 17 channels and builds 209 time- and frequency-domain features from the 14 physical channels sampled at 1, 10 and 100 Hz. [Data card](docs/DATA_CARD.md) and [UCI dataset](https://doi.org/10.24432/C5CW21)

```mermaid
flowchart LR
    A[Cycle signal] --> B[Channel features]
    B --> C[Calibrated model for available sensors]
    C --> D[Estimate action loss]
    D --> E{Acquire another group?}
    E -- Yes --> A
    E -- Stop --> F[Decision trace and report]
```

Training, calibration, policy development and testing use disjoint proxy blocks. Five estimator families compete within training folds. Each component and sensor mask has its own temperature calibration. The acquisition policy uses similar cases from the policy-development partition to estimate risk reduction before it requests more evidence. It can defer a recommendation when confidence remains below threshold. [Experimental protocol](docs/EXPERIMENTAL_PROTOCOL.md) and [model card](docs/MODEL_CARD.md)

## Reproduce and test

```sh
uv run --project backend --locked python scripts/benchmark.py
uv run --project backend --locked python scripts/export_demo.py
uv run --project backend --locked python scripts/prepare_aviation.py
uv run --project backend --locked --offline python scripts/research_v2.py
uv run --project backend --locked pytest backend/tests
npm --prefix frontend test
npm --prefix frontend run build:replay
```

| Directory | Contents |
| --- | --- |
| `backend/` | Data preparation, modeling, acquisition, evaluation and API services |
| `frontend/` | React workstation and recorded-case replay |
| `scripts/` | Training, benchmark and export entry points |
| `benchmarks/` | Recorded evaluation outputs and split manifests |
| `docs/` | Protocol, model card, limitations and operations |

## Scope and contribution

The proxy blocks can share experimental regimes, and accumulator performance was sensitive to split choice. External validation would require independent rigs, documented experiment groups and measured sensor costs. [Limitations](docs/LIMITATIONS.md) and [contribution guide](CONTRIBUTING.md)

HydroScope is an independent project released under the [MIT license](LICENSE). The UCI dataset by Nikolai Helwig, Eliseo Pignanelli and Andreas Schütze and the aviation pump dataset by Jiming Ma are distributed under CC BY 4.0. [Data attribution](DATA_LICENSE.md)
