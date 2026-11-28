# HydroScope

**HydroScope is a CPU-only workstation for hydraulic fault diagnosis, cost-aware sensor acquisition, and reproducible evaluation on recorded industrial time series.**

![Status: verified local release candidate](https://img.shields.io/badge/status-local%20release%20candidate-14766b)
![Software license: MIT](https://img.shields.io/badge/software-MIT-blue)
![Dataset license: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)

![HydroScope system overview displaying results for a real held-out load cycle](docs/images/overview.png)

A hydraulic test rig can show multiple component faults in a single cycle, while some sensor evidence may be unavailable or costly to collect. HydroScope estimates four condition distributions, recommends an inspection action or abstains, and records which evidence changed the diagnosis. It supports exploratory research and education on recorded cycles.

- **Workbench** — Calibrated probabilities for the cooler, valve, pump and accumulator across 15 sensor masks. Each adaptive step shows expected loss reduction, acquisition cost and the stop reason.
- **Sensor Explorer** — Native-rate waveform metadata, zoomable telemetry, per-channel feature summaries and side-by-side channel comparison.
- **Robustness Laboratory** — Controlled noise, bias, drift, clipping, stuck readings, channel loss and group outages with paired diagnostic results.
- **Benchmark Center** — Model and calibration comparisons, mask ablations, confusion matrices, acquisition curves and permutation importance.
- **History and replay** — SQLite for local diagnostic records and JSON export. The static build lets visitors replay five recorded cycles with precomputed results and no server.

## Quick start

Install Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), and Node.js 24. Run these commands from the repository root on Windows PowerShell or Linux.

```sh
uv sync --project backend --locked --python 3.12
uv run --project backend --locked python scripts/download_data.py
uv run --project backend --locked python scripts/prepare_data.py
uv run --project backend --locked python scripts/train.py
npm --prefix frontend ci
```

With restricted PowerShell script execution, use `npm.cmd` in place of `npm`. If the download is unavailable, download the official ZIP from [UCI](https://doi.org/10.24432/C5CW21) and pass `--archive "/path/to/file.zip"` to `scripts/download_data.py`. The ZIP reader checks the pinned checksum, validates all 17 channel dimensions, and writes a local feature and telemetry cache.

Start the API and the frontend in separate terminals.

```sh
uv run --project backend --locked uvicorn hydroscope.api:app --host 127.0.0.1 --port 8765
npm --prefix frontend run dev
```

Open [the local workstation](http://127.0.0.1:5173/) or [the OpenAPI explorer](http://127.0.0.1:8765/docs). Once dependencies and the dataset are cached, the application and experiments can run offline. See [operations](docs/OPERATIONS.md) for an offline production build and the static replay.

## How the diagnosis works

```mermaid
flowchart LR
  A[Recorded sensor signal] --> B[Cycle features]
  B --> C[Calibrated mask models]
  C --> D[Expected-loss actions]
  D --> E{Observe another group?}
  E -- Budget and expected gain allow --> A
  E -- Stop --> F[Decision trace and JSON report]
```

HydroScope computes 209 time- and frequency-domain features from 14 physical channels at 1, 10, and 100 Hz. It uses disjoint training, calibration, policy-development and test partitions made from contiguous-cycle proxy blocks. Five estimator families compete in training-only folds. Held-out temperature scaling is fitted separately for each target and mask. Given the currently observed features, a policy-development neighbor set estimates post-acquisition diagnostic loss for each candidate group. The engine weighs this against relative sensor costs and can abstain when component confidence remains below threshold. See the [experimental protocol](docs/EXPERIMENTAL_PROTOCOL.md) and [model card](docs/MODEL_CARD.md).

## Held-out results

Primary split with 284 test cycles and 25-cycle proxy blocks.

| Component | Selected estimator | Macro F1 | Severe recall | Calibrated log loss |
| --- | --- | ---: | ---: | ---: |
| Cooler | Logistic regression | 0.9862 | 0.9694 | 0.1665 |
| Valve | Histogram gradient boosting | 0.9735 | 1.0000 | 0.1061 |
| Pump | Histogram gradient boosting | 0.9149 | 1.0000 | 0.0913 |
| Accumulator | Random forest | 0.8212 | 0.7600 | 0.4310 |

The adaptive policy averaged **5.60 units at 91.55% accuracy** across component predictions. All-sensor inference reached **93.05% at 8.00 units**. Pressure-only reached 90.85% at 3.00 units. The tested adaptive policy traded accuracy for reduced mean cost against all-sensor, fixed-order, cheapest-first and seeded-random policies. Cooler test log loss increased after calibration. [Benchmark report](docs/BENCHMARKS.md) · [Machine-readable results](benchmarks/results.json)

## Reproduce and test

```sh
uv run --project backend --locked python scripts/benchmark.py
uv run --project backend --locked python scripts/export_demo.py
uv run --project backend --locked pytest backend/tests
npm --prefix frontend test
npm --prefix frontend run build:replay
```

`backend/` contains the data, model, acquisition, evaluation and API services. `frontend/` contains the React workstation and replay data source. `scripts/` contains reproducibility entry points. `benchmarks/` contains executed results and `docs/` contains methods, operational details and limitations.

## Scope and next research

The dataset covers one controlled test rig. Proxy blocks can leave related experimental regimes across partitions. Accumulator performance was especially sensitive to split choice. Sensor prices are simulation units. Further validation would require external rigs, documented experiment groups, and prospectively observed sensor costs. See the [limitations](docs/LIMITATIONS.md) and [contribution guide](CONTRIBUTING.md).

HydroScope is an independent project. Software is [MIT licensed](LICENSE). The UCI dataset by Nikolai Helwig, Eliseo Pignanelli and Andreas Schütze is CC BY 4.0. See the [data card](docs/DATA_CARD.md) and [data attribution](DATA_LICENSE.md).
