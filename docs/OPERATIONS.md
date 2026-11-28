# Running and reproducing HydroScope

Use Python 3.12, uv and Node.js 24 on Windows or Linux. The verified Windows configuration has 16 GB RAM and uses the CPU. Allow roughly 1 GB for the ZIP, raw channel caches, models, runtime dependencies and frontend packages. The primary workflow is documented in the [README](../README.md).

## Offline and production

After the initial dependency install use `uv run --project backend --locked --offline ...` for subsequent Python commands. The processed dataset and model bundles are local. To build and serve the local application from one port, run `npm --prefix frontend run build` and start FastAPI with the local frontend flag.

PowerShell:

```powershell
$env:HYDROSCOPE_SERVE_FRONTEND = '1'
uv run --project backend --locked --offline uvicorn hydroscope.api:app --host 127.0.0.1 --port 8765
```

Bash:

```bash
HYDROSCOPE_SERVE_FRONTEND=1 uv run --project backend --locked --offline uvicorn hydroscope.api:app --host 127.0.0.1 --port 8765
```

FastAPI then serves the local workstation and OpenAPI on port 8765. Build replay only when targeting static hosting. In development Vite proxies `/api` to port 8765. `HYDROSCOPE_CORS` accepts a comma-separated list of development origins. Bind the API to loopback.

## Replay

Run `scripts/benchmark.py` and `scripts/export_demo.py` from the root through uv after training to refresh benchmark and replay outputs. The committed exports allow building the static demo without Python or a dataset download.

The default training command uses median imputation, standardization and a minimum feature variance of 1e-12. See `scripts/train.py --help` for the supported preprocessing combinations. Training records the applied choices in the model manifest. `scripts/search_models.py` reproduces the supplemental parameter comparison within the training folds.

```sh
npm --prefix frontend ci
npm --prefix frontend run build:replay
npm --prefix frontend run preview
```

GitHub Pages serves the same static assets. All asset paths are relative. Node and the API are unnecessary for viewing the hosted build. The replay controls adjust acquisition budget, observed groups and unavailable groups within exported state transitions. Simulations use six precomputed PS1 corruptions at fixed intensity and seed. Local history persists in `artifacts/history.sqlite3`.

## Reproduce the V2 studies

Use the V1 dataset preparation and model training commands in the [README](../README.md). V2 reuses the resulting model bundle and leaves the V1 benchmark and replay untouched. A retrained bundle can have a different hash because training telemetry is serialized with the estimators. Executed V2 exports record the hash used for that run.

```sh
uv run --project backend --locked python scripts/prepare_aviation.py
uv run --project backend --locked --offline python scripts/research_v2.py
```

The aviation command verifies the 196 MB official ZIP and builds a local feature and waveform-preview cache. Pass `--archive "/path/to/aviation.zip"` to use a verified manual download. The research command saves its development selection before scoring UCI test outcomes and then builds results JSON, aggregate and paired CSVs, and the recorded-case catalog. A clean checkout can view the committed outputs without downloading the second archive.

The default three loss profiles can be overridden in a separate experiment. For example, save `{"balanced":{"missed_severe":20,"abstention":2}}` as a JSON file and run:

```sh
uv run --project backend --locked --offline python scripts/research_v2.py --loss-config penalties.json --output-dir artifacts/v2-custom
```

The UI shows the published presets. The local replay uses `/api/v2/replay/stream` through the same localhost origin or the Vite development proxy. The static build uses the exported waveform chunks. Both show decision evidence derived from completed recorded windows.

## Quality checks

```sh
uv run --project backend --locked ruff check backend/src backend/tests scripts
uv run --project backend --locked ruff format --check backend/src backend/tests scripts
uv run --project backend --locked mypy backend/src/hydroscope/diagnostics.py backend/src/hydroscope/robustness.py backend/src/hydroscope/features.py --follow-imports=silent
uv run --project backend --locked coverage run --source hydroscope.diagnostics,hydroscope.robustness -m pytest backend/tests
uv run --project backend --locked coverage report
npm --prefix frontend run lint
npm --prefix frontend test
cd frontend
npx playwright install chromium
npm run test:e2e
```

The default test run exercises repository-relative replay and mobile layout. Set `HYDROSCOPE_TEST_LOCAL=1` with the API and Vite development servers running to include the real local inference, save and export test. Set `HYDROSCOPE_CHROME` to use an installed Chrome executable.
