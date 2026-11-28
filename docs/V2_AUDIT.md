# V2 release candidate audit

## Evidence reviewed

| Area | Verification |
| --- | --- |
| V1 preservation | Re-executed pressure-only and legacy adaptive on the original 284 cases. Their accuracy and cost exactly matched the published benchmark. The baseline benchmark and replay retain their published Git blobs. |
| Cost and leakage | Policy selection and probability calibration use separate development blocks. Matching probabilities and case draws are stored independently of test scores. The executor opens one feasible group at a time. Tests raise on hidden reads and verify that changing evaluation labels leaves acquired evidence unchanged. |
| New corpus | Verified the author archive hash, CSV schema, timestamp grids and exact multichannel duplicates. Two complementary folds keep complete recordings isolated. The audit caught label-linked pressure sampling rates and a localized header with a documented unit conflict. |
| Statistical claims | UCI results are retrospective. The budget target and achieved costs are reported separately. The conformal and novelty results state what was held out and where coverage failed. Aviation transfer and adaptation limitations are explicit. |
| Local API | The default binding is loopback. Replay serves bounded, recorded assets and validates origins and requests. Existing V1 API and persistence tests remain in the suite. |
| UI and release | V2 can show both systems, export computed CSV and JSON, and play recorded assets over a local WebSocket or from the static site. Mobile layout and the existing V1 workbench were exercised in Chromium. |

## Tested in the V2 workspace

- The full aviation archive was parsed and all 830 windows were evaluated in their recording folds.
- Executed the V2 study through the offline command. A second run with the same model bundle produced byte-identical results JSON, selection manifest, paired CSV, aggregate CSV and recorded replay catalog. The paired CSV contains 8,520 rows.
- 34 pytest tests, 7 Vitest tests and 5 Playwright tests passed. The browser suite included the local live API, local recorded WebSocket replay, V2 CSV and report export and repository-relative static replay.
- Ruff, scoped mypy, ESLint, TypeScript and both frontend builds passed on Windows. The V1 core coverage gate remains at 97% in this run. The Python and npm audits reported no known dependency vulnerabilities.
- The API uses recorded assets. No hardware connection or industrial safety validation was exercised.

The local audit used Windows. GitHub Actions records the hosted Linux and Windows checks and Pages deployment. [Workflow results](https://github.com/emreedonmez/hydroscope/actions) See the [research report](RESEARCH_REPORT.md) for scientific limits and [operations](OPERATIONS.md) for reproduction.
