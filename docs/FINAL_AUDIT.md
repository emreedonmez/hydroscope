# Release candidate audit

Status is a verified local release candidate. The review covers the implementation, research evidence, browser behavior and publication package. It is an internal review of the candidate.

| Perspective | Review and evidence |
| --- | --- |
| Graduation project | A documented protocol precedes model fitting. The pipeline runs from the official archive through preparation, calibration, recorded-case replay and a reproducible comparison against five model families. |
| Machine learning | Test IDs and proxy block IDs are disjoint from training, calibration and policy development. A sensor-reader test raises on any unrevealed or unavailable group access. The four distributions preserve their documented class order. The benchmark records calibration regressions and split sensitivity. |
| Industrial software | All 15 masks and the prior run. The workbench exposes the acquisition price, stop reason and inspection rule. The API binds to loopback and provides a bounded robustness simulation. Controlled test-rig observations support a research decision interface. |
| Software security | The ZIP is checksum pinned and allowlisted. All sensor names used in file access are internal. The API bounds the body, validates hosts and mutating origins, and checks the local bundle hash and library versions before deserializing. SQLite parameters are bound. Dependency scanners reported no known vulnerabilities in the locked dependencies. |
| Open-source maintenance | Runtime and build dependencies are locked. The Pages build carries its exact third-party notices and CC BY attribution. The repository omits raw datasets, trained weights, local databases and credentials. CI and Pages workflows are ready for a GitHub repository. |
| Technical portfolio | Screenshots were captured from the running workstation and replay. The benchmark comparison and failure cases are public-facing project material. The English README describes the product, setup and research limits. |

## Issues resolved during verification

- Used an outlying signal in the clipping fixture so it tests a value that exceeds the intended clipping bound.
- Made paired group-loss simulation evaluate the recorded baseline with the group available.
- Added origin validation for mutating local API requests and an automated check for an unrelated origin.
- Verified replay against Python traces for all five cases and served production assets under a repository prefix.
- Split the chart dependencies from the initial JavaScript and added keyboard zoom buttons with a browser interaction check.

## Verification and open items

The Windows run used the real 2,205-cycle UCI release and recorded 26 passing Pytest tests. Statement coverage was 98% in diagnosis/acquisition and 94% in robustness, or 97% combined. Ruff, scoped mypy, ESLint, TypeScript and both frontend builds passed. Four Vitest checks cover replay invariants. Three Playwright tests cover repository-relative navigation, mobile width, and a real local diagnosis saved to SQLite and exported as JSON. The single-port build served its JavaScript assets and produced a four-component diagnosis under a three-unit budget with uv in offline mode.

GitHub Actions passed the fixture-based backend suite on Ubuntu and Windows and the frontend suite on Ubuntu. The full UCI benchmark was executed on Windows. The hosted replay passed Chromium checks for sensor acquisition, telemetry, robustness simulation, benchmarks and mobile layout. The test client emits an upstream HTTPX deprecation warning.

Scientific limitations include one rig, proxy grouping, a strong pressure-only baseline, weaker accumulator generalization and calibration sensitivity. A within-training-fold parameter grid is supplemental to the fixed primary release models. See [benchmark evidence](BENCHMARKS.md), [protocol](EXPERIMENTAL_PROTOCOL.md) and [known limitations](LIMITATIONS.md).

The public repository, Pages demo and release candidate are documented in the [publication record](RELEASE.md).
