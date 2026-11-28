# Architecture

```mermaid
flowchart LR
    A[Checksum-pinned UCI ZIP] --> B[Channel validation and features]
    B --> C[Fixed partitions and model fitting]
    C --> D[Calibrated mask models and policy reference]
    D --> E[Diagnosis and experiment runner]
    E --> F[Local FastAPI]
    F --> G[SQLite history]
    F --> H[React workstation]
    E --> I[Versioned recorded-case export]
    I --> H
```

## V1 data and API

The data layer validates the archive and reads per-sensor matrices without extracting member paths. Model artifacts and manifests stay on the local machine. The policy consumes a snapshot of observed feature vectors and receives a sensor reader only at the acquisition boundary. SQLite retains completed records. Replay is a static data source generated from the same engine and exposes a bounded catalog of recorded scenarios.

## V2 research and replay

```mermaid
flowchart LR
    U[UCI adapter and frozen model] --> P[Observed-mask evidence]
    A[Aviation adapter and recording-fold models] --> P
    P --> R[Risk-aware acquisition and fitted Q studies]
    P --> Q[Prediction sets and novelty evaluation]
    R --> E[Results and replay exports]
    Q --> E
    E --> L[Local API and WebSocket player]
    E --> S[Static browser player]
```

Dataset adapters define native targets, sensor masks, prices and case grouping. The policy executor alone opens a selected mask. Fit and evaluation labels enter separate routines. V2 stores predictions and gain estimates as observed-mask snapshots, so the browser can replay a constrained decision without raw files or model weights. Test-derived summaries and per-case data carry their configuration and source fingerprints.
