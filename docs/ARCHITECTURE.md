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

The data layer validates the archive and reads per-sensor matrices without extracting member paths. Model artifacts and manifests stay on the local machine. The policy consumes a snapshot of observed feature vectors and receives a sensor reader only at the acquisition boundary. SQLite retains completed records. Replay is a static data source generated from the same engine and exposes a bounded catalog of recorded scenarios.
