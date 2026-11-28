# Project status

## V2 release candidate

- V1 results reproduced on the 284 original test cycles and retained with the published V1 tag.
- Development-matched cost comparisons and hard-budget sweeps executed for nine policies. Includes three loss profiles, fitted Q, severe recall, paired intervals and loss trade-offs.
- Aviation adapter validated 11 files and replicated the diagnosis workflow on 830 five-second windows across two recording folds. See [dataset constraints and results](CROSS_DATASET_EVALUATION.md).
- Split-conformal coverage and held-combination isolation reviewed. See the [statistical analysis](STATISTICAL_ANALYSIS.md).
- Local WebSocket and browser-only playback share real exported decision states. Results are available as JSON and CSV through the V2 Benchmark Center.
- The candidate is documented in the [research report](RESEARCH_REPORT.md) and [V2 audit](V2_AUDIT.md). [Public replay](https://emreedonmez.github.io/hydroscope/) and [hosted quality checks](https://github.com/emreedonmez/hydroscope/actions) are tracked independently of the local experiment run.

## V1 baseline

- Research and the primary experimental protocol were recorded before training. The scoped Git repository includes the implementation and release-candidate evidence.
- The official UCI archive was validated. The cache contains 209 features per cycle from 14 physical sensors.
- Five estimator families were compared. The selected estimator for each of the four components was fitted across 15 masks, with separate temperature calibration and a training prior.
- The benchmark, proxy-size sensitivity, held-out condition combination, paired corruptions, mask ablations and permutation results are committed. See [benchmarks](BENCHMARKS.md).
- The local API, SQLite export and six workspace views were exercised on Windows. The generated static replay contains five held-out cycles and works beneath a GitHub Pages-style prefix.
- The release candidate has an [audit](FINAL_AUDIT.md) and [publication metadata](RELEASE.md). The public repository and hosted replay are live. GitHub Actions passed on Windows and Ubuntu. The full UCI benchmark was executed on Windows. [Public demo](https://emreedonmez.github.io/hydroscope/)
