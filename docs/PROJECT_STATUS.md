# Project status

- Research and the primary experimental protocol were recorded before training. The scoped Git repository includes the implementation and release-candidate evidence.
- The official UCI archive was validated. The cache contains 209 features per cycle from 14 physical sensors.
- Five estimator families were compared. The selected estimator for each of the four components was fitted across 15 masks, with separate temperature calibration and a training prior.
- The benchmark, proxy-size sensitivity, held-out condition combination, paired corruptions, mask ablations and permutation results are committed. See [benchmarks](BENCHMARKS.md).
- The local API, SQLite export and six workspace views were exercised on Windows. The generated static replay contains five held-out cycles and works beneath a GitHub Pages-style prefix.
- The release candidate has an [audit](FINAL_AUDIT.md) and [publication metadata](RELEASE.md). The public repository and hosted replay are live. GitHub Actions passed on Windows and Ubuntu. The full UCI benchmark was executed on Windows. [Public demo](https://emreedonmez.github.io/hydroscope/)
