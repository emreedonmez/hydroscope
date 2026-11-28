# Executed benchmarks

The primary run used 1,174 training, 301 calibration, 324 policy-development and 284 final test cycles. It excluded 122 rows touching partition boundaries. All split row IDs, per-class support, confusion matrices, calibration bins, model versions, training times and latency distributions are in [results.json](../benchmarks/results.json).

## Full-sensor models

| Target | Selected | Macro F1 | Block resampling interval | Severe recall | Log loss raw | Log loss calibrated |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cooler | Logistic | 0.9862 | 0.645–1.000 | 0.9694 | 0.0600 | 0.1665 |
| Valve | Histogram boosting | 0.9735 | 0.930–1.000 | 1.0000 | 0.1301 | 0.1061 |
| Pump | Histogram boosting | 0.9149 | 0.736–1.000 | 1.0000 | 0.1117 | 0.0913 |
| Accumulator | Forest | 0.8212 | 0.512–0.933 | 0.7600 | 0.4485 | 0.4310 |

The 95% percentile intervals resample 25-row proxy blocks 300 times, conditional on the fitted models and split. Resamples lacking some classes retain the fixed label set with zero F1 for unsupported classes. These intervals reflect finite support across proxy blocks. Cooler calibration increased test log loss despite optimizing disjoint calibration rows. Four-target accuracy pools component predictions. Coverage is the fraction of components with confidence at least 0.80.

| Policy at budget 8 | Mean cost | Accuracy | Mean target macro F1 | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Adaptive | 5.60 | 91.55% | 0.903 | 82.83% |
| Cheapest first | 6.44 | 92.34% | 0.918 | 84.33% |
| Fixed ordering | 6.17 | 92.69% | 0.923 | 84.60% |
| Seeded random | 6.62 | 92.78% | 0.924 | 84.33% |
| All groups | 8.00 | 93.05% | 0.924 | 82.48% |
| Pressure only | 3.00 | 90.85% | 0.903 | 79.31% |
| Flow and power only | 2.00 | 85.12% | 0.831 | 72.36% |
| Temperature only | 2.00 | 65.32% | 0.610 | 40.32% |
| Vibration only | 1.00 | 57.13% | 0.521 | 33.10% |

Adaptive diagnosis reduced mean spending versus all-sensor and the three tested sequential baselines, with lower accuracy. Pressure alone was a strong baseline. The Benchmark Center plots the sweep across budgets 0 through 8 and selective risk across confidence thresholds. Fixed policies use the same stop confidence and budget but choose from a defined order.

![Measured confusion, calibration, acquisition cost and coverage charts](images/benchmarks.png)

## Sensitivity and paired perturbations

The accumulator macro F1 was 0.855 with 12-row blocks and 0.626 with 50-row blocks. Joint-label random stratification yielded 0.993 for the accumulator. A 230-cycle held-out combination with normal cooler, valve and pump and low accumulator pressure yielded 91.74% accumulator accuracy. All blocks containing this combination were removed from its development partitions. These are separate reruns using the selected primary estimator families.

At intensity 1, adaptive mean target macro F1 was 0.903 on recorded cases, 0.900 after PS1 loss, 0.760 with PS1 Gaussian noise, and 0.861 with pressure group loss. Bias, drift, stuck and clipping cases are also included. Noise is scaled to the clean cycle's measured dispersion. Policy and model latency are measured sample-by-sample for the first 40 held-out rows of the relevant run. Reported latency excludes raw-file preparation and rendering. The results also include separate full-sensor metrics for stable and transition cycles with explicit class support.

The interactive charts use the committed results. Permutation importance measures fixed-model macro F1 changes after shuffling a feature or group once. Mask ablation uses separately fitted estimators and compares available evidence. Neither analysis identifies a causal mechanism.

The supplemental parameter grid uses training folds only. A minimum leaf size of 4 achieved the highest inner-fold accumulator macro F1 among the tried settings (0.812). The primary benchmark and replay use the original frozen selection. [Supplemental training scores](../benchmarks/training_search.json)
