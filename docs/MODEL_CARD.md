# Model card

HydroScope estimates four multiclass distributions for 60-second cycles from the UCI hydraulic test rig. The selected full-sensor and per-mask families are logistic regression for cooler, histogram gradient boosting for valve and pump, and random forest for accumulator. Candidate comparisons also include a dummy prior and MLP. The model version is the SHA-256 of the trusted local bundle.

Each nonempty mask gets four estimators. Each pipeline fits imputation, constant-feature removal and scaling on training rows. Calibration uses disjoint rows to fit one bounded log-temperature parameter minimizing log loss. The zero mask returns Laplace-smoothed training priors. The selected family per target is shared across masks, so the acquisition study does not tune each mask individually.

For target probabilities `p`, the action layer uses the expected row losses `L × p` after mapping labels to normal, degraded or severe. Default action rows for normal, inspect and high-priority inspect are `[0, 4, 12]`, `[1, 0, 5]` and `[3, 2, 0]`. Any component with top probability below 0.80 abstains. The software reports calibrated confidence and class-normalized Shannon entropy. These describe the fitted classifier, including its limitations under shift.

Acquisition uses the mean minimum action loss across four targets. The default policy matches up to 32 policy rows in observed coordinates scaled on training data. At the empty mask it uses the entire policy partition. For candidate group g, it subtracts mean post-acquisition risk from current risk, then subtracts 0.025 × group cost. It acquires only if affordable, utility is positive and raw estimated gain is at least 0.02. The local API supports configurable confidence, gain, action penalties and group prices. All lookups for the current case are on acquired groups.

Use the output to compare research methods and explore recorded signals. See measured performance in [benchmarks](BENCHMARKS.md), limitations in [limitations](LIMITATIONS.md), and dataset attribution in [DATA_LICENSE.md](../DATA_LICENSE.md).
