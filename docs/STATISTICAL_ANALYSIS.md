# Statistical methods and uncertainty

## Partitions and dependence

The UCI test rows were previously used in V1, including sensitivity studies. Treat the V2 numbers as retrospective. Within the original policy-development partition, deterministic whole-block assignment yields separate reference/RL-fit, selection and conformal subsets. Probability calibration was already performed on the original dedicated calibration set. The configuration records row-level membership. Selected parameters and mixtures are committed to an artifact before final test scoring.

Reported rates pool components unless the table identifies a single component. Macro F1 averages equally across native labels within each component, then across components. Severe recall counts exact argmax success among the benchmark's worst-grade UCI labels. Severe intervention recall counts high-priority actions on those rows, including abstentions in the denominator. Recorded costs and policy losses are simulation units.

The 95% paired percentile intervals resample the same 13 available 25-cycle proxy blocks for both policies 1,000 times. Each replicate pools all cases within selected blocks. Severe-recall replicates lacking severe cases are omitted and counted separately. These intervals are conditional on the benchmark partition and fitted models. They are descriptive for correlated cycles from one rig, without an adjustment for multiple comparisons.

## Operational loss

The three diagnostically actionable choices are normal, inspect and high-priority inspection. Missed minor and severe fault costs and the cost of underestimating severity are asymmetric. The abstain action has a fixed cost. Expected loss integrates each action over class probabilities. Realized loss uses the selected action and the recorded severity. Total loss adds the acquisition penalty times spent units. Configuration overrides can be supplied through the research command.

Risk-aware acquisition estimates post-acquisition loss from nearby reference cases based only on observed features. It estimates loss reduction per additional cost unit. Policies may stop early and actions may abstain. Fitted Q learns a finite-horizon value function backward over feasible masks using CPU decision-tree regressors and realized outcomes on reference cases. It uses probabilities, entropy and remaining budget at evaluation time. Candidate depth is selected on development rows. [Batch fitted Q](https://www.jmlr.org/papers/v6/ernst05a.html)

## Prediction sets

The score is one minus the probability of the observed class. The cutoff is the finite-sample split-conformal order statistic with rank ceil((n+1)(1-alpha)). Test sets include classes meeting the retained score threshold. The experiment reports empirical coverage, empty sets, mean size and singleton selective risk. With the full sensor mask at nominal 90%, observed coverage was 89.44% for cooler, 71.48% for valve, 67.25% for pump and 38.03% for accumulator. Risk-aware outputs increased accumulator coverage to 68.31% with a mean prediction-set size of 0.84. The observed undercoverage shows the effect of mismatch across cycle blocks. Exchangeability was unverified. [Conformal prediction beyond exchangeability](https://doi.org/10.1214/23-AOS2276)

## Held-combination novelty

An Isolation Forest is trained on known combinations with all groups containing the reserved combination excluded. The calibration threshold is a fixed 95th percentile of known calibration scores. Groups for known testing and unknown testing are also independent of that fit. The holdout is cooler 100, valve 100, pump 0, accumulator 90, a combination previously studied in V1. The experiment includes 353 known and 230 unknown cycles. AUROC is 0.997. At the chosen threshold, 82.17% of the unknown cycles were flagged and the known sample had 0 observed alarms. The known selective error was 7.08%. These rates describe a specific test configuration and do not guarantee a future false-alarm rate or detection of new fault categories. Distribution-shift scores stay separate from component predictions. [Machine-readable results](../benchmarks/v2_results.json)
