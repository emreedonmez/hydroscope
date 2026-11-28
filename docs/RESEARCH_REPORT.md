# HydroScope V2 research report

## Abstract

We evaluated sensor acquisition under hard per-cycle caps and a development-matched mean of 5.60 on a hydraulic rig, then repeated the trajectory classification and acquisition workflow on a second recorded rig. A pressure-first cascade reached 92.69% accuracy at 5.80 test units. A risk-aware reserve mixture raised severe-grade recall to 94.00% at 5.99 units, with 90.14% accuracy. Some policies could not meet the development target without a full-observation reserve. The independent aviation study used 11 held-out recordings in complementary folds and reached 91.69% with an all-sensor random forest. Empirical conformal coverage was below target for several UCI components.

## Research questions

1. Does adaptive measurement improve component or operational outcomes near the same acquisition cost?
2. Can the method be independently replicated using recordings and labels from a different system?
3. What are the limits of prediction sets, novelty detection and CPU-only sequential policy learning?

## Related work and methods

The published UCI test-rig work provides the four-component diagnosis task. The aviation pump paper describes artificially introduced wear modes and an asynchronous acquisition setup. HydroScope uses physical sensor groups as actions, asymmetric severity-sensitive penalties as decision utility, and case-conditioned reference estimates for the value of new measurements. A fitted Q baseline estimates discounted-free finite-horizon costs on recorded state transitions. Split-conformal prediction sets and Isolation Forest scores are evaluated separately from action decisions. [UCI paper](https://doi.org/10.1109/I2MTC.2015.7151267), [aviation paper](https://doi.org/10.1016/j.dib.2025.112336), [batch fitted Q](https://www.jmlr.org/papers/v6/ernst05a.html), [conformal limitations](https://doi.org/10.1214/23-AOS2276)

The [research plan](V2_RESEARCH_PLAN.md) defines the locked comparisons. UCI development, policy selection and prediction-set calibration use distinct proxy blocks. Aviation uses full recording holdouts with fixed configuration because the source contains only two healthy files. Both experiments price acquisitions in abstract units and preserve source-specific labels.

## Experiments and results

- **UCI policy study.** The pressure-first comparator was stronger than the risk-aware reserve mixture on accuracy. The risk-aware mixture produced more appropriate severe interventions under the experimental losses. The total loss interval still included zero after measurement cost. Fitted Q reduced mean cost and sometimes total loss, with lower classification accuracy under the balanced profile. [Policy benchmarks](POLICY_BENCHMARKS.md)
- **Aviation replication.** The random forest reached 91.69% all-sensor accuracy, compared with 86.87% for logistic regression. Pressure alone reached 85.90% with logistic regression. Risk-aware optimization chose the same economical inspection action across wear modes and failed to differentiate them from prior information. [Cross-dataset evaluation](CROSS_DATASET_EVALUATION.md)
- **Uncertainty and novelty.** Full-mask empirical coverage at nominal 90% ranged from 38.03% to 89.44% across the four components. The held-combination detector achieved high ranking discrimination in this selected scenario with 82.17% recall at the fixed threshold. [Statistical analysis](STATISTICAL_ANALYSIS.md)

## Discussion and limitations

Pressure signals alone were a strong baseline. The choice of policy depends on whether the application optimizes exact classification, catching severe faults, abstention or a weighted operational penalty. The reported penalties do not estimate money or operational safety. UCI rows and their derivative splits have prior exposure. The aviation study adds a second system with limited group counts and documented instrumentation differences, which constrain what can be tested. Zero-shot and few-shot comparisons are not supported here. The novelty and conformal results require further checks on additional independent rigs.

Reproduce the evidence using the commands in [operations](OPERATIONS.md). Recorded outputs include the [result tables and curves](../benchmarks/v2_results.json), [split and configuration manifest](../benchmarks/v2_selection.json) and [case-level comparisons](../benchmarks/v2_paired_cases.csv).
