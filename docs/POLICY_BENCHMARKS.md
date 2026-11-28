# V2 sensor acquisition benchmarks

The UCI experiments reuse the 284 published V1 test cycles and frozen probability models. The original V1 result reproduced at 90.85% accuracy and 3.00 cost units for pressure alone, and 91.55% at 5.60 units for legacy adaptive acquisition. Accuracy pools the four component argmax predictions. Operational coverage counts components assigned an action other than abstain.

## Hard limits and average costs

The hard cap applies separately to every case and includes initial measurements. A population target is the average over cases. For target 5.60, the development rule mixes the closest points bracketing 5.60 within each family. The chosen mixture weight and hyperparameters are saved before reading test outcomes. A fixed case-specific random draw is shared across policies. Test costs can differ from 5.60, even in expectation, when outcomes shift across groups.

Pressure-only and all-sensors are single-cost references. The legacy, risk-aware and fitted-Q families did not bracket 5.60 independently during development. Their separately named full-observation reserve mixtures use the development-selected cap-8 method on one portion of the cases and all sensors on the remainder. These are distinct policies and retain a per-case cap of 8.

### Balanced cost profile and development-matched target

| Policy | Realized mean | Expected test mean | Accuracy | Severe recall | Expected action loss | Realized total loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pressure-first cascade | 5.80 | 5.85 | 92.69% | 90.40% | 0.409 | 0.656 |
| Pressure + full mix | 5.41 | 5.60 | 91.37% | 88.00% | 0.411 | 0.636 |
| V1 adaptive + full mix | 6.60 | 6.62 | 92.43% | 94.00% | 0.385 | 0.656 |
| Risk-aware + full mix | 5.99 | 6.13 | 90.14% | 94.00% | 0.329 | 0.605 |
| Fitted Q + full mix | 5.31 | 5.57 | 88.91% | 91.60% | 0.384 | 0.603 |

Relative to the pressure-first cascade, the risk-aware mixture added 0.19 observed cost units and lost 2.55 percentage points of accuracy, with a paired 95% proxy-block interval of -4.85 to -0.18 points. It improved severe recall by 3.60 points. Realized action loss dropped by 0.060, with a paired interval of -0.113 to -0.014. After including measurement costs, the interval for the total loss difference was -0.116 to 0.005. The study does not establish a total utility advantage.

Against pressure-only, legacy adaptation produced more correct component predictions in 38 cycles and fewer in 30 cycles. It added cost without measured benefit in classification or action loss on 132 cycles. This is a paired retrospective description of the two policies. Changing a measurement is not an intervention on the physical equipment.

At the 8-unit hard limit, the balanced risk-aware policy used 4.69 units and reached 88.91% accuracy. Fitted Q used 2.52 units and reached 85.04%. Its lower total decision loss under the specified costs did not carry over to better classification. The inspection-sensitive fitted-Q setting reached 92.25% at 4.90 units. The studies keep the V1 policy as an operational option.

The downloadable results include all caps, three cost profiles, expected and realized loss, per-component scores, sensor frequencies, selective-risk curves and Pareto frontiers. [Results JSON](../benchmarks/v2_results.json), [aggregate CSV](../benchmarks/v2_metrics.csv), [locked configuration](../benchmarks/v2_selection.json), [paired cases CSV](../benchmarks/v2_paired_cases.csv)
