# Independent aviation pump replication

HydroScope reproduces the diagnostic workflow on recordings from a second experimental system. The source is Jiming Ma's CC BY 4.0 Mendeley dataset. The associated paper is by Tong Wang, Jiming Ma and Yongling Fu. [Dataset v1](https://doi.org/10.17632/xw8gjjk9km.1) and [data paper](https://doi.org/10.1016/j.dib.2025.112336)

## Verified archive

The downloaded ZIP is 196,394,316 bytes and its SHA-256 is `65499ab3d3fb79c012cb3792024105290d6860d773778c9028b02e93c68ab8d9`, matching the Mendeley metadata. It contains 11 CSV recordings and 22 paired time/value columns per file. There are two healthy files and three files each for regulation-valve wear, servo-piston wear and swashplate-bearing-bush wear. The publication describes 22 operating conditions. The CSVs contain recording time but no verified per-window condition identifier. File IDs are the grouping unit.

- Use 2 kHz control-port pressure, 100 Hz drain pressure, 100 Hz flow channels and 1 kHz triaxial vibration. Validate each retained timestamp grid, then extract features within synchronized, nonoverlapping five-second windows.
- Exclude inlet and outlet pressure before modeling. The healthy recordings contained 100 Hz inlet and 3 kHz output pressure, while faulty recordings used 1 kHz for both. This difference could let a classifier infer labels from acquisition configuration.
- Temperature is described in the experimental hardware but absent from the archive. Speed and torque are omitted from the primary input. The localized header in swashplate file 2 is validated by its channel suffixes. That file labels flow in L/h and vibration in m/s², while the paper gives L/min and g. The interface displays recorded units for those modalities. Features stay in the supplied scales without asserting a cross-record unit conversion.
- All 830 complete windows were unique by exact, multichannel waveform hash. Two files reached the spreadsheet row limit. The common duration is capped by the shortest selected channel in each file. Exact duplicate detection does not establish independence of similar windows or physical interventions.

## Experiment A

Two fixed complementary folds hold out entire files, preserve all four native categories and evaluate each file once. Third files alternate by indexed class. The pressure, flow and vibration groups cost 3, 2 and 1 simulation units. Logistic regression uses fixed settings for each mask. Training records supply the acquisition reference. The two healthy files cannot cover disjoint training, calibration, selection and testing for all classes, so probability outputs are uncalibrated and policies are fixed before recording evaluation.

| All-sensor classifier | Window accuracy | Macro F1 |
| --- | ---: | ---: |
| Training prior | 16.27% | 0.105 |
| Logistic regression | 86.87% | 0.898 |
| Random forest | 91.69% | 0.932 |

The logistic pressure-only policy reached 85.90% at cost 3.00. Its legacy acquisition counterpart reached 86.51% at 3.04. For the specified risk-aware costs, all three native wear types trigger the same inspection action. The prior already made that action inexpensive in expectation, so the risk-aware policy acquired no signals. Its subtype accuracy was 16.27%. This result exposes a mismatch between the inspection objective and distinguishing the three wear types. The recording labels provide no severity grades, so severe recall is unavailable.

## Experiments B and C

- **Zero-shot transfer infeasible under the defined task.** UCI measures internal leakage and independently induced valve, cooler and accumulator conditions. Aviation labels are three pump wear modes. The sensor placements and operating regimes differ. Collapsing these labels to a single fault flag would combine different failure mechanisms without establishing a common target.
- **Few-shot adaptation infeasible under the requested split.** Two healthy files cannot supply disjoint target adaptation, calibration and final test with healthy-class coverage. Windowing those files into all three sets would introduce recording leakage.

The experiment measures within-corpus transfer across held recordings from a second rig. It does not identify the contribution of a distinct pump specimen, validate the unit conventions across archives, or establish field performance. [Fold manifests and outputs](../benchmarks/v2_results.json)
