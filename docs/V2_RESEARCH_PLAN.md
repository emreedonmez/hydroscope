# HydroScope V2 research plan

## Questions

At similar acquisition cost, does adaptive measurement improve fault identification or intervention utility over a pressure-first cascade? How does the method behave on a second instrumented experimental system? Do prediction sets, anomaly detection and offline fitted Q iteration provide measurable benefits?

## Protocol fixed before V2 evaluation

- Preserve the published V1 tag, results and replay. Independently rerun V1 pressure-only and adaptive policies using the original model bundle and 284 test cycles. Accuracy pools the four component argmax decisions. Acquisition cost is the per-cycle sum of all observed group prices, including any initial groups.
- Reuse frozen V1 probabilities for retrospective UCI policy evaluation. V1 already exposed this corpus, including alternative splits. The V2 split within the original policy-development partition allocates whole proxy blocks to policy reference/RL fitting, development selection, and conformal calibration, in deterministic seeded order. The test partition supplies scores and confidence intervals only. The external pump dataset is a separate replication on named operating settings and native labels.
- Run the eight requested policy types and fitted Q iteration on common case IDs over hard budgets 0 through 8 on UCI. Tune only on development outcomes. At cap 8 target a mean of 5.60 by a seeded mixture of the closest bracketing development operating points within each policy family. Include a pressure/full-measurement mixture as a non-adaptive comparator. Report infeasible matches and actual test costs. Mixture membership is independent of signals and labels.
- Report separate full-observation reserve mixtures for the legacy adaptive, risk-aware and fitted Q policies. Development-only feasibility showed some pure families did not reach the average target. Choose each anchor at cap 8 using development total loss and use the fixed all-sensors reference as the other endpoint. These mixtures are separate policies. Report their realized test cost and the probability-weighted test cost and accuracy before Monte Carlo assignment.
- Evaluate primary, severe-sensitive and inspection-sensitive asymmetric losses using fixed penalties. Report expected decision loss and realized action loss, alongside accuracy, macro F1, severe recall, abstention, conditional selective error, acquisition frequencies and cost. Paired percentile intervals resample whole proxy blocks with replacement on common test IDs. Use an explicit severe-label mapping rather than ranking unrelated fault modes.
- Build an independent aviation adapter after verifying the DOI archive, units, sampling metadata and recording/operating-setting structure. Avoid file-window leakage. Where archive rows duplicate within or across files, audit them and keep overlapping evidence out of conflicting partitions. Replicate on native categories. Gate transfer and few-shot experiments on compatible labels and evidence; document the exact reason for any infeasible design.
- Fit split-conformal prediction sets on development blocks dedicated to calibration, separate from the probability calibration used by the base classifier and from policy selection. Measure empirical fixed-evidence coverage and set size. For UCI novelty, fit on documented known rows and reserve an entire condition combination and all affected groups from fit/calibration. Report false alarms, AUROC, average precision and selective behavior; retain the novelty score separately from class predictions.
- Fit CPU-only finite-horizon batch Q regressors on recorded transitions using observed probabilities, uncertainty and budget. Each action is feasible under the hard cap. Fit per-state stop, abstain and acquisition actions backward through sensor masks. Rank hyperparameters only on policy-development data. Keep experimental policies separate from the V1 default.
- Extend the existing app with explicit recorded replay, source selection and scientific results. Use a bounded local WebSocket for streaming and a static export with matching provenance. Bundle summaries plus downloadable CSV/JSON. Preserve accessible UI and V1 API/replay behavior.

## Evidence gates

1. Baseline re-execution matches V1. Data archive and partitions can be verified from hashes and manifests.
2. Fixed policy configurations are recorded before scoring test labels. Runtime choices receive no test labels and can only read acquired groups.
3. Second dataset, conformal, unknown detection and fitted Q experiments report actual evidence and clear limits. Paired comparisons identify where an acquisition changed correctness or added cost.
4. Existing and new tests pass, both builds run, and WebSocket and static replay workflows are exercised. Review the release candidate locally and retain published V1 until V2 publication is authorized.

## Progress and limitations

The baseline was reproduced on 284 cases. Pressure-only accuracy is 0.9084507042 at cost 3.0. V1 adaptive accuracy is 0.9154929577 at cost 5.5985915493. The source is the published `v1.0.0-rc.1` bundle, SHA prefix `8233d614bb64`. Keep `benchmarks/results.json` and `frontend/public/replay.json` unchanged as the baseline. UCI comparisons are retrospective and block intervals summarize variability in the available proxy groups.

References: [UCI rig data](https://doi.org/10.24432/C5CW21), [aviation pump data](https://doi.org/10.17632/xw8gjjk9km.1), [aviation pump data paper](https://doi.org/10.1016/j.dib.2025.112336), [split conformal under nonexchangeability](https://doi.org/10.1214/23-AOS2276), [fitted Q iteration](https://www.jmlr.org/papers/v6/ernst05a.html).
