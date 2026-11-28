"""Compare a small CPU grid on primary training folds without accessing final test scores."""

import numpy as np
from hydroscope.data import Dataset, write_json
from hydroscope.models import Preprocessing, selection_scores
from hydroscope.schema import BENCHMARKS, SEED, TARGETS
from hydroscope.splits import make_split, selection_folds
from threadpoolctl import threadpool_limits

GRID = {
    "dummy": ({},),
    "logistic": ({}, {"C": 0.2}, {"C": 3.2}),
    "forest": ({}, {"min_samples_leaf": 4}),
    "histogram": ({}, {"max_leaf_nodes": 7}),
    "mlp": ({}, {"alpha": 0.08}),
}

data = Dataset()
split = make_split(data.profile)
folds = selection_folds(split, data.profile)
results = {}
with threadpool_limits(limits=1):
    for index, (target, labels) in enumerate(TARGETS.items()):
        candidates = []
        for family, variants in GRID.items():
            for parameters in variants:
                scores = selection_scores(
                    family,
                    data.features,
                    data.profile[:, index],
                    labels,
                    folds,
                    Preprocessing(),
                    parameters,
                )
                candidates.append(
                    {
                        "family": family,
                        "overrides": parameters,
                        "fold_macro_f1": scores,
                        "mean_macro_f1": float(np.mean(scores)),
                    }
                )
        results[target] = sorted(candidates, key=lambda item: -item["mean_macro_f1"])
        winner = results[target][0]
        print(
            f"{target}: {winner['family']} {winner['overrides']} {winner['mean_macro_f1']:.4f}",
            flush=True,
        )
write_json(
    BENCHMARKS / "training_search.json",
    {
        "dataset": data.manifest["sha256"],
        "seed": SEED,
        "scope": "Primary training folds only. Exported release models are unchanged.",
        "folds": [
            {"fit": fit.tolist(), "validation": validation.tolist()}
            for fit, validation in folds
        ],
        "targets": results,
    },
)
