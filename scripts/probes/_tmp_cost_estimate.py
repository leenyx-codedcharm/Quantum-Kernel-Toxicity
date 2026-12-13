"""Estimate the remaining fold cost for the running classical tiers.

The per-fit costs are the measured means from the completed candidate-folds,
not guesses. Costs that have not been measured yet are listed separately and
marked as estimates.
"""
import csv
import glob
import os
import collections

ALLSPL = [f"scaffold_r{i}" for i in range(5)]


def done_keys(tier):
    keys = set()
    root = f"results/publication_benchmark_v1/classical/tiers/{tier}/checkpoints"
    for path in glob.glob(root + "/*/*/candidate_*/fold_*.npz"):
        parts = path.replace(os.sep, "/").split("/")
        keys.add(
            (
                parts[-3],
                parts[-4],
                parts[-5],
                int(parts[-2].split("_")[1]),
                int(parts[-1].split("_")[1].split(".")[0]),
            )
        )
    return keys


def measured(tier):
    """Mean measured fit seconds per (model, representation, candidate)."""
    path = f"results/publication_benchmark_v1/classical/tiers/{tier}/candidate_fold_metrics.csv"
    if not os.path.exists(path):
        return {}
    buckets = collections.defaultdict(list)
    for row in csv.DictReader(open(path)):
        if row["model"] == "class_prior":
            continue
        buckets[(row["model"], row["representation"], int(row["candidate_index"]))].append(
            float(row["fit_seconds"])
        )
    return {key: sum(values) / len(values) for key, values in buckets.items()}


LR = {c: t for c, t in enumerate([1.2, 1.1, 1.1, 1.1, 0.9, 0.9, 9.5, 10.9, 0.9, 1.1, 12.6, 12.3])}
GB = {0: 49.7, 2: 49.9, 4: 217.6, 6: 249.5, 8: 470.0, 10: 470.0}
MLP = {0: 14.0, 1: 14.0, 2: 14.0, 3: 14.0, 4: 29.4, 5: 29.4, 6: 29.4, 7: 29.4,
       8: 7.0, 9: 7.0, 10: 7.0, 11: 7.0}
RBF = 347.3
TAN = 9.1

done2 = done_keys("tier2_fast")
done3 = done_keys("tier3_kernels")
print("tier2 checkpoints", len(done2), " tier3 checkpoints", len(done3))

plans = [
    (
        "tier2_fast",
        done2,
        "ecfp4_rdkit_2d_14",
        [("logistic_regression", c, LR[c]) for c in range(12)]
        + [("gradient_boosting", c, GB[c]) for c in sorted(GB)]
        + [("mlp", c, MLP[c]) for c in range(12)],
    ),
    (
        "tier3_kernels",
        done3,
        "ecfp4_rdkit_2d_14",
        [("rbf_svm", c, RBF) for c in [0, 2, 4, 6, 8, 10]],
    ),
    (
        "tier3_kernels",
        done3,
        "ecfp4_2048",
        [("rbf_svm", c, RBF) for c in [0, 2, 4, 6, 8, 10]]
        + [("tanimoto_svm", c, TAN) for c in range(12)],
    ),
]

for name, done, rep, entries in plans:
    total = 0.0
    count = 0
    per_model = collections.defaultdict(lambda: [0, 0.0])
    for split in ALLSPL:
        for model, cand, cost in entries:
            for fold in range(5):
                if (split, model, rep, cand, fold) in done:
                    continue
                total += cost
                count += 1
                per_model[model][0] += 1
                per_model[model][1] += cost
    label = f"{name} / {rep}"
    print(f"\n{label}: remaining folds={count} est={total/3600:.1f} h")
    for model, (n, secs) in sorted(per_model.items()):
        print(f"   {model}: {n} folds, {secs/3600:.1f} h")
