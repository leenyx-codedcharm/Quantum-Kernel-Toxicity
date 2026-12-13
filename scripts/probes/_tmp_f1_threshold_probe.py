"""Compare the fixed 0.50 threshold with an F1-optimal OOF threshold."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

d = pd.read_csv(
    "results/publication_benchmark_v1/classical/tiers/tier1_trees/selected_oof_predictions.csv"
)
d = d[d["model"] != "class_prior"]


def best_f1_threshold(y, p):
    order = np.argsort(-p)
    ys = y[order]
    ps = p[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    npos = ys.sum()
    fn = npos - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    i = int(np.argmax(f1))
    return float(ps[i]), float(f1[i])


rows = []
for (sp, m, r, c), g in d.groupby(["split", "model", "representation", "candidate_index"]):
    y = g["y_true"].to_numpy()
    p = g["p_pred"].to_numpy()
    f1_50 = f1_score(y, (p >= 0.5).astype(int))
    thr, f1_opt = best_f1_threshold(y, p)
    rows.append(
        dict(
            split=sp,
            model=m,
            cand=c,
            auroc=roc_auc_score(y, p),
            f1_at_0_50=f1_50,
            f1_oof_tuned=f1_opt,
            thr=thr,
            n=len(y),
        )
    )

R = pd.DataFrame(rows)
print(R.groupby("model")[["f1_at_0_50", "f1_oof_tuned", "auroc"]].mean().round(4).to_string())
print()
print(R.sort_values("f1_oof_tuned", ascending=False).head(12).round(4).to_string())
print()
per_split = R.groupby(["split", "model"])["f1_oof_tuned"].mean().unstack()
print(per_split.round(4).to_string())
