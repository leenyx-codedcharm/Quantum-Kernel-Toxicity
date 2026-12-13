"""Learning-curve experiments for hERG-Karim.

The protocol requires learning curves at training-set sizes 256, 512, 1,024,
2,048 and the full training partition, with reproducible nested training
subsets, started on ``scaffold_r0`` and then extended to the shortlisted
models across all five frozen scaffold partitions with multiple independent
seeds.

Two properties of this script matter for the validity of the result:

**Reproducible nested subsets.** The training subsets at increasing sizes are
*nested*: the 256-molecule subset is contained in the 512-molecule subset and
so on. This is achieved by drawing one permutation per seed and taking a
prefix of it at each size. Because the permutation is seeded, the subset at a
given size and seed is identical across every model that is evaluated, so the
comparison between models is paired at every point on the curve.

**No test-set model selection.** The training size is never chosen using a
held-out label. The curves are computed by a scaffold-grouped inner
cross-validation *inside* the frozen training partition, and the frozen
validation and test labels are never read.

The script is resumable: every (split, model, seed, size) point is
checkpointed atomically, so an interrupted run continues from the last
completed point.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from qktox.classical_cv import grouped_folds, scaffold_group_ids

OUT = ROOT / "results" / "publication_benchmark_v1" / "learning_curves"

FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)

SIZES = [256, 512, 1024, 2048, -1]  # -1 means the full training partition


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    """The benchmark metric set, identical to the classical and quantum runs."""
    predicted = (probabilities >= 0.5).astype(np.int8)
    single = len(np.unique(labels)) < 2
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, predicted)) if not single else float("nan")
        ),
        "mcc": float(matthews_corrcoef(labels, predicted)) if not single else float("nan"),
        "auroc": float(roc_auc_score(labels, probabilities)) if not single else float("nan"),
        "auprc": float(average_precision_score(labels, probabilities)) if not single else float("nan"),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(
            log_loss(labels, np.clip(probabilities, 1e-7, 1 - 1e-7), labels=[0, 1])
        ),
    }


def build_models(model_name: str, seed: int):
    """Construct the estimator for one model name."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC

    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=400, n_jobs=6, random_state=seed
        )
    if model_name == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31, n_jobs=6,
            random_state=seed, verbose=-1,
        )
    if model_name == "logistic_regression":
        return LogisticRegression(
            C=1.0, penalty="l2", solver="lbfgs", max_iter=3000, random_state=seed
        )
    if model_name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(256,), alpha=1e-3, max_iter=200,
            random_state=seed, early_stopping=True,
        )
    if model_name == "rbf_svm":
        return SVC(C=1.0, kernel="rbf", cache_size=512, random_state=seed, probability=True)
    if model_name == "tanimoto_svm":
        return SVC(C=1.0, kernel="precomputed", cache_size=512, random_state=seed, probability=True)
    if model_name == "class_prior":
        from sklearn.dummy import DummyClassifier

        return DummyClassifier(strategy="prior")
    raise ValueError(f"Unknown model: {model_name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", action="append", dest="splits")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--seed", action="append", type=int, dest="seeds")
    parser.add_argument("--sizes", action="append", type=int, dest="sizes")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-seconds", type=int)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    selected_splits = args.splits or ["scaffold_r0"]
    selected_models = args.models or ["random_forest", "lightgbm"]
    selected_seeds = args.seeds or [42]
    selected_sizes = args.sizes or SIZES

    metrics_path = OUT / "learning_curve_metrics.csv"
    existing: list[dict] = []
    if metrics_path.exists():
        existing = pd.read_csv(metrics_path).to_dict("records")

    completed = {
        (row["split"], row["model"], int(row["seed"]), int(row["size"]))
        for row in existing
    }

    dataset = pd.read_csv(ROOT / "data" / "processed" / "herg_karim.csv")
    metadata = pd.read_csv(FEATURE_ROOT / "molecule_metadata.csv")
    with np.load(FEATURE_ROOT / "feature_arrays.npz", allow_pickle=False) as archive:
        ecfp4 = np.asarray(archive["ecfp4_2048"])

    splits = json.loads(
        (ROOT / "data" / "splits" / "herg_karim_scaffold.json").read_text(encoding="utf-8-sig")
    )

    rows = list(existing)
    started = time.perf_counter()
    stop_reason = "completed"

    for split_name in selected_splits:
        train_positions = np.asarray(splits[split_name]["train"], dtype=np.int64)
        labels_all = dataset["label"].to_numpy(dtype=np.int8)
        features_all = ecfp4
        groups_all = scaffold_group_ids(
            metadata.iloc[train_positions]["scaffold"].tolist(),
            metadata.iloc[train_positions]["mol_id"].tolist(),
        )

        for seed in selected_seeds:
            # One permutation per (split, seed) gives nested subsets across
            # the sizes, identical for every model.
            rng = np.random.default_rng(seed + int(split_name[-1]))
            permutation = rng.permutation(len(train_positions))

            for size in selected_sizes:
                actual_size = len(train_positions) if size == -1 else size
                if actual_size > len(train_positions):
                    actual_size = len(train_positions)

                for model_name in selected_models:
                    key = (split_name, model_name, seed, actual_size)
                    if key in completed:
                        continue

                    if args.max_seconds and time.perf_counter() - started > args.max_seconds:
                        stop_reason = "max_seconds_reached"
                        break

                    subset = np.sort(permutation[:actual_size])
                    sampled_positions = train_positions[subset]
                    features = features_all[sampled_positions]
                    labels = labels_all[sampled_positions]
                    groups = groups_all[subset]

                    if len(np.unique(groups)) < args.folds:
                        print(
                            f"  skipping {split_name}/{model_name}/seed={seed}/"
                            f"size={actual_size}: too few scaffold groups",
                            flush=True,
                        )
                        completed.add(key)
                        continue

                    folds = grouped_folds(labels, groups, args.folds, seed + actual_size)
                    point_started = time.perf_counter()

                    for fold_number, (train_indices, valid_indices) in enumerate(folds):
                        estimator = build_models(model_name, seed)
                        if model_name == "tanimoto_svm":
                            from qktox.kernels import tanimoto_kernel_matrix

                            train_kernel = tanimoto_kernel_matrix(
                                features[train_indices], features[train_indices]
                            )
                            valid_kernel = tanimoto_kernel_matrix(
                                features[valid_indices], features[train_indices]
                            )
                            estimator.fit(train_kernel, labels[train_indices])
                            probabilities = estimator.predict_proba(valid_kernel)[:, 1]
                        else:
                            estimator.fit(features[train_indices], labels[train_indices])
                            probabilities = estimator.predict_proba(
                                features[valid_indices]
                            )[:, 1]

                        rows.append(
                            {
                                "split": split_name,
                                "model": model_name,
                                "seed": seed,
                                "size": actual_size,
                                "is_full_partition": size == -1,
                                "fold": fold_number,
                                "train_rows": int(len(train_indices)),
                                "validation_rows": int(len(valid_indices)),
                                "scaffold_groups": int(len(np.unique(groups))),
                                "runtime_seconds": time.perf_counter() - point_started,
                                **metrics(labels[valid_indices], probabilities),
                            }
                        )

                    completed.add(key)
                    point_elapsed = time.perf_counter() - point_started
                    point_rows = [r for r in rows if r["model"] == model_name and r["size"] == actual_size and r["seed"] == seed and r["split"] == split_name]
                    print(
                        f"  {split_name} {model_name} seed={seed} size={actual_size}: "
                        f"auroc={np.nanmean([r['auroc'] for r in point_rows]):.4f} "
                        f"f1={np.nanmean([r['f1'] for r in point_rows]):.4f} "
                        f"({point_elapsed:.1f}s)",
                        flush=True,
                    )
                    atomic_csv(metrics_path, pd.DataFrame(rows))

                if stop_reason == "max_seconds_reached":
                    break
            if stop_reason == "max_seconds_reached":
                break
        if stop_reason == "max_seconds_reached":
            break

    frame = pd.DataFrame(rows)
    atomic_csv(metrics_path, frame)

    metric_names = [
        "accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy",
        "mcc", "auroc", "auprc", "brier_score", "log_loss",
    ]
    summary = (
        frame.groupby(["split", "model", "seed", "size"])[metric_names]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]
    atomic_csv(OUT / "learning_curve_summary.csv", summary)

    atomic_json(
        OUT / "learning_curve_manifest.json",
        {
            "status": stop_reason,
            "splits": selected_splits,
            "models": selected_models,
            "seeds": selected_seeds,
            "sizes": selected_sizes,
            "folds": int(args.folds),
            "completed_points": len(completed),
            "protocol": (
                "Scaffold-grouped inner cross-validation inside the frozen "
                "training partition only. Training subsets are nested: one "
                "seeded permutation per (split, seed) supplies a prefix at "
                "each size, so every model is evaluated on exactly the same "
                "molecules at every point on the curve. No validation or test "
                "labels are read and the training size is never selected "
                "using a held-out label."
            ),
            "label_access_policy": (
                "Only row positions belonging to the frozen split train "
                "partition are parsed. Frozen validation/test labels are not "
                "requested."
            ),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(f"\nWrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
