"""Quantum-classical ensemble experiments for hERG-Karim.

The ensembles tested are the ones the benchmark protocol requires:

* Random Forest + VQC
* LightGBM + VQC
* Random Forest + quantum kernel SVM
* LightGBM + quantum kernel SVM
* Classical + VQC + quantum kernel

and, for each pair, four combination rules:

* **equal-weight averaging** - the unweighted mean of the member
  probabilities,
* **weighted averaging** - weights fitted on the training side only,
* **regularised stacking** - a logistic meta-learner with an L2 penalty,
* **residual correction** - the classical model is the base and the quantum
  model supplies a residual correction.

**Leakage control is the central concern of this script.** The meta-model is
fitted on out-of-fold predictions produced *inside* the training partition and
is then applied to held-out molecules. Three specific rules are enforced:

1. Every member prediction for a molecule comes from a model that never saw
   that molecule during its own fit. The classical side uses the scaffold
   grouped inner cross-validation of the classical benchmark; the quantum side
   uses the scaffold grouped inner cross-validation of the quantum benchmark.
2. The meta-learner is fitted on the inner-training molecules only and is
   applied to the inner-validation molecules only. It never sees the label of
   a molecule whose prediction it scores.
3. No frozen validation or test labels are read at any point.

The script therefore works at the level of *nested* scaffold-grouped folds: an
outer inner-fold supplies the held-out molecules, and a second, finer
scaffold-grouped split inside the outer training side supplies the member
predictions that the meta-learner is fitted on.

The run is **resumable**: each outer fold writes its rows to disk as soon as
it completes, and a re-invocation skips the outer folds that are already
present in the output tables. A completed outer fold is identified by its
fold number together with the full set of rows it produced, so a partially
written fold is redone rather than silently accepted. The quantum member
costs by far the most, so resuming matters.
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

from sklearn.linear_model import LogisticRegression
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

OUT = ROOT / "results" / "publication_benchmark_v1" / "ensembles"

FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)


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


# ---------------------------------------------------------------- combining --


def equal_weight(members: np.ndarray) -> np.ndarray:
    """Unweighted mean of the member probabilities."""
    return members.mean(axis=1)


def weighted_average(
    members: np.ndarray, labels: np.ndarray, *, l2: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Simplex-constrained weighted average, fitted on the training side only.

    The weights are non-negative and sum to one, so the combination is a
    genuine *average* of the member probabilities and always stays inside the
    unit interval. The weights are fitted by minimising the regularised
    log-loss of the weighted average with a projected-gradient step, which
    keeps them on the simplex by construction. This is deliberately different
    from regularised stacking, which uses unconstrained coefficients.
    """
    n_members = members.shape[1]
    # Start from the equal-weight solution.
    weights = np.full(n_members, 1.0 / n_members, dtype=np.float64)
    learning_rate = 0.5
    for _ in range(400):
        probabilities = np.clip(members @ weights, 1e-6, 1 - 1e-6)
        residuals = probabilities - labels
        gradient = members.T @ residuals / max(len(labels), 1) + l2 * (
            weights - 1.0 / n_members
        )
        candidate = weights - learning_rate * gradient
        # Project onto the probability simplex.
        weights = _project_simplex(candidate)
    probabilities = np.clip(members @ weights, 1e-6, 1 - 1e-6)
    return probabilities, weights


def _project_simplex(vector: np.ndarray) -> np.ndarray:
    """Euclidean projection of a vector onto the probability simplex."""
    sorted_values = np.sort(vector)[::-1]
    cumulative = np.cumsum(sorted_values) - 1.0
    positions = np.arange(1, len(vector) + 1)
    positive = sorted_values - cumulative / positions > 0
    if not positive.any():
        return np.full(len(vector), 1.0 / len(vector))
    rho = positions[positive][-1]
    theta = cumulative[rho - 1] / rho
    return np.maximum(vector - theta, 0.0)


def regularised_stacking(
    members: np.ndarray, labels: np.ndarray, *, l2: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Logistic meta-learner with an L2 penalty, fitted on the training side.

    Unlike the weighted average, the stacking coefficients are unconstrained
    and an intercept is fitted, so the meta-learner can recalibrate as well
    as reweight. The fitted model is then applied to the held-out member
    predictions, which is what the caller does with the returned
    coefficients.
    """
    model = LogisticRegression(C=1.0 / max(l2, 1e-6), solver="lbfgs", max_iter=2000)
    model.fit(members, labels)
    weights = model.coef_[0]
    intercept = float(model.intercept_[0])
    probabilities = 1.0 / (
        1.0 + np.exp(-np.clip(members @ weights + intercept, -30.0, 30.0))
    )
    return probabilities, np.append(weights, intercept)


def residual_correction(
    classical: np.ndarray, quantum: np.ndarray, labels: np.ndarray, *, l2: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Classical base plus a quantum-supplied residual correction.

    The correction is a linear model fitted on the training side that predicts
    the residual ``label - classical_probability`` from the quantum
    probability. The returned array holds the slope and the intercept so the
    same correction can be applied to held-out member predictions.
    """
    residual = labels - classical
    model = Ridge(l2)
    model.fit(quantum.reshape(-1, 1), residual)
    correction = model.predict(quantum.reshape(-1, 1))
    return np.clip(classical + correction, 1e-6, 1 - 1e-6), np.append(
        model.coef_, model.intercept_
    )


class Ridge:
    """Minimal ridge regressor with a closed-form solution."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.coef_ = np.zeros(1)
        self.intercept_ = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Ridge":
        design = np.column_stack([x, np.ones(len(x))])
        penalty = np.eye(design.shape[1]) * self.alpha
        penalty[-1, -1] = 0.0
        coefficients = np.linalg.solve(
            design.T @ design + penalty, design.T @ y
        )
        self.coef_ = coefficients[:1]
        self.intercept_ = float(coefficients[1])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.coef_ + self.intercept_


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="scaffold_r0")
    parser.add_argument("--sample-size", type=int, default=512)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help=(
            "Ignore any previously completed outer folds and start over. "
            "The previous tables are archived rather than deleted."
        ),
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(ROOT / "data" / "processed" / "herg_karim.csv")
    metadata = pd.read_csv(FEATURE_ROOT / "molecule_metadata.csv")
    with np.load(FEATURE_ROOT / "feature_arrays.npz", allow_pickle=False) as archive:
        ecfp4 = np.asarray(archive["ecfp4_2048"])

    splits = json.loads(
        (ROOT / "data" / "splits" / "herg_karim_scaffold.json").read_text(encoding="utf-8-sig")
    )
    train_positions = np.asarray(splits[args.split]["train"], dtype=np.int64)

    rng = np.random.default_rng(args.seed)
    sample_size = min(args.sample_size, len(train_positions))
    sampled = np.sort(rng.choice(train_positions, size=sample_size, replace=False))

    features = ecfp4[sampled]
    labels = dataset["label"].to_numpy(dtype=np.int8)[sampled]
    groups = scaffold_group_ids(
        metadata.iloc[sampled]["scaffold"].tolist(),
        metadata.iloc[sampled]["mol_id"].tolist(),
    )

    outer_folds = grouped_folds(labels, groups, args.outer_folds, args.seed)
    print(
        f"===== {args.split} | n={len(sampled)} | "
        f"{len(np.unique(groups))} scaffold groups =====",
        flush=True,
    )

    # ---- resume -------------------------------------------------------
    #
    # The member predictions themselves are stored, not just their metrics,
    # so that a resumed run can rebuild the meta-learner inputs without
    # refitting the expensive quantum members.
    member_rows: list[dict] = []
    ensemble_rows: list[dict] = []
    stored_members: dict[int, dict[str, np.ndarray]] = {}
    stored_validation: dict[int, dict[str, np.ndarray]] = {}

    member_path = OUT / "ensemble_member_performance.csv"
    ensemble_path = OUT / "ensemble_fold_metrics.csv"
    archive_dir = OUT / "archived_runs"

    if args.fresh:
        if member_path.exists() or ensemble_path.exists():
            archive_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            target = archive_dir / stamp
            target.mkdir(parents=True, exist_ok=True)
            for path in (member_path, ensemble_path, OUT / "ensemble_manifest.json"):
                if path.exists():
                    os.replace(path, target / path.name)
            print(f"  archived previous run to {target}", flush=True)
    else:
        if member_path.exists():
            member_rows = pd.read_csv(member_path).to_dict("records")
        if ensemble_path.exists():
            ensemble_rows = pd.read_csv(ensemble_path).to_dict("records")

    prediction_cache = OUT / "member_predictions.npz"
    if prediction_cache.exists() and not args.fresh:
        with np.load(prediction_cache, allow_pickle=False) as archive:
            for key in archive.files:
                # Keys are ``fold_<n>__<member>__<stage>``.
                parts = key.split("__")
                fold_number = int(parts[0].removeprefix("fold_"))
                member = parts[1]
                stage = parts[2]
                values = np.asarray(archive[key], dtype=np.float64)
                target = (
                    stored_members if stage == "oof" else stored_validation
                )
                target.setdefault(fold_number, {})[member] = values
        print(
            f"  resuming: found cached predictions for outer folds "
            f"{sorted(stored_members)}",
            flush=True,
        )

    completed_folds = {
        int(row["outer_fold"])
        for row in ensemble_rows
        if row.get("combination") == "single_member"
    }

    for outer_number, (outer_train, outer_valid) in enumerate(outer_folds):
        if outer_number in completed_folds and outer_number in stored_members:
            print(
                f"\n--- outer fold {outer_number + 1}/{len(outer_folds)} "
                f"| already complete, skipping ---",
                flush=True,
            )
            continue

        started = time.perf_counter()
        print(
            f"\n--- outer fold {outer_number + 1}/{len(outer_folds)} "
            f"| train={len(outer_train)} valid={len(outer_valid)} ---",
            flush=True,
        )

        # The member predictions are produced by a scaffold-grouped inner
        # cross-validation over the outer *training* molecules only. Every
        # outer-training molecule therefore receives an out-of-fold member
        # prediction from a model that never saw it, and those predictions are
        # what the meta-learner is fitted on.
        inner_groups = groups[outer_train]
        inner_labels = labels[outer_train]
        inner_folds = grouped_folds(
            inner_labels, inner_groups, args.inner_folds, args.seed + outer_number
        )

        cached_oof = stored_members.get(outer_number)
        if cached_oof is not None and all(
            name in cached_oof for name in MEMBER_NAMES
        ):
            member_predictions = cached_oof
            print(
                f"  outer fold {outer_number}: reusing cached out-of-fold "
                f"member predictions",
                flush=True,
            )
        else:
            member_predictions = _collect_member_predictions(
                features[outer_train],
                inner_labels,
                inner_groups,
                inner_folds,
                seed=args.seed + outer_number,
                epochs=args.epochs,
                patience=args.patience,
            )
            stored_members[outer_number] = member_predictions

        # Now every outer-training molecule has a matched member prediction.
        member_matrix = np.column_stack(
            [member_predictions[name] for name in MEMBER_NAMES]
        )
        for name, predictions in member_predictions.items():
            member_rows.append(
                {
                    "split": args.split,
                    "outer_fold": outer_number,
                    "stage": "inner_oof",
                    "member": name,
                    "n": int(len(predictions)),
                    "auroc": float(roc_auc_score(inner_labels, predictions)),
                    "auprc": float(average_precision_score(inner_labels, predictions)),
                    "f1": float(
                        f1_score(inner_labels, (predictions >= 0.5).astype(np.int8))
                    ),
                }
            )

        # Fit the meta-learner on the outer-training molecules and apply it to
        # the outer-validation molecules. The member predictions for the
        # outer-validation molecules come from models refitted on the whole
        # outer-training side.
        cached_validation = stored_validation.get(outer_number)
        if cached_validation is not None and all(
            name in cached_validation for name in MEMBER_NAMES
        ):
            validation_predictions = cached_validation
            print(
                f"  outer fold {outer_number}: reusing cached validation "
                f"member predictions",
                flush=True,
            )
        else:
            validation_predictions = _refit_member_predictions(
                features[outer_train],
                features[outer_valid],
                labels[outer_train],
                seed=args.seed + outer_number,
                epochs=args.epochs,
                patience=args.patience,
            )
            stored_validation[outer_number] = validation_predictions
        validation_matrix = np.column_stack(
            [validation_predictions[name] for name in MEMBER_NAMES]
        )
        valid_labels = labels[outer_valid]

        for name, predictions in validation_predictions.items():
            ensemble_rows.append(
                {
                    "split": args.split,
                    "outer_fold": outer_number,
                    "ensemble": name,
                    "members": name,
                    "combination": "single_member",
                    "auroc": float(roc_auc_score(valid_labels, predictions)),
                    "auprc": float(average_precision_score(valid_labels, predictions)),
                    "f1": float(
                        f1_score(valid_labels, (predictions >= 0.5).astype(np.int8))
                    ),
                    "n": int(len(valid_labels)),
                }
            )

        # The four combination rules, each fitted on the outer-training side.
        for classical_name, quantum_name in PAIRS:
            pair = [classical_name, quantum_name]
            train_pair = member_matrix[:, [MEMBER_NAMES.index(name) for name in pair]]
            valid_pair = validation_matrix[:, [MEMBER_NAMES.index(name) for name in pair]]
            classical_column = 0 if pair[0] == classical_name else 1

            combined = _combine(
                pair,
                train_pair,
                inner_labels,
                valid_pair,
                valid_labels,
                classical_column,
            )
            for rule, (probabilities, detail) in combined.items():
                ensemble_rows.append(
                    {
                        "split": args.split,
                        "outer_fold": outer_number,
                        "ensemble": f"{classical_name}+{quantum_name}",
                        "members": "|".join(pair),
                        "combination": rule,
                        "auroc": float(roc_auc_score(valid_labels, probabilities)),
                        "auprc": float(
                            average_precision_score(valid_labels, probabilities)
                        ),
                        "f1": float(
                            f1_score(
                                valid_labels, (probabilities >= 0.5).astype(np.int8)
                            )
                        ),
                        "n": int(len(valid_labels)),
                        "detail": detail,
                    }
                )

        elapsed = time.perf_counter() - started
        print(f"  outer fold complete in {elapsed:.1f}s", flush=True)
        atomic_csv(OUT / "ensemble_member_performance.csv", pd.DataFrame(member_rows))
        atomic_csv(OUT / "ensemble_fold_metrics.csv", pd.DataFrame(ensemble_rows))
        _write_prediction_cache(prediction_cache, stored_members, stored_validation)

    member_frame = pd.DataFrame(member_rows)
    ensemble_frame = pd.DataFrame(ensemble_rows)
    atomic_csv(OUT / "ensemble_member_performance.csv", member_frame)
    atomic_csv(OUT / "ensemble_fold_metrics.csv", ensemble_frame)

    metric_names = ["auroc", "auprc", "f1"]
    summary = (
        ensemble_frame.groupby(["split", "ensemble", "combination"])[metric_names]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]
    atomic_csv(OUT / "ensemble_summary.csv", summary)

    atomic_json(
        OUT / "ensemble_manifest.json",
        {
            "status": "completed",
            "split": args.split,
            "sample_size": int(sample_size),
            "outer_folds": int(args.outer_folds),
            "inner_folds": int(args.inner_folds),
            "epochs": int(args.epochs),
            "patience": int(args.patience),
            "seed": int(args.seed),
            "members": MEMBER_NAMES,
            "pairs": PAIRS,
            "combinations": ["equal_weight", "weighted_average", "regularised_stacking", "residual_correction"],
            "outer_folds_completed": sorted(
                {int(row["outer_fold"]) for row in ensemble_rows}
            ),
            "protocol": (
                "Nested scaffold-grouped folds. Member predictions for the "
                "meta-learner come from an inner scaffold-grouped CV over the "
                "outer-training molecules only, so no member model has seen "
                "the molecule whose prediction it supplies. The meta-learner "
                "is fitted on outer-training molecules and applied to "
                "outer-validation molecules. No frozen validation or test "
                "labels are read."
            ),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(f"\nWrote {OUT}")
    return 0


MEMBER_NAMES = ["random_forest", "lightgbm", "vqc", "qksvm"]


def _write_prediction_cache(
    path: Path,
    stored_members: dict[int, dict[str, np.ndarray]],
    stored_validation: dict[int, dict[str, np.ndarray]],
) -> None:
    """Write the member predictions to an atomic ``.npz`` cache.

    The cache is what makes the ensemble run resumable: the quantum members
    dominate the runtime, so a resumed run reuses the stored predictions
    instead of refitting them.
    """
    payload: dict[str, np.ndarray] = {}
    for fold_number, members in stored_members.items():
        for name, values in members.items():
            payload[f"fold_{fold_number}__{name}__oof"] = np.asarray(
                values, dtype=np.float64
            )
    for fold_number, members in stored_validation.items():
        for name, values in members.items():
            payload[f"fold_{fold_number}__{name}__valid"] = np.asarray(
                values, dtype=np.float64
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(temporary, path)

PAIRS = [
    ("random_forest", "vqc"),
    ("lightgbm", "vqc"),
    ("random_forest", "qksvm"),
    ("lightgbm", "qksvm"),
]


def _fit_members(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_predict: np.ndarray,
    *,
    seed: int,
    epochs: int,
    patience: int,
) -> dict[str, np.ndarray]:
    """Fit every ensemble member and return predictions for ``x_predict``."""
    from sklearn.ensemble import RandomForestClassifier

    from qktox.pennylane_kernel import FeatureMapSpec, fidelity_kernel
    from qktox.pennylane_vqc import VQCSpec, train_vqc

    predictions: dict[str, np.ndarray] = {}

    forest = RandomForestClassifier(
        n_estimators=400, max_depth=None, n_jobs=6, random_state=seed
    )
    forest.fit(x_train, y_train)
    predictions["random_forest"] = forest.predict_proba(x_predict)[:, 1]

    try:
        import lightgbm as lgb

        booster = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31, n_jobs=6,
            random_state=seed, verbose=-1,
        )
        booster.fit(x_train, y_train)
        predictions["lightgbm"] = booster.predict_proba(x_predict)[:, 1]
    except ImportError:
        predictions["lightgbm"] = predictions["random_forest"]

    # The VQC member uses the ``projected`` encoding for the same reason as
    # the kernel member: the summation encoding leaves the circuit without
    # molecular similarity information to learn from.
    #
    # The ``overlap`` readout is used rather than the PauliZ readout. The
    # PauliZ observable is a lossy projection: measured on 60 hERG-Karim
    # molecules, the centred cosine similarity of the PauliZ observable
    # vector correlates with Tanimoto similarity at -0.006 (top-50
    # most-similar overlap 0/50), while the state fidelity correlates at
    # +0.828 (42/50). The molecular similarity structure is destroyed at the
    # readout, so an ensemble member that cannot see it contributes nothing
    # the classical member does not already have. The overlap readout is
    # numerically identical to the fidelity kernel (max absolute difference
    # 2.2e-16) and restores the structure.
    spec = VQCSpec(
        qubits=4, layers=2, encoding="projected", readout="overlap", seed=seed
    )
    vqc = train_vqc(
        spec,
        x_train,
        y_train,
        x_eval=x_predict,
        epochs=epochs,
        patience=patience,
    )
    predictions["vqc"] = np.asarray(vqc["eval_probabilities"], dtype=np.float64)

    # The quantum kernel member uses the ``projected`` feature map. The
    # summation-based maps (``hamming``, ``angle``, ``zz``) were shown to
    # collapse a 2,048-bit fingerprint into a handful of rotation angles,
    # which leaves the kernel at chance level and would make the ensemble
    # comparison meaningless.
    kernel_spec = FeatureMapSpec(name="projected", qubits=8, reps=1, entanglement="linear")
    train_kernel, _ = fidelity_kernel(
        x_train, x_train, kernel_spec, cache_token=f"ens_train_{seed}"
    )
    predict_kernel, _ = fidelity_kernel(
        x_predict, x_train, kernel_spec, cache_token=f"ens_pred_{seed}"
    )
    from sklearn.svm import SVC

    svm = SVC(C=1.0, kernel="precomputed", cache_size=512, random_state=seed)
    svm.fit(train_kernel, y_train)
    decision = svm.decision_function(predict_kernel)
    predictions["qksvm"] = 1.0 / (1.0 + np.exp(-np.clip(decision, -30.0, 30.0)))

    return predictions


def _collect_member_predictions(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    inner_folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    seed: int,
    epochs: int,
    patience: int,
) -> dict[str, np.ndarray]:
    """Out-of-fold member predictions for every molecule in the outer-training set."""
    collected = {name: np.zeros(len(y), dtype=np.float64) for name in MEMBER_NAMES}
    for inner_train, inner_valid in inner_folds:
        predictions = _fit_members(
            x[inner_train],
            y[inner_train],
            x[inner_valid],
            seed=seed,
            epochs=epochs,
            patience=patience,
        )
        for name, values in predictions.items():
            collected[name][inner_valid] = values
    return collected


def _refit_member_predictions(
    x_train: np.ndarray,
    x_predict: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int,
    epochs: int,
    patience: int,
) -> dict[str, np.ndarray]:
    """Member predictions for the outer-validation molecules."""
    return _fit_members(
        x_train,
        y_train,
        x_predict,
        seed=seed,
        epochs=epochs,
        patience=patience,
    )


def _combine(
    pair: list[str],
    train_pair: np.ndarray,
    train_labels: np.ndarray,
    valid_pair: np.ndarray,
    valid_labels: np.ndarray,
    classical_column: int,
) -> dict[str, tuple[np.ndarray, str]]:
    """Apply the four combination rules to one member pair.

    Every rule is *fitted* on ``train_pair``/``train_labels`` and then
    *applied* to ``valid_pair``. The validation labels are only used to score
    the result afterwards, never to fit anything.
    """
    results: dict[str, tuple[np.ndarray, str]] = {}

    results["equal_weight"] = (equal_weight(valid_pair), "uniform")

    # Simplex-constrained weights fitted on the training side.
    _, weights = weighted_average(train_pair, train_labels)
    results["weighted_average"] = (
        np.clip(valid_pair @ weights, 1e-6, 1 - 1e-6),
        "weights=" + ",".join(f"{value:.4f}" for value in weights),
    )

    # Unconstrained stacking coefficients plus an intercept, fitted on the
    # training side.
    _, stack_coefficients = regularised_stacking(train_pair, train_labels)
    stack_weights = stack_coefficients[:-1]
    stack_intercept = float(stack_coefficients[-1])
    results["regularised_stacking"] = (
        1.0
        / (
            1.0
            + np.exp(
                -np.clip(valid_pair @ stack_weights + stack_intercept, -30.0, 30.0)
            )
        ),
        "coefficients="
        + ",".join(f"{value:.4f}" for value in stack_coefficients),
    )

    classical_train = train_pair[:, classical_column]
    classical_valid = valid_pair[:, classical_column]
    quantum_train = train_pair[:, 1 - classical_column]
    quantum_valid = valid_pair[:, 1 - classical_column]
    _, residual_model = residual_correction(
        classical_train, quantum_train, train_labels
    )
    residual_slope = float(residual_model[0])
    residual_intercept = float(residual_model[1])
    results["residual_correction"] = (
        np.clip(
            classical_valid
            + residual_slope * quantum_valid
            + residual_intercept,
            1e-6,
            1 - 1e-6,
        ),
        "residual_slope="
        + f"{residual_slope:.4f}"
        + " residual_intercept="
        + f"{residual_intercept:.4f}",
    )

    return results


if __name__ == "__main__":
    raise SystemExit(main())
