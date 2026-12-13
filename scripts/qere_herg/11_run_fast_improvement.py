"""Run the QERE-hERG VQC fast improvement experiment.

The experiment reuses the locked 512/869 cohort, compares the readouts,
the feature spaces, the re-uploads, the learning rates and the loss
functions, and locks the decision threshold on training-side out-of-fold
predictions. Nothing is fitted on the validation cohort and the test
partition is never read.

Usage:
    .venv-pennylane/Scripts/python.exe scripts/qere_herg/11_run_fast_improvement.py \\
        --stage architecture|loss|perturbation|classical|all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.qml_fast_improvement import VQCConfig, evaluate, select_threshold
from qktox.qml_fast_train import train_configuration

OUT = ROOT / "experiments" / "qere_herg" / "qml_fast_improvement_v1"
COHORT = ROOT / "experiments" / "qere_herg" / "expanded_v1" / "data" / "cohort_512_scaffold_r0.npz"
PROCESSED = ROOT / "data" / "processed" / "herg_karim.csv"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_cohort() -> dict[str, Any]:
    """Load the locked 512/869 cohort and its cached feature blocks."""
    archive = np.load(COHORT, allow_pickle=True)
    data = {
        "train_y": archive["train_y"].astype(np.int8),
        "validation_y": archive["validation_y"].astype(np.int8),
        "train_mol_id": [str(item) for item in archive["train_mol_id"]],
        "validation_mol_id": [str(item) for item in archive["validation_mol_id"]],
    }
    for prefix in ("train", "validation"):
        for representation in ("ecfp4_2048", "ecfp4_rdkit_2d_14", "rdkit_2d_14"):
            key = f"{prefix}__{representation}"
            if key in archive.files:
                data[key] = np.asarray(archive[key], dtype=np.float64)
            for method, dimension in (("anova", 4), ("anova", 8)):
                suffix = f"__{method}__{dimension}d"
                block = f"{key}{suffix}"
                if block in archive.files:
                    data[block] = np.asarray(archive[block], dtype=np.float64)

    # The scaffold group is read from the curated dataset at the cached
    # row positions. The molecule identifier is only an index and carries
    # no structural information, so it cannot be used to derive the group.
    scaffolds = pd.read_csv(
        PROCESSED, usecols=["scaffold"], dtype={"scaffold": str}
    )["scaffold"].astype(str).to_numpy()
    data["train_scaffold"] = scaffolds[archive["train_row_index"].astype(np.int64)]
    data["validation_scaffold"] = scaffolds[
        archive["validation_row_index"].astype(np.int64)
    ]
    return data


def feature_block(data: dict[str, Any], prefix: str, feature_space: str) -> np.ndarray:
    """The feature matrix of one cohort half for one feature space."""
    if feature_space == "anova_4d":
        key = f"{prefix}__ecfp4_rdkit_2d_14__anova__4d"
    elif feature_space == "anova_8d":
        key = f"{prefix}__ecfp4_rdkit_2d_14__anova__8d"
    elif feature_space == "ecfp4":
        key = f"{prefix}__ecfp4_2048"
    elif feature_space == "rdkit_2d":
        key = f"{prefix}__rdkit_2d_14"
    else:
        raise ValueError(f"Unknown feature space {feature_space!r}")
    if key not in data:
        raise KeyError(f"Feature block {key!r} is not in the locked cohort")
    return data[key]


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------
def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


# --------------------------------------------------------------------------
# One configuration
# --------------------------------------------------------------------------
def run_configuration(
    config: VQCConfig,
    data: dict[str, Any],
    checkpoint_dir: Path,
    resume: bool = True,
) -> dict[str, Any]:
    """Train one configuration and collect its metrics and predictions."""
    train_x = feature_block(data, "train", config.feature_space)
    validation_x = feature_block(data, "validation", config.feature_space)
    if config.perturbation in ("input", "aware"):
        # An input perturbation needs a continuous representation; the
        # binary fingerprint is never perturbed.
        train_x = feature_block(data, "train", "rdkit_2d")
        validation_x = feature_block(data, "validation", "rdkit_2d")

    result = train_configuration(
        config,
        train_x,
        data["train_y"],
        data["train_scaffold"],
        validation_x,
        data["validation_y"],
        checkpoint_dir=checkpoint_dir,
        resume=resume,
    )
    outcome = result["outcome"]

    fixed = evaluate(data["validation_y"], outcome.validation_probabilities, 0.5)
    locked = evaluate(
        data["validation_y"], outcome.validation_probabilities, outcome.locked_threshold
    )
    oof_valid = np.isfinite(outcome.oof_probabilities)
    oof_metrics = evaluate(
        data["train_y"][oof_valid], outcome.oof_probabilities[oof_valid], 0.5
    )

    row = {
        "config": config.name,
        "seed": config.seed,
        "qubits": config.qubits,
        "layers": config.layers,
        "reuploads": config.reuploads,
        "encoding": config.encoding,
        "projections_per_qubit": config.projections_per_qubit,
        "readout": config.readout,
        "feature_space": config.feature_space,
        "loss": config.loss,
        "focal_gamma": config.focal_gamma,
        "positive_weight": config.positive_weight,
        "optimiser": config.optimiser,
        "learning_rate": config.learning_rate,
        "epochs_requested": config.epochs,
        "epochs_run": outcome.epochs_run,
        "best_epoch": outcome.best_epoch,
        "perturbation": config.perturbation,
        "perturbation_scale": config.perturbation_scale,
        "consistency_weight": config.consistency_weight,
        "n_trainable_parameters": int(
            outcome.theta.size + outcome.readout.size + 1
        ),
        "final_train_loss": outcome.final_train_loss,
        "mean_gradient_norm": float(
            np.mean(outcome.gradient_norms) if outcome.gradient_norms else float("nan")
        ),
        "locked_threshold": outcome.locked_threshold,
        "oof_threshold_score": result["oof_threshold_score"],
        "n_oof_covered": result["n_oof_covered"],
        "runtime_seconds": outcome.runtime_seconds,
    }
    for prefix, metrics in (("fixed", fixed), ("locked", locked), ("oof", oof_metrics)):
        for name, value in metrics.items():
            row[f"{prefix}_{name}"] = value

    predictions = pd.DataFrame(
        {
            "config": config.name,
            "seed": config.seed,
            "mol_id": data["validation_mol_id"],
            "y_true": data["validation_y"],
            "p_pred": outcome.validation_probabilities,
        }
    )
    return {"row": row, "predictions": predictions, "outcome": outcome}


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def architecture_configs(seeds: list[int]) -> list[VQCConfig]:
    """The shortlisted architecture and optimisation configurations.

    At most three configurations are shortlisted and each is run at two
    seeds, as the protocol requires. The shortlist is the one the
    measured pilot supports:

    * ``A1`` is the overlap readout with one data encoding. The overlap
      readout is the one that preserves the similarity structure of the
      encoded states, and one re-upload is the configuration whose
      training loss actually falls below the base rate.
    * ``A2`` is the same readout with two data re-uploads, which is the
      axis that the protocol asks to be measured.
    * ``A3`` is the PauliZ-observable baseline at the same learning
      rate, so that the readout comparison is made under identical
      conditions.

    The learning rate is 0.1 throughout, which is the rate at which the
    corrected encoding moves the training loss below ln(2).
    """
    configs: list[VQCConfig] = []
    for seed in seeds:
        configs.append(
            VQCConfig(
                name="A1_overlap_8d_lr0.1_r1",
                qubits=4,
                layers=2,
                reuploads=1,
                readout="overlap",
                feature_space="anova_8d",
                loss="bce",
                optimiser="adam",
                learning_rate=0.1,
                epochs=60,
                patience=12,
                seed=seed,
            )
        )
        configs.append(
            VQCConfig(
                name="A2_overlap_8d_lr0.1_r2",
                qubits=4,
                layers=2,
                reuploads=2,
                readout="overlap",
                feature_space="anova_8d",
                loss="bce",
                optimiser="adam",
                learning_rate=0.1,
                epochs=60,
                patience=12,
                seed=seed,
            )
        )
        configs.append(
            VQCConfig(
                name="A3_sigmoid_8d_lr0.1_r1",
                qubits=4,
                layers=2,
                reuploads=1,
                readout="sigmoid",
                feature_space="anova_8d",
                loss="bce",
                optimiser="adam",
                learning_rate=0.1,
                epochs=60,
                patience=12,
                seed=seed,
            )
        )
    return configs


def loss_configs(seeds: list[int]) -> list[VQCConfig]:
    """The loss comparison, run on the best architecture."""
    configs: list[VQCConfig] = []
    for seed in seeds:
        for loss, weight, gamma in (
            ("bce", 1.0, 2.0),
            ("weighted_bce", 1.5, 2.0),
            ("focal", 1.0, 2.0),
        ):
            configs.append(
                VQCConfig(
                    name=f"L_{loss}",
                    qubits=4,
                    layers=2,
                    reuploads=1,
                    readout="overlap",
                    feature_space="anova_8d",
                    loss=loss,
                    positive_weight=weight,
                    focal_gamma=gamma,
                    optimiser="adam",
                    learning_rate=0.1,
                    epochs=60,
                    patience=12,
                    seed=seed,
                )
            )
    return configs


def perturbation_configs(seeds: list[int]) -> list[VQCConfig]:
    """The perturbation comparison.

    The input perturbation is applied to the continuous RDKit 2D
    descriptors; the binary fingerprint is never perturbed. Every
    configuration is evaluated on the original, unperturbed validation
    molecules.
    """
    configs: list[VQCConfig] = []
    for seed in seeds:
        for name, perturbation, scale, space in (
            ("P_none", "none", 0.0, "anova_8d"),
            ("P_parameter", "parameter", 0.2, "anova_8d"),
            ("P_input", "input", 0.2, "rdkit_2d"),
            ("P_aware", "aware", 0.2, "rdkit_2d"),
        ):
            configs.append(
                VQCConfig(
                    name=name,
                    qubits=4,
                    layers=2,
                    reuploads=1,
                    readout="overlap",
                    feature_space=space,
                    loss="bce",
                    optimiser="adam",
                    learning_rate=0.1,
                    epochs=60,
                    patience=12,
                    perturbation=perturbation,
                    perturbation_scale=scale,
                    consistency_weight=1.0,
                    seed=seed,
                )
            )
    return configs


def classical_control(data: dict[str, Any], seeds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random Forest and LightGBM on the *same* 512/869 molecules.

    This is the matched classical control. It is deliberately not the
    7 790-molecule five-fold benchmark: the numbers here answer the
    question "what can a classical model do on exactly these 512
    training molecules", which is the only fair comparison with a VQC
    trained on the same 512.

    Two representations are reported. ``ecfp4_2048`` is the full binary
    fingerprint, which is what the published benchmark used.
    ``ecfp4_rdkit_2d_14__anova__8d`` is the *same eight-dimensional
    ANOVA projection of the combined fingerprint and descriptor block*
    that the VQC receives, so the classical model and the quantum model
    see exactly the same information and the comparison isolates the
    model class rather than the feature set.
    """
    import time

    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef
    from sklearn.metrics import precision_score, recall_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    train_y = data["train_y"]
    validation_y = data["validation_y"]

    representations = {
        "ecfp4_2048": "ecfp4",
        "anova_8d": "anova_8d",
    }

    rows = []
    predictions = []
    for representation, feature_space in representations.items():
        train_x = feature_block(data, "train", feature_space)
        validation_x = feature_block(data, "validation", feature_space)

        scaler = StandardScaler().fit(train_x)
        scaled_train = scaler.transform(train_x)
        scaled_validation = scaler.transform(validation_x)

        models = {
            "random_forest": RandomForestClassifier(
                n_estimators=500, min_samples_leaf=1, class_weight="balanced",
                random_state=seeds[0], n_jobs=-1,
            ),
            "gradient_boosting": GradientBoostingClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=3,
                random_state=seeds[0],
            ),
            "lightgbm": None,
            "logistic_regression": LogisticRegression(
                max_iter=3000, C=1.0, class_weight="balanced",
            ),
        }
        try:
            import lightgbm as lgb

            models["lightgbm"] = lgb.LGBMClassifier(
                n_estimators=500, learning_rate=0.05, num_leaves=31,
                class_weight="balanced", random_state=seeds[0], verbose=-1,
            )
        except Exception:  # noqa: BLE001 - LightGBM is optional
            pass

        for name, model in models.items():
            if model is None:
                continue
            features_train = scaled_train if name == "logistic_regression" else train_x
            features_validation = (
                scaled_validation if name == "logistic_regression" else validation_x
            )
            started = time.perf_counter()
            model.fit(features_train, train_y)
            probabilities = model.predict_proba(features_validation)[:, 1]
            elapsed = time.perf_counter() - started
            predicted = probabilities >= 0.5
            rows.append(
                {
                    "model": name,
                    "n_train": len(train_y),
                    "n_validation": len(validation_y),
                    "representation": representation,
                    "n_features": int(train_x.shape[1]),
                    "positive_f1": float(f1_score(validation_y, predicted, zero_division=0)),
                    "macro_f1": float(
                        f1_score(validation_y, predicted, average="macro", zero_division=0)
                    ),
                    "precision": float(precision_score(validation_y, predicted, zero_division=0)),
                    "recall": float(recall_score(validation_y, predicted, zero_division=0)),
                    "mcc": float(matthews_corrcoef(validation_y, predicted)),
                    "auroc": float(roc_auc_score(validation_y, probabilities)),
                    "auprc": float(average_precision_score(validation_y, probabilities)),
                    "predicted_positive_rate": float(predicted.mean()),
                    "actual_positive_rate": float(validation_y.mean()),
                    "runtime_seconds": elapsed,
                }
            )
            predictions.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "representation": representation,
                        "mol_id": data["validation_mol_id"],
                        "y_true": validation_y,
                        "p_pred": probabilities,
                    }
                )
            )
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        default="all",
        choices=["architecture", "loss", "perturbation", "classical", "all"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261201, 20261202])
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoints").mkdir(exist_ok=True)
    (OUT / "predictions").mkdir(exist_ok=True)

    data = load_cohort()
    print(
        f"cohort: {len(data['train_y'])} train / {len(data['validation_y'])} validation, "
        f"train positive rate {data['train_y'].mean():.4f}, "
        f"validation positive rate {data['validation_y'].mean():.4f}",
        flush=True,
    )

    results_path = OUT / "VQC_OPTIMISATION_RESULTS.csv"
    predictions_path = OUT / "predictions" / "vqc_validation_predictions.csv"
    history_path = OUT / "VQC_TRAINING_HISTORY.csv"

    existing_rows: list[dict[str, Any]] = []
    if results_path.is_file():
        existing_rows = pd.read_csv(results_path).to_dict("records")
    done = {(row["config"], int(row["seed"])) for row in existing_rows}

    all_rows = list(existing_rows)
    all_predictions: list[pd.DataFrame] = []
    if predictions_path.is_file():
        all_predictions.append(pd.read_csv(predictions_path))
    all_history: list[pd.DataFrame] = []
    if history_path.is_file():
        all_history.append(pd.read_csv(history_path))

    stages = (
        ["architecture", "loss", "perturbation", "classical"]
        if args.stage == "all"
        else [args.stage]
    )

    for stage in stages:
        if stage == "classical":
            rows, predictions = classical_control(data, args.seeds)
            if not rows.empty:
                rows["stage"] = "classical_control"
                atomic_csv(OUT / "VQC_CLASSICAL_COMPARISON.csv", rows)
                all_predictions.append(predictions)
            continue

        if stage == "architecture":
            configs = architecture_configs(args.seeds)
        elif stage == "loss":
            configs = loss_configs(args.seeds)
        else:
            configs = perturbation_configs(args.seeds)

        for config in configs:
            if (config.name, config.seed) in done:
                print(f"skipping {config.name} seed={config.seed} (already done)", flush=True)
                continue
            print(f"=== {config.name} seed={config.seed} ===", flush=True)
            started = time.perf_counter()
            try:
                outcome = run_configuration(
                    config, data, OUT / "checkpoints" / stage, resume=args.resume
                )
            except Exception as error:  # noqa: BLE001 - recorded, not swallowed
                print(f"  FAILED: {error}", flush=True)
                all_rows.append(
                    {
                        "config": config.name,
                        "seed": config.seed,
                        "stage": stage,
                        "status": "failed",
                        "error": str(error)[:500],
                        "runtime_seconds": time.perf_counter() - started,
                    }
                )
                atomic_csv(results_path, pd.DataFrame(all_rows))
                continue

            row = outcome["row"]
            row["stage"] = stage
            row["status"] = "ok"
            all_rows.append(row)
            all_predictions.append(outcome["predictions"])
            all_history.append(pd.DataFrame(outcome["outcome"].history))
            atomic_csv(results_path, pd.DataFrame(all_rows))
            atomic_csv(predictions_path, pd.concat(all_predictions, ignore_index=True))
            if all_history:
                atomic_csv(history_path, pd.concat(all_history, ignore_index=True))
            print(
                f"  AUROC={row['locked_auroc']:.4f} "
                f"F1@0.5={row['fixed_positive_f1']:.4f} "
                f"F1@locked={row['locked_positive_f1']:.4f} "
                f"(threshold {row['locked_threshold']:.4f}) "
                f"in {row['runtime_seconds']:.0f}s",
                flush=True,
            )

    # ---- the deliverable tables ---------------------------------------
    results = pd.DataFrame(all_rows)
    if not results.empty:
        ok = results[results.get("status", "ok") == "ok"]
        atomic_csv(OUT / "VQC_OPTIMISATION_RESULTS.csv", results)
        loss_rows = ok[ok["stage"] == "loss"].copy() if "stage" in ok.columns else pd.DataFrame()
        if not loss_rows.empty:
            atomic_csv(OUT / "VQC_LOSS_COMPARISON.csv", loss_rows)
        perturbation_rows = (
            ok[ok["stage"] == "perturbation"].copy() if "stage" in ok.columns else pd.DataFrame()
        )
        if not perturbation_rows.empty:
            atomic_csv(OUT / "VQC_PERTURBATION_RESULTS.csv", perturbation_rows)

        threshold_rows = ok[
            [
                "config",
                "seed",
                "stage",
                "locked_threshold",
                "oof_threshold_score",
                "fixed_positive_f1",
                "locked_positive_f1",
                "fixed_precision",
                "locked_precision",
                "fixed_recall",
                "locked_recall",
                "locked_auroc",
                "locked_macro_f1",
                "locked_mcc",
                "locked_auprc",
            ]
        ].copy()
        atomic_csv(OUT / "VQC_THRESHOLD_ANALYSIS.csv", threshold_rows)

    manifest = {
        "experiment": "qml_fast_improvement_v1",
        "cohort": {
            "archive": str(COHORT.relative_to(ROOT).as_posix()),
            "n_train": int(len(data["train_y"])),
            "n_validation": int(len(data["validation_y"])),
            "train_positive_rate": float(data["train_y"].mean()),
            "validation_positive_rate": float(data["validation_y"].mean()),
        },
        "stages_run": stages,
        "seeds": args.seeds,
        "completed_configurations": len([row for row in all_rows if row.get("status") == "ok"]),
        "failed_configurations": len([row for row in all_rows if row.get("status") == "failed"]),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_json(OUT / "VQC_RUN_MANIFEST.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
