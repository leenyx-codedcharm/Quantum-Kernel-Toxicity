"""Phase E: the quantum version.

The circuit receives **the same reduced matrix the classical reduced arm
received**. This script loads the exact ``.npz`` files that
``04_analyze_embeddings.py`` wrote and that ``05_run_classical.py`` read, and
it verifies the relationship between the two matrices before training anything:

* the classical arm is given ``train`` / ``validation``;
* the circuit is given ``train_angles`` / ``validation_angles``;
* the angle matrix is the reduced matrix multiplied by **one global scalar**
  that was fitted on the training rows. A single scalar is a bijection, so no
  feature is added, dropped, re-weighted or re-ordered. The scalar exists
  because a rotation gate needs a bounded angle; a per-column rescaling would
  have changed the relative scale of the principal components and would
  therefore have changed the geometry the classical arm sees.

That check is *measured* here rather than asserted, and the measured factor is
written into the results.

Every configuration records the learning rate, epochs, batch size, optimiser,
final loss, circuit layers, qubit count, readout, random seed and training
time. Three seeds are run so that the across-seed spread is visible rather
than a single lucky number.

Two verifications gate the training:

``verify_gradients``
    the regression test for the zero-gradient defect diagnosed in this
    repository's earlier VQC work. A circuit whose readout discards the input
    would report an all-zero gradient and would silently train to the base
    rate.

``verify_input_sensitivity``
    perturbs each reduced dimension in turn and measures the change in the
    readout features. A dimension that produces no change is a dimension the
    circuit is silently discarding, which would break the matched comparison.

Neither verification touches the validation partition.

The test partition is never loaded.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))
from importlib import import_module

from qktox.smiles_bert.embedding_cache import array_checksum
from qktox.smiles_bert.evaluation import (
    grouped_folds,
    scaffold_group_ids,
    summarise_across_seeds,
)
from qktox.smiles_bert.quantum import (
    ENCODINGS,
    READOUTS,
    QuantumConfig,
    evaluate_quantum,
    quantum_oof_probabilities,
    train_quantum,
    verify_gradients,
    verify_input_sensitivity,
)

_extract = import_module("03_extract_embeddings")

OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
FEATURE_DIR = OUTPUT_DIR / "features"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints/quantum"

OOF_SEED = 20261216
DEFAULT_REPRESENTATIONS = ("pca_4d", "pca_8d", "anova_4d", "anova_8d")
DEFAULT_SEEDS = (20261201, 20261202, 20261203)
PRIMARY_READOUT = "overlap"


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def load_representation(cohort_name: str, name: str) -> dict[str, Any]:
    """Load one reduced matrix and verify the quantum input is a bijection.

    Raises if the molecule IDs do not match the cohort, if the labels differ,
    or if the angle matrix is not a single global rescaling of the reduced
    matrix.
    """
    path = FEATURE_DIR / f"{cohort_name}_{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path.relative_to(ROOT)} is missing. Run "
            "scripts/smiles_bert/04_analyze_embeddings.py first."
        )
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.keys())
        if "train_angles" not in keys or "validation_angles" not in keys:
            raise RuntimeError(
                f"{name} has no angle matrix. It was written as a classical "
                "comparison point only and is not fed to the circuit."
            )
        payload = {
            "name": name,
            "train": np.asarray(archive["train"], dtype=np.float64),
            "validation": np.asarray(archive["validation"], dtype=np.float64),
            "train_angles": np.asarray(archive["train_angles"], dtype=np.float64),
            "validation_angles": np.asarray(
                archive["validation_angles"], dtype=np.float64
            ),
            "train_mol_id": archive["train_mol_id"].astype(str),
            "validation_mol_id": archive["validation_mol_id"].astype(str),
            "train_y": archive["train_y"].astype(np.int8),
            "validation_y": archive["validation_y"].astype(np.int8),
        }

    if payload["train"].shape != payload["train_angles"].shape:
        raise RuntimeError(f"{name}: the angle matrix has a different shape")
    if payload["validation"].shape != payload["validation_angles"].shape:
        raise RuntimeError(f"{name}: the validation angle matrix has a different shape")

    # The angle map must be one global scalar, so that the circuit sees the
    # same geometry as the classical model. This is measured, not assumed.
    nonzero = np.abs(payload["train"]) > 1e-12
    if not nonzero.any():
        raise RuntimeError(f"{name}: the reduced training matrix is all zeros")
    ratios = payload["train_angles"][nonzero] / payload["train"][nonzero]
    factor = float(np.median(ratios))
    deviation = float(np.max(np.abs(ratios - factor)))
    residual = float(
        np.max(np.abs(payload["train_angles"] - factor * payload["train"]))
    )
    if deviation > 1e-9 or residual > 1e-9:
        raise RuntimeError(
            f"{name}: the angle matrix is not a single global rescaling of the "
            f"reduced matrix (max deviation {deviation:.3e}, residual "
            f"{residual:.3e}). A per-column rescaling would change the "
            "geometry the classical arm sees, so the matched comparison would "
            "no longer hold."
        )

    payload["angle_factor"] = factor
    payload["angle_factor_max_deviation"] = deviation
    payload["angle_residual"] = residual
    payload["angle_scale"] = float(np.max(np.abs(payload["train_angles"])))
    payload["angle_is_bijection_of_reduced"] = True
    payload["reduced_checksum"] = array_checksum(payload["train"])
    payload["angle_checksum"] = array_checksum(payload["train_angles"])
    return payload


# ---------------------------------------------------------------------------
# checkpointing
# ---------------------------------------------------------------------------


def checkpoint_path(cohort_name: str, representation: str, config: QuantumConfig) -> Path:
    # ``config.label()`` carries the qubits, layers, encoding, projections,
    # readout, learning rate and seed, but not the epoch budget. A checkpoint
    # from a short smoke run must never be reused for the full run, so the
    # budget is part of the filename as well as of the stored fingerprint.
    batch = "full" if config.batch_size is None else str(config.batch_size)
    return (
        CHECKPOINT_DIR
        / f"{cohort_name}__{representation}__{config.label()}"
        f"_e{config.epochs}_p{config.patience}_b{batch}.npz"
    )


def config_fingerprint(config: QuantumConfig) -> dict[str, Any]:
    """Everything that would change the trained circuit."""
    return {
        "config": config.to_dict(),
        "label": config.label(),
        "device": config.device,
    }



def save_checkpoint(
    path: Path,
    *,
    probabilities: np.ndarray,
    oof: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    """Write one run's arrays and metadata as a single atomic file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            probabilities=np.asarray(probabilities, dtype=np.float64),
            oof=np.asarray(oof, dtype=np.float64),
            # A checkpoint is internal state, so NaN is tolerated here; the
            # deliverables are written with allow_nan=False below.
            metadata=np.asarray(json.dumps(metadata, allow_nan=True)),
        )
    temporary.replace(path)


def load_checkpoint(
    path: Path, expected: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Load a checkpoint, or ``None`` if it is absent or does not match.

    A checkpoint whose stored fingerprint differs from the requested one is
    rebuilt rather than reused, so an edited configuration cannot silently
    return an old run's numbers.
    """
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"]))
            if metadata.get("fingerprint") != expected:
                print(
                    f"    {path.name}: stored configuration differs, rebuilding",
                    flush=True,
                )
                return None
            return (
                saved["probabilities"].astype(np.float64),
                saved["oof"].astype(np.float64),
                metadata,
            )
    except Exception as error:  # noqa: BLE001 - a corrupt checkpoint is rebuilt
        print(f"    ignoring unusable checkpoint {path.name}: {error}", flush=True)
        return None


def sanitise(value: Any) -> Any:
    """Replace NaN with None so a JSON deliverable can be written strictly."""
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if isinstance(value, dict):
        return {key: sanitise(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitise(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------


def run_verifications(
    payload: dict[str, Any], config: QuantumConfig, n_samples: int
) -> dict[str, Any]:
    """Gradient and input-sensitivity checks, on training rows only."""
    x = payload["train_angles"]
    y = payload["train_y"].astype(np.float64)
    gradients = verify_gradients(config, x, y, n_samples=n_samples)
    sensitivity = verify_input_sensitivity(config, x)
    return {"gradients": gradients, "input_sensitivity": sensitivity}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("pilot", "full"), default="pilot")
    parser.add_argument(
        "--representations",
        nargs="*",
        default=list(DEFAULT_REPRESENTATIONS),
        help="Reduced representations to feed to the circuit.",
    )
    parser.add_argument(
        "--seeds", nargs="*", type=int, default=list(DEFAULT_SEEDS)
    )
    parser.add_argument("--qubits", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--encoding", choices=ENCODINGS, default="multi_projected")
    parser.add_argument("--projections-per-qubit", type=int, default=4)
    parser.add_argument("--readout", choices=READOUTS, default=PRIMARY_READOUT)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--oof-folds", type=int, default=3)
    parser.add_argument("--gradient-samples", type=int, default=32)
    parser.add_argument(
        "--skip-verification",
        action="store_true",
        help="Skip the gradient and input-sensitivity gates (not recommended).",
    )
    args = parser.parse_args()

    # The results filename is fixed by the deliverables list, so a secondary
    # readout must never be written over the primary one. This is the same
    # rule the earlier VQC stage directories follow.
    suffix = "" if args.cohort == "pilot" else f"_{args.cohort}"
    if args.readout != PRIMARY_READOUT:
        suffix += f"_{args.readout}"

    cohort = _extract.load_cohort(args.cohort)
    train = cohort["train"]
    validation = cohort["validation"]
    labels = train["labels"]
    groups = scaffold_group_ids(train["scaffolds"], train["mol_ids"])
    folds = grouped_folds(labels, groups, args.oof_folds, OOF_SEED)

    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"Cohort={args.cohort} train={len(labels)} "
        f"validation={len(validation['labels'])} folds={args.oof_folds} "
        f"readout={args.readout} encoding={args.encoding}",
        flush=True,
    )

    metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    verification: dict[str, Any] = {}
    representation_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for name in args.representations:
        payload = load_representation(args.cohort, name)
        if not np.array_equal(payload["train_mol_id"], train["mol_ids"]):
            raise RuntimeError(f"{name}: training molecule IDs do not match the cohort")
        if not np.array_equal(
            payload["validation_mol_id"], validation["mol_ids"]
        ):
            raise RuntimeError(f"{name}: validation molecule IDs do not match the cohort")
        if not np.array_equal(payload["train_y"], labels):
            raise RuntimeError(f"{name}: training labels do not match the cohort")
        if not np.array_equal(payload["validation_y"], validation["labels"]):
            raise RuntimeError(f"{name}: validation labels do not match the cohort")

        representation_rows.append(
            {
                "representation": f"smiles_bert_{name}",
                "n_features": int(payload["train"].shape[1]),
                "angle_factor": payload["angle_factor"],
                "angle_factor_max_deviation": payload["angle_factor_max_deviation"],
                "angle_residual": payload["angle_residual"],
                "train_angle_abs_max": payload["angle_scale"],
                "validation_angle_abs_max": float(
                    np.max(np.abs(payload["validation_angles"]))
                ),
                "angle_is_bijection_of_reduced": True,
                "reduced_checksum": payload["reduced_checksum"],
                "angle_checksum": payload["angle_checksum"],
            }
        )
        print(
            f"\n=== {name} ({payload['train'].shape[1]} features, angle factor "
            f"{payload['angle_factor']:.6f})",
            flush=True,
        )

        # The verification gate is run once per representation with the
        # primary seed. It depends on the encoding and the readout, which are
        # fixed for the whole run, so repeating it per seed would add nothing.
        base_config = QuantumConfig(
            qubits=args.qubits,
            layers=args.layers,
            encoding=args.encoding,
            readout=args.readout,
            projections_per_qubit=args.projections_per_qubit,
            learning_rate=args.learning_rate,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            seed=args.seeds[0],
        )
        if args.skip_verification:
            verification[name] = {"skipped": True}
            print("  verification skipped", flush=True)
        else:
            started = time.perf_counter()
            checks = run_verifications(payload, base_config, args.gradient_samples)
            verification[name] = checks
            gradients = checks["gradients"]
            sensitivity = checks["input_sensitivity"]
            print(
                f"  gradients: {gradients['theta_gradient_nonzero']}/"
                f"{gradients['theta_parameter_count']} circuit parameters receive "
                f"gradient (max |d| {gradients['theta_gradient_abs_max']:.3e})",
                flush=True,
            )
            print(
                f"  sensitivity: all dimensions influence circuit="
                f"{sensitivity['all_dimensions_influence_circuit']} "
                f"(min change {sensitivity['min_max_abs_change']:.3e}) "
                f"[{time.perf_counter() - started:.1f}s]",
                flush=True,
            )
            if not gradients["all_parameters_receive_gradient"]:
                raise RuntimeError(
                    f"{name}: the circuit does not receive gradient on every "
                    "parameter. This is the zero-gradient defect and the run "
                    "would silently train to the base rate."
                )
            if not sensitivity["all_dimensions_influence_circuit"]:
                raise RuntimeError(
                    f"{name}: at least one reduced dimension does not influence "
                    "the circuit, so the matched comparison would be false."
                )

        for seed in args.seeds:
            config = QuantumConfig(
                qubits=args.qubits,
                layers=args.layers,
                encoding=args.encoding,
                readout=args.readout,
                projections_per_qubit=args.projections_per_qubit,
                learning_rate=args.learning_rate,
                epochs=args.epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                seed=seed,
            )
            path = checkpoint_path(args.cohort, name, config)
            fingerprint = {
                **config_fingerprint(config),
                "representation": name,
                "cohort": args.cohort,
                "oof_folds": int(args.oof_folds),
                "oof_seed": OOF_SEED,
                "reduced_checksum": payload["reduced_checksum"],
                "angle_checksum": payload["angle_checksum"],
            }
            reused = load_checkpoint(path, fingerprint)

            if reused is not None:
                probabilities, oof, metadata = reused
                print(f"  seed {seed}: reused checkpoint", flush=True)
            else:
                try:
                    started = time.perf_counter()
                    # No evaluation set is passed: the circuit is fitted on the
                    # training rows alone, exactly as the classical arm was, so
                    # the validation partition cannot influence early stopping
                    # or the choice of the best epoch.
                    result = train_quantum(
                        config, payload["train_angles"], labels.astype(np.float64)
                    )
                    fit_seconds = float(result["wall_seconds"])

                    oof, fold_records = quantum_oof_probabilities(
                        config,
                        payload["train_angles"],
                        labels.astype(np.float64),
                        folds,
                    )
                    row, probabilities = evaluate_quantum(
                        config,
                        result,
                        payload["validation_angles"],
                        validation["labels"],
                        oof_labels=labels,
                        oof_probabilities=oof,
                    )
                    row["representation"] = f"smiles_bert_{name}"
                    row["cohort"] = args.cohort
                    row["status"] = "completed"
                    row["oof_folds"] = int(args.oof_folds)
                    row["oof_wall_seconds"] = float(
                        sum(record["wall_seconds"] for record in fold_records)
                    )
                    row["angle_factor"] = payload["angle_factor"]
                    row["reduced_checksum"] = payload["reduced_checksum"]
                    row["angle_checksum"] = payload["angle_checksum"]

                    metadata = {
                        "fingerprint": fingerprint,
                        "row": row,
                        "fit_seconds": fit_seconds,
                        "final_history": result["history"],
                        "fold_records": fold_records,
                        "best_epoch": int(result["best_epoch"]),
                        "n_parameters": int(result["n_parameters"]),
                        "n_observables": int(result["n_observables"]),
                        "elapsed_seconds": float(time.perf_counter() - started),
                    }
                    save_checkpoint(
                        path,
                        probabilities=probabilities,
                        oof=oof,
                        metadata=metadata,
                    )
                    print(
                        f"  seed {seed}: {row['epochs_completed']} epochs, "
                        f"fit {fit_seconds:.1f}s, total "
                        f"{metadata['elapsed_seconds']:.1f}s",
                        flush=True,
                    )
                except Exception as error:  # noqa: BLE001 - recorded, not hidden
                    failures.append(
                        {
                            "representation": name,
                            "seed": int(seed),
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
                    print(f"  seed {seed}: FAILED {type(error).__name__}: {error}")
                    continue

            row = dict(metadata["row"])
            metric_rows.append(row)
            print(
                f"      AUROC={row['auroc']:.4f} F1={row['positive_f1']:.4f} "
                f"MCC={row['mcc']:.4f} "
                f"| OOF-threshold F1={row.get('oof_positive_f1', float('nan')):.4f}",
                flush=True,
            )

            for record in metadata["final_history"]:
                history_rows.append(
                    {
                        "cohort": args.cohort,
                        "model": row["model"],
                        "representation": row["representation"],
                        "seed": int(seed),
                        "phase": "final_model",
                        "fold": -1,
                        "epoch": int(record["epoch"]),
                        "train_loss": float(record["train_loss"]),
                        "eval_auroc": record.get("eval_auroc"),
                        "eval_auprc": record.get("eval_auprc"),
                        "note": (
                            "fitted on all training rows; no evaluation set is "
                            "passed, so there is no per-epoch evaluation score"
                        ),
                    }
                )
            for fold_record in metadata["fold_records"]:
                for record in fold_record["history"]:
                    history_rows.append(
                        {
                            "cohort": args.cohort,
                            "model": row["model"],
                            "representation": row["representation"],
                            "seed": int(seed),
                            "phase": "oof_fold",
                            "fold": int(fold_record["fold"]),
                            "epoch": int(record["epoch"]),
                            "train_loss": float(record["train_loss"]),
                            "eval_auroc": record.get("eval_auroc"),
                            "eval_auprc": record.get("eval_auprc"),
                            "note": (
                                "early stopping on the inner training-side "
                                "fold, never on validation or test"
                            ),
                        }
                    )

            for mol_id, smiles, y_true, probability in zip(
                validation["mol_ids"],
                validation["smiles"],
                validation["labels"],
                probabilities,
            ):
                prediction_rows.append(
                    {
                        "cohort": args.cohort,
                        "model": row["model"],
                        "feature_regime": "reduced",
                        "representation": row["representation"],
                        "seed": int(seed),
                        "mol_id": str(mol_id),
                        "smiles": str(smiles),
                        "y_true": int(y_true),
                        "p_pred": float(probability),
                    }
                )
            for mol_id, y_true, probability in zip(train["mol_ids"], labels, oof):
                oof_rows.append(
                    {
                        "cohort": args.cohort,
                        "model": row["model"],
                        "feature_regime": "reduced",
                        "representation": row["representation"],
                        "seed": int(seed),
                        "mol_id": str(mol_id),
                        "y_true": int(y_true),
                        "p_pred": float(probability),
                        "source": "training-side scaffold-grouped out-of-fold",
                    }
                )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUTPUT_DIR / f"SMILES_BERT_QUANTUM_RESULTS{suffix}.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        PREDICTION_DIR / f"quantum_validation_predictions{suffix}.csv", index=False
    )
    pd.DataFrame(oof_rows).to_csv(
        PREDICTION_DIR / f"quantum_oof_predictions{suffix}.csv", index=False
    )
    pd.DataFrame(history_rows).to_csv(
        OUTPUT_DIR / f"SMILES_BERT_TRAINING_HISTORY{suffix}.csv", index=False
    )

    summary = (
        metrics.groupby(["representation", "model"], as_index=False)
        .apply(
            lambda group: pd.Series(
                summarise_across_seeds(group.to_dict("records"))
            ),
            include_groups=False,
        )
        if not metrics.empty
        else pd.DataFrame()
    )
    if not summary.empty:
        summary.to_csv(
            OUTPUT_DIR / f"SMILES_BERT_QUANTUM_SUMMARY{suffix}.csv", index=False
        )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": args.cohort,
        "n_train": int(len(labels)),
        "n_validation": int(len(validation["labels"])),
        "oof_folds": int(args.oof_folds),
        "oof_split": "scaffold-grouped StratifiedGroupKFold",
        "oof_seed": OOF_SEED,
        "fixed_threshold": 0.50,
        "oof_threshold_metric": "positive_f1",
        "seeds": [int(seed) for seed in args.seeds],
        "qubits": args.qubits,
        "layers": args.layers,
        "encoding": args.encoding,
        "projections_per_qubit": args.projections_per_qubit,
        "readout": args.readout,
        "optimizer": "adam",
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "device": "default.qubit",
        "representations": representation_rows,
        "verification": sanitise(verification),
        "failures": failures,
        "n_metric_rows": int(len(metrics)),
        "test_partition_loaded": False,
        "test_labels_loaded": False,
        "validation_used_for_fitting": False,
        "validation_used_for_early_stopping": False,
        "validation_used_for_threshold": False,
        "input_note": (
            "The circuit receives the angle matrix, which is the reduced "
            "matrix the classical arm receives multiplied by one global scalar "
            "fitted on the training rows. A single scalar is a bijection, so no "
            "feature is added, dropped, re-weighted or re-ordered. The "
            "deviation from a single scalar is measured and recorded above."
        ),
    }
    (OUTPUT_DIR / f"SMILES_BERT_QUANTUM_MANIFEST{suffix}.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print(
        f"\nWrote {len(metrics)} rows to SMILES_BERT_QUANTUM_RESULTS{suffix}.csv"
    )
    if failures:
        print(f"{len(failures)} run(s) FAILED; see the manifest.", flush=True)
        for failure in failures:
            print(f"  {failure['representation']} seed {failure['seed']}: "
                  f"{failure['error']}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
