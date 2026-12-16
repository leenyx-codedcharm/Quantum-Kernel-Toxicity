"""Phase G step 9: the full-cohort statistical comparison and run manifest.

Two deliverables are written here that the earlier pipeline stages do not
produce on their own, because they describe the whole run rather than one arm:

``SMILES_BERT_STATISTICAL_COMPARISON_full.csv``
    Every paired comparison between a classical model and a quantum run on the
    identical reduced matrix, with DeLong's test for the two correlated ROC
    curves and a scaffold-grouped paired bootstrap for positive F1. Both
    readouts are included, because the pilot found that the better readout
    depends on the input and the full cohort is where that is tested.

``SMILES_BERT_RUN_MANIFEST_full.json``
    What was actually run, as opposed to what was requested: the completed
    epoch counts, the seeds, the wall time, the feature dimensions, the model
    configurations and the exact resume information. Every number is read from
    an artefact another stage wrote, so the manifest cannot drift from the
    results.

The file names are suffixed with the cohort, so a full-cohort run never
overwrites the pilot's committed evidence. Nothing here reads the test
partition.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))
from importlib import import_module

_extract = import_module("03_extract_embeddings")

OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
FEATURE_DIR = OUTPUT_DIR / "features"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints/quantum"

READOUTS = ("overlap", "sigmoid")
#: A p-value below this is called significant. It is stated once so that the
#: counts in the manifest and the rows in the CSV use the same threshold.
ALPHA = 0.05

STATISTICAL_COLUMNS = [
    "cohort",
    "panel",
    "representation",
    "n_features",
    "n_train",
    "n_validation",
    "classical_model",
    "quantum_model",
    "quantum_seed",
    "quantum_readout",
    "quantum_encoding",
    "quantum_qubits",
    "quantum_layers",
    "quantum_learning_rate",
    "quantum_epochs_completed",
    "quantum_trainable_parameters",
    "classical_auroc",
    "quantum_auroc",
    "auroc_difference_classical_minus_quantum",
    "delong_auroc_classical",
    "delong_auroc_quantum",
    "delong_auroc_difference",
    "delong_p_value",
    "classical_positive_f1",
    "quantum_positive_f1",
    "f1_difference_classical_minus_quantum",
    "bootstrap_f1_difference",
    "bootstrap_f1_ci_low",
    "bootstrap_f1_ci_high",
    "bootstrap_f1_p_value",
    "bootstrap_replicates",
    "bootstrap_units",
    "bootstrap_group_count",
    "group_aware_p_value",
    "same_molecules",
    "same_training_rows",
    "same_threshold_policy",
    "validation_used_for_fitting",
    "test_partition_loaded",
    "statistical_note",
]


def comparison_path(cohort: str, readout: str) -> Path:
    suffix = "" if cohort == "pilot" else f"_{cohort}"
    readout_suffix = "" if readout == "overlap" else f"_{readout}"
    return OUTPUT_DIR / f"SMILES_BERT_MATCHED_COMPARISON{suffix}{readout_suffix}.csv"


def build_statistical_frame(cohort: str) -> pd.DataFrame:
    """Collect the paired tests from every readout's matched panel."""
    frames: list[pd.DataFrame] = []
    for readout in READOUTS:
        path = comparison_path(cohort, readout)
        if not path.is_file():
            raise FileNotFoundError(
                f"{path.relative_to(ROOT)} is missing, so the statistical "
                f"comparison for the {readout} readout cannot be built. The "
                "deliverable must cover every readout that was run rather "
                "than silently reporting only the primary one."
            )
        frame = pd.read_csv(path)
        matched = frame[frame["panel"] == "matched"].copy()
        if matched.empty:
            raise RuntimeError(f"{path.name} has no matched panel")
        matched["cohort"] = cohort
        # The readout is already a column of the matched panel, but recording
        # which file the row came from makes a merged table auditable when the
        # two readouts disagree.
        matched["source_file"] = path.name
        frames.append(matched)

    combined = pd.concat(frames, ignore_index=True)
    missing = [name for name in STATISTICAL_COLUMNS if name not in combined.columns]
    if missing:
        raise RuntimeError(
            "The matched panels do not carry the columns the statistical "
            f"deliverable needs: {', '.join(missing)}"
        )
    return combined[STATISTICAL_COLUMNS + ["source_file"]]


def summarise_tests(frame: pd.DataFrame) -> dict[str, Any]:
    """Counts that a reader would otherwise have to compute by hand."""
    summary: dict[str, Any] = {
        "alpha": ALPHA,
        "unit": "molecule-level paired predictions on the identical validation molecules",
        "auroc_test": "DeLong's test for two correlated ROC curves",
        "f1_test": "paired bootstrap resampling scaffold groups, not molecules",
    }
    for readout, group in frame.groupby("quantum_readout"):
        significant = group["delong_p_value"] < ALPHA
        classical_favouring = int(
            (significant & (group["auroc_difference_classical_minus_quantum"] > 0)).sum()
        )
        quantum_favouring = int(
            (significant & (group["auroc_difference_classical_minus_quantum"] < 0)).sum()
        )
        summary[str(readout)] = {
            "n_comparisons": int(len(group)),
            "classical_favouring_at_alpha": classical_favouring,
            "quantum_favouring_at_alpha": quantum_favouring,
            "inconclusive": int((~significant).sum()),
            "best_classical_auroc": float(group["classical_auroc"].max()),
            "best_quantum_auroc": float(group["quantum_auroc"].max()),
            "mean_auroc_difference_classical_minus_quantum": float(
                group["auroc_difference_classical_minus_quantum"].mean()
            ),
            "f1_bootstrap_significant": int(
                (group["bootstrap_f1_p_value"] < ALPHA).sum()
            ),
            "f1_bootstrap_favouring_quantum": int(
                (
                    (group["bootstrap_f1_p_value"] < ALPHA)
                    & (group["bootstrap_f1_difference"] < 0)
                ).sum()
            ),
        }
    return summary


def power_statement(frame: pd.DataFrame) -> dict[str, Any]:
    """Say plainly where the comparison does and does not have power.

    A test that does not reach significance is not evidence of no difference.
    Reporting the count of inconclusive comparisons alongside the effect sizes
    is what keeps the two apart.
    """
    groups = frame.groupby("quantum_readout")
    notes: list[str] = []
    for readout, group in groups:
        inconclusive = int((group["delong_p_value"] >= ALPHA).sum())
        total = int(len(group))
        notes.append(
            f"{readout}: {inconclusive} of {total} paired AUROC comparisons are "
            f"inconclusive at alpha {ALPHA}. An inconclusive DeLong result is "
            f"not evidence that the two models are equal; it is a statement "
            f"that this validation set cannot separate them."
        )
    return {
        "n_validation_molecules": int(frame["n_validation"].iloc[0]),
        "n_validation_scaffold_groups": int(frame["bootstrap_group_count"].iloc[0]),
        "notes": notes,
        "limitation": (
            "Three quantum seeds per representation quantify the circuit's "
            "own run-to-run spread. They are not independent replicates of "
            "the experiment: every seed sees the same training molecules, the "
            "same embedding and the same projection, so the across-seed "
            "standard deviation understates the uncertainty of the result."
        ),
    }


def build_run_manifest(cohort: str, frame: pd.DataFrame) -> dict[str, Any]:
    """What was actually run, read from the artefacts the stages wrote."""
    suffix = "" if cohort == "pilot" else f"_{cohort}"
    cohort_data = _extract.load_cohort(cohort)
    labels = cohort_data["train"]["labels"]
    validation_labels = cohort_data["validation"]["labels"]

    classical = pd.read_csv(
        OUTPUT_DIR / f"SMILES_BERT_CLASSICAL_RESULTS{suffix}.csv"
    )
    classical_runs = pd.read_csv(
        OUTPUT_DIR / f"SMILES_BERT_CLASSICAL_RUNS{suffix}.csv"
    )
    embeddings = json.loads(
        (OUTPUT_DIR / f"SMILES_BERT_EMBEDDING_MANIFEST{suffix}.json").read_text(
            encoding="utf-8"
        )
    )
    analysis = json.loads(
        (OUTPUT_DIR / f"SMILES_BERT_FEATURE_ANALYSIS{suffix}.json").read_text(
            encoding="utf-8"
        )
    )

    quantum_manifests: dict[str, Any] = {}
    completed_runs: list[dict[str, Any]] = []
    for readout in READOUTS:
        readout_suffix = "" if readout == "overlap" else f"_{readout}"
        path = OUTPUT_DIR / f"SMILES_BERT_QUANTUM_MANIFEST{suffix}{readout_suffix}.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path.relative_to(ROOT)} is missing, so the run manifest "
                f"cannot record the {readout} readout."
            )
        manifest = json.loads(path.read_text(encoding="utf-8"))
        quantum_manifests[readout] = manifest

        results = pd.read_csv(
            OUTPUT_DIR / f"SMILES_BERT_QUANTUM_RESULTS{suffix}{readout_suffix}.csv"
        )
        for _, row in results.iterrows():
            completed_runs.append(
                {
                    "readout": readout,
                    "representation": str(row["representation"]),
                    "model": str(row["model"]),
                    "seed": int(row["seed"]),
                    "epochs_completed": int(row["epochs_completed"]),
                    "best_epoch": int(row["best_epoch"]),
                    "epochs_budget": int(manifest["epochs"]),
                    "patience": int(manifest["patience"]),
                    "budget_limited": bool(
                        int(row["best_epoch"]) >= int(row["epochs_completed"])
                    ),
                    "wall_seconds": float(row["fit_seconds"]),
                    "oof_wall_seconds": float(row["oof_wall_seconds"]),
                    "final_train_loss": float(row["final_train_loss"]),
                    "n_features": int(row["n_features"]),
                    "trainable_parameters": int(row["trainable_parameters"]),
                    "auroc": float(row["auroc"]),
                    "positive_f1": float(row["positive_f1"]),
                    "mcc": float(row["mcc"]),
                    "oof_threshold": float(row["oof_threshold"]),
                    "reduced_checksum": str(row["reduced_checksum"]),
                    "angle_checksum": str(row["angle_checksum"]),
                    "status": str(row["status"]),
                }
            )

    budget_path = OUTPUT_DIR / f"SMILES_BERT_QUANTUM_BUDGET_REVIEW_{cohort}.json"
    budget = (
        json.loads(budget_path.read_text(encoding="utf-8")) if budget_path.is_file() else None
    )

    seeds = sorted({run["seed"] for run in completed_runs})
    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": cohort,
        "n_train": int(len(labels)),
        "n_validation": int(len(validation_labels)),
        "n_train_positive": int(labels.sum()),
        "n_train_negative": int(len(labels) - labels.sum()),
        "n_validation_positive": int(validation_labels.sum()),
        "n_validation_negative": int(len(validation_labels) - validation_labels.sum()),
        "encoder": {
            "model_id": embeddings["train"]["model_id"],
            "model_revision": embeddings["train"]["model_revision"],
            "pooling": embeddings["train"]["pooling"],
            "max_length": embeddings["train"]["max_length"],
            "hidden_size": embeddings["train"]["hidden_size"],
            "train_embedding_checksum": embeddings["train"]["embedding_checksum"],
            "validation_embedding_checksum": embeddings["validation"][
                "embedding_checksum"
            ],
            "n_train_molecules": embeddings["train"]["n_molecules"],
            "n_validation_molecules": embeddings["validation"]["n_molecules"],
        },
        "feature_dimensions": {
            entry["name"]: {
                "reduced_dimension": entry["reduced_dimension"],
                "original_dimension": entry["original_dimension"],
                "fitted_on": entry["fitted_on"],
                "training_fold": entry["training_fold"],
                "n_train": entry["n_train"],
                "explained_variance_total": entry["explained_variance_total"],
            }
            for entry in analysis["projections"]
        },
        "classical_arm": {
            "models": sorted(classical["model"].unique().tolist()),
            "representations": sorted(classical["representation"].unique().tolist()),
            "n_runs": int(len(classical)),
            "fit_seconds_total": float(classical_runs["fit_seconds"].sum()),
            "runs": [
                {
                    "model": str(row["model"]),
                    "representation": str(row["representation"]),
                    "feature_regime": str(row["feature_regime"]),
                    "n_features": int(row["n_features"]),
                    "n_train": int(row["n_train"]),
                    "fit_seconds": float(row["fit_seconds"]),
                    "parameters": str(row["parameters"]),
                }
                for _, row in classical_runs.iterrows()
            ],
        },
        "quantum_arm": {
            "readouts": list(READOUTS),
            "configuration": {
                readout: {
                    "qubits": manifest["qubits"],
                    "layers": manifest["layers"],
                    "encoding": manifest["encoding"],
                    "projections_per_qubit": manifest["projections_per_qubit"],
                    "optimizer": manifest["optimizer"],
                    "learning_rate": manifest["learning_rate"],
                    "epochs": manifest["epochs"],
                    "patience": manifest["patience"],
                    "batch_size": manifest["batch_size"],
                    "device": manifest["device"],
                    "oof_folds": manifest["oof_folds"],
                    "oof_split": manifest["oof_split"],
                    "fixed_threshold": manifest["fixed_threshold"],
                    "oof_threshold_metric": manifest["oof_threshold_metric"],
                }
                for readout, manifest in quantum_manifests.items()
            },
            "seeds": seeds,
            "n_completed_runs": len(completed_runs),
            "completed_runs": completed_runs,
            "verification": {
                readout: manifest["verification"]
                for readout, manifest in quantum_manifests.items()
            },
            "failures": {
                readout: manifest["failures"]
                for readout, manifest in quantum_manifests.items()
            },
        },
        "statistical_summary": summarise_tests(frame),
        "statistical_power": power_statement(frame),
        "budget_review": (
            {
                "artefact": str(budget_path.relative_to(ROOT)),
                "selected_representations": budget["selected_plan"][
                    "representations"
                ],
                "selected_readouts": budget["selected_plan"]["readouts"],
                "epochs_changed_from_pilot": budget["selected_plan"][
                    "epochs_changed_from_pilot"
                ],
                "runtime_estimate": budget["runtime_estimate"],
            }
            if budget is not None
            else None
        ),
        "resume": {
            "note": (
                "Every quantum run writes a checkpoint named by cohort, "
                "representation, configuration label, epoch budget, patience "
                "and batch size. Re-running the same command reuses a "
                "checkpoint whose stored fingerprint matches and rebuilds one "
                "whose fingerprint does not, so an edited configuration can "
                "never silently return an old run's numbers."
            ),
            "classical": (
                ".venv/Scripts/python.exe scripts/smiles_bert/05_run_classical.py "
                f"--cohort {cohort}"
            ),
            "quantum": [
                (
                    ".venv/Scripts/python.exe scripts/smiles_bert/06_run_quantum.py "
                    f"--cohort {cohort} --representations "
                    f"{' '.join(sorted({run['representation'].removeprefix('smiles_bert_') for run in completed_runs}))} "
                    f"--seeds {' '.join(str(seed) for seed in seeds)} "
                    f"--readout {readout} --epochs "
                    f"{quantum_manifests[readout]['epochs']} --patience "
                    f"{quantum_manifests[readout]['patience']}"
                )
                for readout in READOUTS
            ],
            "comparison": [
                (
                    ".venv/Scripts/python.exe scripts/smiles_bert/07_compare_models.py "
                    f"--cohort {cohort}"
                    + ("" if readout == "overlap" else f" --readout {readout}")
                )
                for readout in READOUTS
            ],
            "deliverables": (
                ".venv/Scripts/python.exe scripts/smiles_bert/"
                "10_full_cohort_deliverables.py "
                f"--cohort {cohort}"
            ),
            "checkpoint_directory": str(CHECKPOINT_DIR.relative_to(ROOT)),
            "checkpoint_count": int(
                len(list(CHECKPOINT_DIR.glob(f"{cohort}__*.npz")))
            ),
        },
        "test_partition_loaded": False,
        "test_labels_loaded": False,
        "validation_used_for_fitting": False,
        "validation_used_for_early_stopping": False,
        "validation_used_for_threshold": False,
        "validation_used_for_selection": False,
    }
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("pilot", "full"), default="full")
    args = parser.parse_args()

    suffix = "" if args.cohort == "pilot" else f"_{args.cohort}"
    frame = build_statistical_frame(args.cohort)
    statistical_path = (
        OUTPUT_DIR / f"SMILES_BERT_STATISTICAL_COMPARISON{suffix}.csv"
    )
    frame.to_csv(statistical_path, index=False)
    print(
        f"Wrote {len(frame)} rows to {statistical_path.relative_to(ROOT)}",
        flush=True,
    )

    manifest = build_run_manifest(args.cohort, frame)
    manifest_path = OUTPUT_DIR / f"SMILES_BERT_RUN_MANIFEST{suffix}.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {manifest_path.relative_to(ROOT)}", flush=True)

    summary = manifest["statistical_summary"]
    for readout in READOUTS:
        entry = summary[readout]
        print(
            f"  {readout}: {entry['n_comparisons']} comparisons, "
            f"classical-favouring {entry['classical_favouring_at_alpha']}, "
            f"quantum-favouring {entry['quantum_favouring_at_alpha']}, "
            f"inconclusive {entry['inconclusive']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
