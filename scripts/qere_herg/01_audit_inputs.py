"""Audit existing classical/QML artifacts without reading test labels."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.qere_herg import (  # noqa: E402
    load_locked_pilot_inputs,
    sha256_file,
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def run() -> Path:
    config_path = ROOT / "experiments/qere_herg/configs/qere_herg.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{config_path}: expected a YAML mapping")

    legacy_full = ROOT / "results/classical_baselines/herg_karim/full"
    legacy_trials_path = legacy_full / "tuning_trials.csv"
    legacy_manifest_path = legacy_full / "experiment_manifest.json"
    grouped_cv = ROOT / "results/paper_replication/classical/grouped_cv/herg_karim"
    grouped_trials_path = grouped_cv / "cv_trials.csv"
    grouped_folds_path = grouped_cv / "cv_fold_scores.csv"
    f1_summary_path = (
        grouped_cv / "f1_analysis/fast_completed_candidates/f1_summary.csv"
    )
    learning_curve_path = (
        ROOT
        / "results/quantum_benchmarks/herg_karim/qm_hybrid_v1/"
        "learning_curve_screen_v1/experiment_manifest.json"
    )
    existing_qml_lock_path = (
        ROOT
        / "results/quantum_benchmarks/herg_karim/pennylane_research/"
        "hybrid_vqc_adam/selection_lock.json"
    )
    required = (
        legacy_trials_path,
        legacy_manifest_path,
        grouped_trials_path,
        grouped_folds_path,
        f1_summary_path,
        learning_curve_path,
        existing_qml_lock_path,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required audit input(s) missing: " + ", ".join(missing))

    aligned_pilot = load_locked_pilot_inputs(ROOT, config)
    legacy_manifest = _read_json(legacy_manifest_path)
    legacy_trials = pd.read_csv(legacy_trials_path)
    legacy_selected = legacy_trials[
        legacy_trials["selected"].astype(str).str.lower().isin({"true", "1"})
    ]
    legacy_validation = (
        legacy_selected.groupby("model", as_index=False)["validation_auroc"]
        .mean()
        .sort_values("validation_auroc", ascending=False)
    )

    cv_trials = pd.read_csv(grouped_trials_path)
    cv_folds = pd.read_csv(grouped_folds_path)
    f1_summary = pd.read_csv(f1_summary_path)
    learning_manifest = _read_json(learning_curve_path)
    qml_lock = _read_json(existing_qml_lock_path)
    if qml_lock.get("test_labels_accessed_for_selection") is not False:
        raise ValueError("Existing PennyLane lock does not certify training/validation-only selection")

    current_split = "scaffold_r0"
    current_candidates = cv_trials[cv_trials["split"].eq(current_split)]
    current_model_candidates = current_candidates[
        current_candidates["model"].ne("class_prior")
    ]
    current_fit_seconds = float(
        current_model_candidates[
            current_model_candidates["model"].eq("logistic_regression")
            & current_model_candidates["representation"].eq("ecfp4_2048")
        ]["fit_seconds"].sum()
    )
    cached_pilot = aligned_pilot["partitions"]
    feature_shapes = {
        representation: list(values.shape)
        for representation, values in cached_pilot["train"]["features"].items()
    }

    split_data = json.loads(
        (ROOT / config["split_file"]).read_text(encoding="utf-8-sig")
    )
    split_sizes = {
        name: {partition: len(indices) for partition, indices in split.items()}
        for name, split in split_data.items()
    }
    inputs = {
        "config": config_path,
        "legacy_trials": legacy_trials_path,
        "legacy_manifest": legacy_manifest_path,
        "grouped_trials": grouped_trials_path,
        "grouped_fold_scores": grouped_folds_path,
        "f1_summary": f1_summary_path,
        "qm_learning_curve_manifest": learning_curve_path,
        "pennylane_vqc_lock": existing_qml_lock_path,
        "processed_dataset": ROOT / config["processed_file"],
        "frozen_splits": ROOT / config["split_file"],
        "legacy_feature_manifest": (
            ROOT / config["legacy_feature_dir"] / "feature_manifest.json"
        ),
    }
    checksums = {name: sha256_file(path) for name, path in inputs.items()}

    audit = {
        "status": "phase_a_audit_completed",
        "dataset": "herg_karim",
        "test_labels_read": False,
        "cached_all_row_features_opened_for_alignment": True,
        "test_feature_values_used_for_fit_or_evaluation": False,
        "historical_classical_benchmark": {
            "trial_rows": int(len(legacy_trials)),
            "selected_validation_rows": int(len(legacy_selected)),
            "models": sorted(legacy_trials["model"].unique().tolist()),
            "mean_selected_validation_auroc_by_model": {
                str(row.model): float(row.validation_auroc)
                for row in legacy_validation.itertuples(index=False)
            },
            "runtime_rdkit": legacy_manifest.get(
                "baseline_runtime_versions", {}
            ).get("rdkit"),
            "feature_note": (
                "This completed validation-selected benchmark used its recorded "
                "historical feature/cache provenance; its test metrics were not "
                "read or used for this audit's selection."
            ),
        },
        "current_grouped_cv": {
            "manifest_status": _read_json(grouped_cv / "run_manifest.json").get("status"),
            "trial_rows": int(len(cv_trials)),
            "fold_score_rows": int(len(cv_folds)),
            "completed_trials_by_split_model_representation": {
                str(key): int(value)
                for key, value in cv_trials.groupby(
                    ["split", "model", "representation"]
                ).size().to_dict().items()
            },
            "completed_model_families": sorted(
                current_model_candidates["model"].unique().tolist()
            ),
            "largest_completed_mean_cv_auroc": float(
                current_model_candidates["mean_cv_auroc"].max()
            ),
            "logistic_ecfp4_recorded_fit_seconds_scaffold_r0": current_fit_seconds,
            "observed_12_candidate_logistic_ecfp4_hours_scaffold_r0": (
                current_fit_seconds / 3600.0
            ),
            "status_caveat": (
                "The manifest says running but its update timestamp is stale; "
                "this audit did not restart or stop any benchmark process."
            ),
        },
        "current_f1_replay": {
            "selected_candidate_rows": int(len(f1_summary)),
            "summaries": f1_summary[
                [
                    "split",
                    "model",
                    "representation",
                    "candidate_index",
                    "positive_f1_mean",
                    "positive_f1_std",
                    "auroc_mean",
                    "auroc_std",
                ]
            ].to_dict(orient="records"),
            "scope_note": (
                "Reduced-scope training-side OOF analysis. It is not a full "
                "classical benchmark or test result."
            ),
        },
        "existing_quantum_experiments": {
            "pennylane_vqc_status": qml_lock.get("status"),
            "pennylane_vqc_train_rows": qml_lock["sample_sizes"]["train"],
            "pennylane_vqc_validation_rows": qml_lock["sample_sizes"]["val"],
            "pennylane_vqc_test_labels_accessed_for_selection": qml_lock.get(
                "test_labels_accessed_for_selection"
            ),
            "qm_hybrid_learning_screen_status": learning_manifest["status"],
            "qm_hybrid_learning_screen_train_sizes": (
                learning_manifest["training_sizes"]
            ),
            "qm_hybrid_learning_screen_test_labels_accessed": (
                learning_manifest["test_labels_accessed"]
            ),
            "qm_hybrid_learning_screen_records": learning_manifest["records"],
        },
        "feature_inventory": {
            "legacy_rdkit_descriptor_count": len(
                aligned_pilot["descriptor_names"]
            ),
            "legacy_feature_source_rdkit": aligned_pilot["feature_source_rdkit"],
            "pilot_training_rows": int(len(cached_pilot["train"]["y"])),
            "pilot_validation_rows": int(len(cached_pilot["val"]["y"])),
            "pilot_training_label_counts": {
                str(label): int(count)
                for label, count in zip(
                    *np.unique(cached_pilot["train"]["y"], return_counts=True)
                )
            },
            "cached_feature_shapes": feature_shapes,
            "current_grouped_cv_rdkit_version": "2026.09.1",
            "feature_compatibility_caveat": (
                "The legacy pilot cache has 14 descriptors from RDKit 2022.09.5; "
                "the newer grouped-CV cache uses 217 RDKit descriptors from "
                "RDKit 2026.09.1. They are separate feature protocols and will "
                "not be compared as if identical."
            ),
            "frozen_split_sizes": split_sizes,
        },
        "limitations_and_next_steps": [
            "The strongest matched grouped-CV classical model is not yet determined; the current grouped-CV run only covers Logistic Regression and class prior on scaffold_r0.",
            "Do not select a QERE architecture from historical test metrics.",
            "No new QERE test evaluation is authorized before a selection lock and protocol addendum.",
            "The xTB descriptor cache is coverage-limited and is not included in this pilot.",
            "A full grouped-CV matrix is substantially more expensive than the smoke-only scope and needs a staged runtime budget.",
        ],
        "input_sha256": checksums,
    }

    output_dir = ROOT / config["pilot_output_dir"] / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "phase_a_audit_final.json"
    report_path = output_dir / "phase_a_audit_final.md"
    if json_path.exists() or report_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing QERE audit outputs in {output_dir}"
        )
    json_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    lines = [
        "# QERE-hERG Phase A: Repository and Benchmark Audit",
        "",
        "This is a read-only audit. No test labels, test metrics, or test predictions were read.",
        "",
        "## Existing classical benchmark",
        "",
        f"- Historical completed benchmark: {len(legacy_trials)} tuning rows, "
        f"{len(legacy_selected)} validation-selected rows, five frozen repeats.",
        f"- Its recorded RDKit version is "
        f"{audit['historical_classical_benchmark']['runtime_rdkit']}.",
        "- Validation-only selected AUROC means by model are listed below; these "
        "historical results are not a substitute for matched training-only grouped CV.",
        "",
        "| Model | Mean selected validation AUROC |",
        "|---|---:|",
    ]
    for row in legacy_validation.itertuples(index=False):
        lines.append(f"| {row.model} | {row.validation_auroc:.4f} |")
    lines.extend(
        [
            "",
            "## Current training-only grouped CV",
            "",
            f"- Current CV inputs contain {len(cv_trials)} completed trial rows and "
            f"{len(cv_folds)} fold-score rows, all on `scaffold_r0`.",
            "- Completed model families are limited to Logistic Regression and the "
            "class-prior control; the current broad best-classical candidate is "
            "therefore not established.",
            f"- The 12-candidate Logistic Regression + ECFP4 run on `scaffold_r0` "
            f"records {current_fit_seconds / 3600.0:.2f} hours of model fit time.",
            "- A separate F1 replay reports its reduced-scope OOF results; it is "
            "not a final test benchmark.",
            "",
            "## Existing quantum work",
            "",
            f"- PennyLane 0.45.1 VQC lock: `{qml_lock.get('status')}`, "
            f"{qml_lock['sample_sizes']['train']} training and "
            f"{qml_lock['sample_sizes']['val']} validation molecules.",
            f"- Existing QM-hybrid validation screen: "
            f"{learning_manifest['status']}, train sizes "
            f"{learning_manifest['training_sizes']}, "
            f"{learning_manifest['records']} records.",
            "- These pilot runs do not constitute a matched five-scaffold QERE comparison.",
            "",
            "## Feature provenance and alignment",
            "",
            f"- Exact locked pilot inputs align to "
            f"{len(cached_pilot['train']['y'])} train and "
            f"{len(cached_pilot['val']['y'])} validation molecule IDs.",
            f"- The legacy feature cache contains "
            f"{len(aligned_pilot['descriptor_names'])} RDKit descriptors "
            f"(RDKit {aligned_pilot['feature_source_rdkit']}).",
            "- The newer grouped-CV cache uses 217 RDKit descriptors generated "
            "with RDKit 2026.09.1. These feature protocols are not interchangeable.",
            "- The audit uses the exact locked pilot IDs and does not load test labels.",
            "- Cached all-row feature arrays and structural metadata are opened for row alignment; test feature values are not selected for fitting or evaluation.",
            "",
            "## Safe next steps",
            "",
            "- Build and execute only a small, resumable train/validation smoke pilot "
            "using `default.qubit`; do not open test labels.",
            "- Use the same locked training and validation IDs for classical and quantum "
            "pilot inputs.",
            "- Before any held-out test evaluation, finish baseline selection, record "
            "the QERE selection lock, and add the user-specified primary F1 protocol "
            "before accessing test labels.",
            "- Estimate full grouped-CV runtime before extending beyond the pilot.",
            "",
            "Input checksums and machine-readable details are in `phase_a_audit_final.json`.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Audit report: {report_path}")
    print(f"Audit manifest: {json_path}")
    return report_path


if __name__ == "__main__":
    run()
