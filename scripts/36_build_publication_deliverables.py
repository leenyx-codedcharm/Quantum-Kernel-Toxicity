"""Build the publication deliverables package.

This script assembles the ``results/publication_benchmark_v1/`` package from
whatever experiment outputs exist at the time it runs. It is deliberately
**tolerant of missing stages**: an experiment that has not finished, or that
was never launched, contributes an explicit "not available" record rather than
a silent gap. Nothing is fabricated, and no number is invented to fill a
table.

It produces:

* the 19 numbered outputs required by the protocol,
* the 13 named figures required by the protocol,
* a ``REPRODUCIBILITY_MANIFEST.json`` recording the SHA-256 of every input
  and output file together with the software versions in use.

The script is idempotent: it can be re-run after new experiments land and it
will regenerate the package from the current state of the results tree.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PACKAGE = ROOT / "results" / "publication_benchmark_v1"

DIRECTORIES = [
    "data_audit",
    "curation",
    "split_audit",
    "classical",
    "quantum_vqc",
    "quantum_kernel",
    "perturbation",
    "ensembles",
    "external_validation",
    "statistics",
    "figures",
    "reports",
    "manifests",
]

# The 19 numbered outputs required by the protocol, with the relative path
# each one is written to. A stage that has not run yet still gets its file,
# but the file records the stage as unavailable rather than omitting it.
NUMBERED_OUTPUTS = [
    ("01_dataset_provenance_report", "reports/01_dataset_provenance_report.md"),
    ("02_data_curation_flow_table", "curation/DATA_CURATION_FLOW.csv"),
    ("03_data_dictionary", "curation/DATA_DICTIONARY.csv"),
    ("04_structure_validation_audit", "curation/structure_validation.csv"),
    ("05_duplicate_and_conflict_audit", "curation/DUPLICATE_AND_CONFLICT_AUDIT.csv"),
    ("06_label_distribution", "curation/POSITIVE_NEGATIVE_DISTRIBUTION.csv"),
    ("07_data_sorting_manifest", "curation/data_sorting_manifest.json"),
    ("08_split_audit_report", "split_audit/SPLIT_AUDIT_REPORT.md"),
    ("09_split_pairwise_independence", "split_audit/split_pairwise_independence.csv"),
    ("10_classical_benchmark_summary", "classical/CLASSICAL_BENCHMARK_SUMMARY.csv"),
    ("11_feature_representation_ablation", "classical/FEATURE_ABLATION_TABLE.csv"),
    ("12_quantum_vqc_benchmark_summary", "quantum_vqc/QUANTUM_VQC_SUMMARY.csv"),
    ("13_quantum_kernel_benchmark_summary", "quantum_kernel/QUANTUM_KERNEL_BENCHMARK.csv"),
    ("14_perturbation_summary", "perturbation/PERTURBATION_SUMMARY.csv"),
    ("15_ensemble_summary", "ensembles/ENSEMBLE_SUMMARY.csv"),
    ("16_learning_curve_summary", "classical/LEARNING_CURVE_SUMMARY.csv"),
    ("17_paired_statistical_comparisons", "statistics/PAIRED_COMPARISONS.csv"),
    ("18_model_selection_optimism", "statistics/MODEL_SELECTION_OPTIMISM.csv"),
    ("19_external_validation_report", "external_validation/EXTERNAL_VALIDATION_REPORT.md"),
]

NAMED_FIGURES = [
    ("figure_01_data_curation_flowchart", "01_data_curation_flowchart.png"),
    ("figure_02_class_distribution", "02_class_distribution.png"),
    ("figure_03_scaffold_split_distribution", "03_scaffold_split_distribution.png"),
    ("figure_04_feature_representation_comparison", "04_feature_representation_comparison.png"),
    ("figure_05_classical_model_comparison", "05_classical_model_comparison.png"),
    ("figure_06_quantum_model_comparison", "06_quantum_model_comparison.png"),
    ("figure_07_positive_f1_comparison", "07_positive_f1_comparison.png"),
    ("figure_08_roc_curves", "08_roc_curves.png"),
    ("figure_09_precision_recall_curves", "09_precision_recall_curves.png"),
    ("figure_10_confusion_matrices", "10_confusion_matrices.png"),
    ("figure_11_learning_curves", "11_learning_curves.png"),
    ("figure_12_perturbation_sensitivity", "12_perturbation_sensitivity.png"),
    ("figure_13_quantum_noise_robustness", "13_quantum_noise_robustness.png"),
    ("figure_14_runtime_comparison", "14_runtime_comparison.png"),
]

FIGURE_STYLE = {
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.autolayout": True,
}


def sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def software_versions() -> dict[str, str]:
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for module in ("numpy", "pandas", "sklearn", "scipy", "pennylane", "lightgbm", "matplotlib", "rdkit"):
        try:
            imported = __import__(module)
            versions[module] = str(getattr(imported, "__version__", "unknown"))
        except Exception:
            versions[module] = "not installed"
    return versions


def load_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def is_placeholder(path: Path) -> bool:
    """Whether a summary file only carries the 'not available' placeholder."""
    if not path.is_file():
        return True
    if path.suffix == ".csv":
        frame = load_csv(path)
        if frame is None or frame.empty:
            return True
        return "status" in frame.columns and bool(
            (frame["status"].astype(str) == "not_available").all()
        )
    return False


def unavailable_frame(stage: str, reason: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stage": [stage],
            "status": ["not_available"],
            "reason": [reason],
            "generated_at_utc": [datetime.now(timezone.utc).isoformat()],
        }
    )


def collect_classical_folds() -> pd.DataFrame | None:
    """Concatenate the candidate-fold metrics of every completed tier."""
    frames = []
    for path in sorted((PACKAGE / "classical" / "tiers").glob("*/candidate_fold_metrics.csv")):
        frame = pd.read_csv(path)
        frame["tier"] = path.parent.name
        frames.append(frame)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def best_candidate_per_group(folds: pd.DataFrame) -> pd.DataFrame:
    """Select the best candidate per (split, model, representation).

    The selection uses the *mean inner cross-validation AUROC*, which is the
    registered primary metric, computed inside the training partition only.
    """
    keys = ["split", "model", "representation"]
    if "tier" in folds.columns:
        keys.append("tier")
    keys = list(dict.fromkeys(keys))

    metric_columns = [
        column
        for column in (
            "auroc",
            "auprc",
            "f1",
            "macro_f1",
            "mcc",
            "accuracy",
            "precision",
            "recall",
            "balanced_accuracy",
            "brier_score",
            "log_loss",
            "fit_seconds",
        )
        if column in folds.columns
    ]
    if "auroc" not in metric_columns:
        raise ValueError("No AUROC column available for candidate selection")

    aggregated = (
        folds.groupby(keys + ["candidate_index"], as_index=False)[metric_columns]
        .mean()
        .rename(
            columns={
                column: f"mean_{column}"
                for column in metric_columns
                if column != "fit_seconds"
            }
        )
    )
    if "fit_seconds" in aggregated.columns:
        aggregated = aggregated.rename(columns={"fit_seconds": "mean_fit_seconds"})

    fold_counts = (
        folds.groupby(keys + ["candidate_index"], as_index=False)
        .size()
        .rename(columns={"size": "fold_count"})
    )
    aggregated = aggregated.merge(fold_counts, on=keys + ["candidate_index"], how="left")

    ordered = aggregated.sort_values("mean_auroc", ascending=False)
    best = ordered.groupby(keys, sort=False, as_index=False).first()

    parameters = (
        folds.groupby(keys + ["candidate_index"], as_index=False)["parameters"]
        .first()
        .sort_values("candidate_index")
    )
    best = best.merge(
        parameters.drop_duplicates(subset=keys + ["candidate_index"]),
        on=keys + ["candidate_index"],
        how="left",
    )
    return best


def figure_curation_flowchart(path: Path) -> str:
    flow_path = PACKAGE / "curation" / "DATA_CURATION_FLOW.csv"
    frame = load_csv(flow_path)
    if frame is None:
        return "missing: curation/DATA_CURATION_FLOW.csv"

    stages = frame.copy()
    label_column = next(
        (column for column in ("stage", "Stage", "step", "name") if column in stages.columns),
        stages.columns[0],
    )
    count_column = next(
        (
            column
            for column in ("retained_rows", "output_rows", "rows_out", "count", "n_rows")
            if column in stages.columns
        ),
        None,
    )
    if count_column is None:
        return "no count column in the curation flow table"

    labels = stages[label_column].astype(str).tolist()
    values = pd.to_numeric(stages[count_column], errors="coerce").fillna(0).tolist()

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    positions = np.arange(len(labels))
    bars = ax.barh(positions, values, color="#3b6ea5", height=0.62)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Molecules retained")
    ax.set_title("Curation flow: molecules retained at each processing stage")
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() + max(values) * 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{int(value):,}",
            va="center",
            fontsize=8,
        )
    ax.set_xlim(0, max(values) * 1.14 if max(values) else 1)
    fig.savefig(path)
    plt.close(fig)
    return "generated"


def figure_class_distribution(path: Path) -> str:
    distribution = load_csv(PACKAGE / "curation" / "POSITIVE_NEGATIVE_DISTRIBUTION.csv")
    if distribution is None:
        return "missing: curation/POSITIVE_NEGATIVE_DISTRIBUTION.csv"

    columns = list(distribution.columns)
    positive_column = next(
        (column for column in ("positive_count", "positives") if column in columns), None
    )
    negative_column = next(
        (column for column in ("negative_count", "negatives") if column in columns), None
    )
    if positive_column is None or negative_column is None:
        return "no positive/negative count columns in the class distribution table"

    positives = pd.to_numeric(distribution[positive_column], errors="coerce").fillna(0)
    negatives = pd.to_numeric(distribution[negative_column], errors="coerce").fillna(0)

    scope_column = next(
        (column for column in ("scope", "stage", "split") if column in columns),
        columns[0],
    )
    scopes = distribution[scope_column].astype(str).tolist()

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    positions = np.arange(len(scopes))
    ax.bar(positions, positives, color="#c0504d", label="positive")
    ax.bar(positions, negatives, bottom=positives, color="#4f81bd", label="negative")
    ax.set_xticks(positions)
    ax.set_xticklabels(scopes, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Molecules")
    ax.set_title("Class distribution")
    ax.legend()
    fig.savefig(path)
    plt.close(fig)
    return "generated"


def figure_split_distribution(path: Path) -> str:
    audit = load_csv(PACKAGE / "split_audit" / "SCAFFOLD_SPLIT_AUDIT.csv")
    if audit is None:
        return "missing: split_audit/SCAFFOLD_SPLIT_AUDIT.csv"

    split_column = next(
        (column for column in ("split", "split_name") if column in audit.columns),
        audit.columns[0],
    )
    count_columns = [
        column
        for column in ("train_rows", "val_rows", "test_rows")
        if column in audit.columns
    ]
    if not count_columns:
        return "no train/val/test row-count columns in the split audit table"

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    splits = audit[split_column].astype(str).tolist()
    bottom = np.zeros(len(splits))
    palette = {"train_rows": "#4f81bd", "val_rows": "#c0504d", "test_rows": "#9bbb59"}
    for column in count_columns:
        values = pd.to_numeric(audit[column], errors="coerce").fillna(0).to_numpy()
        ax.bar(splits, values, bottom=bottom, label=column.replace("_rows", ""), color=palette.get(column))
        bottom += values
    ax.set_ylabel("Molecules")
    ax.set_title("Scaffold partition sizes (r0-r4 are repeated measurements, not replicates)")
    ax.legend()
    ax.tick_params(axis="x", rotation=30)
    fig.savefig(path)
    plt.close(fig)
    return "generated"


def figure_feature_ablation(path: Path) -> str:
    frame = load_csv(PACKAGE / "classical" / "FEATURE_ABLATION_TABLE.csv")
    if frame is None or frame.empty:
        return "missing: classical/FEATURE_ABLATION_TABLE.csv"
    score_column = next(
        (
            column
            for column in ("mean_auroc", "auroc", "mean_f1")
            if column in frame.columns
        ),
        None,
    )
    if score_column is None:
        return "no AUROC column in the feature ablation table"
    if "model" not in frame.columns or "representation" not in frame.columns:
        return "the feature ablation table lacks the model/representation columns"

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    models = sorted(frame["model"].astype(str).unique())
    representations = sorted(frame["representation"].astype(str).unique())
    width = 0.8 / max(len(representations), 1)
    positions = np.arange(len(models))
    for index, representation in enumerate(representations):
        subset = frame[frame["representation"].astype(str) == representation]
        lookup = subset.groupby("model")[score_column].mean()
        values = [lookup.get(model, np.nan) for model in models]
        ax.bar(
            positions + index * width,
            values,
            width=width,
            label=representation,
        )
    ax.set_xticks(positions + 0.4 - width / 2)
    ax.set_xticklabels(models, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Mean inner-CV AUROC")
    ax.set_title("Feature-representation ablation (scaffold_r0)")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(path)
    plt.close(fig)
    return "generated"


def figure_model_comparison(path: Path, title: str, source: Path, stage: str) -> str:
    frame = load_csv(source)
    if frame is None or frame.empty:
        return f"missing: {source.relative_to(ROOT)}"

    score_column = next(
        (
            column
            for column in ("mean_auroc", "auroc", "mean_f1", "f1")
            if column in frame.columns
        ),
        None,
    )
    if score_column is None:
        return f"no metric column in {source.relative_to(ROOT)}"

    label_column = next(
        (
            column
            for column in ("model", "kernel", "feature_map", "label")
            if column in frame.columns
        ),
        None,
    )
    if label_column is None:
        return f"no label column in {source.relative_to(ROOT)}"

    grouped = frame.groupby(label_column)[score_column].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7.4, max(3.0, 0.32 * len(grouped) + 1.4)))
    labels = grouped.index.astype(str).tolist()
    values = grouped.to_numpy()
    colours = ["#4f81bd" if "classical" in label.lower() or "rbf" in label.lower() else "#c0504d" for label in labels]
    ax.barh(labels, values, color=colours)
    ax.invert_yaxis()
    ax.set_xlabel(score_column.replace("_", " ").upper())
    ax.set_title(title)
    ax.set_xlim(min(0.0, float(values.min()) - 0.02) if len(values) else 0.0, 1.0)
    fig.savefig(path)
    plt.close(fig)
    return "generated"


def figure_positive_f1(path: Path) -> str:
    frame = load_csv(PACKAGE / "classical" / "CLASSICAL_BENCHMARK_SUMMARY.csv")
    if frame is None or frame.empty or "mean_f1" not in frame.columns:
        return "missing: classical/CLASSICAL_BENCHMARK_SUMMARY.csv"

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    splits = sorted(frame["split"].astype(str).unique())
    models = sorted(frame["model"].astype(str).unique())
    width = 0.8 / max(len(models), 1)
    positions = np.arange(len(splits))
    for index, model in enumerate(models):
        subset = frame[frame["model"].astype(str) == model]
        values = [
            subset[subset["split"].astype(str) == split]["mean_f1"].mean()
            for split in splits
        ]
        ax.bar(positions + index * width, values, width=width, label=model)
    ax.set_xticks(positions + 0.4 - width / 2)
    ax.set_xticklabels(splits, fontsize=8)
    ax.set_ylabel("Positive-class F1")
    ax.set_title("Positive-class F1 by model and scaffold partition")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(path)
    plt.close(fig)
    return "generated"


def find_prediction_frame() -> tuple[pd.DataFrame | None, str]:
    """Locate the best available molecule-level out-of-fold prediction table.

    The classical runner writes ``selected_oof_predictions.csv`` into each
    tier directory once the tier completes; the quantum kernel runner writes
    an analogous file. The table is used for the ROC, precision-recall and
    confusion-matrix figures.
    """
    candidates = [
        PACKAGE / "classical" / "tiers" / "tier1_trees" / "selected_oof_predictions.csv",
        PACKAGE / "quantum_kernel" / "quantum_kernel_oof_predictions.csv",
        PACKAGE / "classical" / "classical_oof_predictions.csv",
    ]
    for tier in sorted((PACKAGE / "classical" / "tiers").glob("*")):
        candidates.append(tier / "selected_oof_predictions.csv")
    for path in candidates:
        frame = load_csv(path)
        if frame is not None and not frame.empty:
            return frame, str(path.relative_to(ROOT))
    return None, ""


def figure_roc_curves(path: Path) -> str:
    frame, source = find_prediction_frame()
    if frame is None:
        return "missing: no out-of-fold prediction table available"

    from sklearn.metrics import roc_curve

    label_column = next(
        (column for column in ("y_true", "label") if column in frame.columns), None
    )
    prediction_column = next(
        (column for column in ("p_pred", "probability", "y_score") if column in frame.columns),
        None,
    )
    model_column = next(
        (column for column in ("model", "kernel") if column in frame.columns), None
    )
    if not (label_column and prediction_column and model_column):
        return f"{source} lacks the required columns"

    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    for model in sorted(frame[model_column].astype(str).unique()):
        subset = frame[frame[model_column].astype(str) == model]
        labels = subset[label_column].to_numpy()
        predictions = subset[prediction_column].to_numpy()
        if len(np.unique(labels)) < 2:
            continue
        fpr, tpr, _ = roc_curve(labels, predictions)
        ax.plot(fpr, tpr, linewidth=1.2, label=model)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_title("ROC curves (out-of-fold predictions)")
    ax.legend(fontsize=6, loc="lower right")
    fig.savefig(path)
    plt.close(fig)
    return f"generated from {source}"


def figure_pr_curves(path: Path) -> str:
    frame, source = find_prediction_frame()
    if frame is None:
        return "missing: no out-of-fold prediction table available"

    from sklearn.metrics import precision_recall_curve

    label_column = next(
        (column for column in ("y_true", "label") if column in frame.columns), None
    )
    prediction_column = next(
        (column for column in ("p_pred", "probability", "y_score") if column in frame.columns),
        None,
    )
    model_column = next(
        (column for column in ("model", "kernel") if column in frame.columns), None
    )
    if not (label_column and prediction_column and model_column):
        return f"{source} lacks the required columns"

    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    for model in sorted(frame[model_column].astype(str).unique()):
        subset = frame[frame[model_column].astype(str) == model]
        labels = subset[label_column].to_numpy()
        predictions = subset[prediction_column].to_numpy()
        if len(np.unique(labels)) < 2:
            continue
        precision, recall, _ = precision_recall_curve(labels, predictions)
        ax.plot(recall, precision, linewidth=1.2, label=model)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves (out-of-fold predictions)")
    ax.legend(fontsize=6, loc="lower left")
    fig.savefig(path)
    plt.close(fig)
    return f"generated from {source}"


def figure_confusion_matrices(path: Path) -> str:
    frame, source = find_prediction_frame()
    if frame is None:
        return "missing: no out-of-fold prediction table available"

    label_column = next(
        (column for column in ("y_true", "label") if column in frame.columns), None
    )
    prediction_column = next(
        (column for column in ("p_pred", "probability") if column in frame.columns), None
    )
    model_column = next(
        (column for column in ("model", "kernel") if column in frame.columns), None
    )
    if not (label_column and prediction_column and model_column):
        return f"{source} lacks the required columns"

    from sklearn.metrics import confusion_matrix

    models = sorted(frame[model_column].astype(str).unique())[:6]
    fig, axes = plt.subplots(1, len(models), figsize=(2.3 * len(models), 2.7))
    axes = np.atleast_1d(axes)
    for ax, model in zip(axes, models):
        subset = frame[frame[model_column].astype(str) == model]
        labels = subset[label_column].to_numpy()
        predicted = (subset[prediction_column].to_numpy() >= 0.5).astype(int)
        matrix = confusion_matrix(labels, predicted, labels=[0, 1])
        ax.imshow(matrix, cmap="Blues")
        for row in range(2):
            for column in range(2):
                ax.text(
                    column,
                    row,
                    str(int(matrix[row, column])),
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > matrix.max() / 2 else "black",
                )
        ax.set_title(model, fontsize=8)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    fig.suptitle("Confusion matrices at the fixed 0.50 threshold", fontsize=10)
    fig.savefig(path)
    plt.close(fig)
    return f"generated from {source}"


def figure_learning_curves(path: Path) -> str:
    frame = load_csv(PACKAGE / "classical" / "LEARNING_CURVE_SUMMARY.csv")
    if frame is None or frame.empty:
        return "missing: classical/LEARNING_CURVE_SUMMARY.csv"
    if "status" in frame.columns and (frame["status"].astype(str) == "not_available").all():
        return "the learning-curve summary is a placeholder: the experiment has not run"

    score_column = next(
        (
            column
            for column in ("mean_auroc", "auroc", "mean_f1", "f1")
            if column in frame.columns
        ),
        None,
    )
    if score_column is None:
        return "no metric column in the learning-curve summary"
    if "model" not in frame.columns or "size" not in frame.columns:
        return "the learning-curve summary lacks the model/size columns"

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    grouped = frame.groupby(["model", "size"])[score_column].mean().reset_index()
    for model in sorted(grouped["model"].astype(str).unique()):
        subset = grouped[grouped["model"].astype(str) == model].sort_values("size")
        ax.plot(subset["size"], subset[score_column], marker="o", linewidth=1.3, label=model)
    ax.set_xlabel("Training-set size")
    ax.set_ylabel(score_column.replace("_", " ").upper())
    ax.set_xscale("log", base=2)
    ax.set_title("Learning curves (inner scaffold-grouped cross-validation)")
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)
    return "generated"


def build_perturbation_summary() -> pd.DataFrame | None:
    """Concatenate the four perturbation tables into one summary table."""
    frames = []
    for name in (
        "perturbation_parameter.csv",
        "perturbation_input.csv",
        "perturbation_noise.csv",
        "perturbation_ablation.csv",
    ):
        path = PACKAGE / "perturbation" / name
        frame = load_csv(path)
        if frame is None or frame.empty:
            continue
        frame["source_table"] = name
        frames.append(frame)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def figure_perturbation_sensitivity(path: Path) -> str:
    frame = build_perturbation_summary()
    if frame is None:
        return "missing: perturbation/*.csv"

    # The parameter and input axes both report the mean absolute probability
    # change against the perturbation scale.
    axes = frame[frame["axis"].astype(str).isin(["parameter", "input"])] if "axis" in frame.columns else frame
    if axes.empty or "scale" not in axes.columns:
        return "no parameter/input perturbation rows available"

    value_column = next(
        (
            column
            for column in (
                "mean_absolute_probability_change",
                "mean_absolute_change",
                "value",
            )
            if column in axes.columns
        ),
        None,
    )
    if value_column is None:
        return "the perturbation rows lack a sensitivity column"

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for axis_name in sorted(axes["axis"].astype(str).unique()):
        subset = axes[axes["axis"].astype(str) == axis_name]
        grouped = subset.groupby("scale")[value_column].mean().reset_index().sort_values("scale")
        ax.plot(
            grouped["scale"],
            grouped[value_column],
            marker="o",
            linewidth=1.3,
            label=axis_name,
        )
    ax.set_xlabel("Perturbation scale")
    ax.set_ylabel("Mean absolute probability change")
    ax.set_title("Perturbation sensitivity by axis")
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)
    return "generated"


def figure_noise_robustness(path: Path) -> str:
    noise = load_csv(PACKAGE / "perturbation" / "perturbation_noise.csv")
    if noise is None or noise.empty:
        return "missing: perturbation/perturbation_noise.csv"
    if "probability" not in noise.columns or "auroc" not in noise.columns:
        return "the noise table lacks the probability/auroc columns"

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    for channel in sorted(noise["channel"].astype(str).unique()):
        subset = noise[noise["channel"].astype(str) == channel]
        grouped = subset.groupby("probability")["auroc"].mean().reset_index().sort_values("probability")
        axes[0].plot(
            grouped["probability"], grouped["auroc"], marker="o", linewidth=1.3, label=channel
        )
        grouped_drop = (
            subset.groupby("probability")["auroc_drop"].mean().reset_index().sort_values("probability")
        )
        axes[1].plot(
            grouped_drop["probability"],
            grouped_drop["auroc_drop"],
            marker="o",
            linewidth=1.3,
            label=channel,
        )
    axes[0].set_xlabel("Error probability")
    axes[0].set_ylabel("AUROC")
    axes[0].set_title("AUROC under quantum noise")
    axes[1].set_xlabel("Error probability")
    axes[1].set_ylabel("AUROC drop vs. ideal simulator")
    axes[1].set_title("Noise-induced AUROC degradation")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle("Quantum-noise robustness", fontsize=10)
    fig.savefig(path)
    plt.close(fig)
    return "generated"


def figure_runtime(path: Path) -> str:
    frame = load_csv(PACKAGE / "classical" / "CLASSICAL_BENCHMARK_SUMMARY.csv")
    if frame is None or frame.empty:
        return "missing: classical/CLASSICAL_BENCHMARK_SUMMARY.csv"

    runtime_column = next(
        (column for column in ("mean_fit_seconds", "fit_seconds", "mean_runtime_seconds") if column in frame.columns),
        None,
    )
    if runtime_column is None:
        return "no runtime column in the classical benchmark summary"

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    grouped = frame.groupby("model")[runtime_column].mean().sort_values()
    ax.barh(grouped.index.astype(str), grouped.to_numpy(), color="#4f81bd")
    ax.set_xlabel("Mean fit time per candidate-fold (s)")
    ax.set_title("Training-time comparison")
    fig.savefig(path)
    plt.close(fig)
    return "generated"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only-figures",
        action="store_true",
        help="Regenerate the figures without rewriting the numbered outputs.",
    )
    args = parser.parse_args()

    for name in DIRECTORIES:
        (PACKAGE / name).mkdir(parents=True, exist_ok=True)

    # ---------------- numbered outputs ----------------
    output_status: dict[str, str] = {}

    if not args.only_figures:
        # 01 dataset provenance report
        provenance_source = PACKAGE / "curation" / "DATASET_PROVENANCE_REPORT.md"
        target = PACKAGE / "reports" / "01_dataset_provenance_report.md"
        if provenance_source.is_file():
            target.write_text(
                provenance_source.read_text(encoding="utf-8"), encoding="utf-8"
            )
            output_status["01_dataset_provenance_report"] = "copied from curation/"
        else:
            target.write_text(
                "# Dataset provenance report\n\nNot available: the curation stage "
                "has not been executed.\n",
                encoding="utf-8",
            )
            output_status["01_dataset_provenance_report"] = "not available"

        # 02-07 curation outputs already exist; they are verified and copied.
        curation_sources = {
            "02_data_curation_flow_table": PACKAGE / "curation" / "DATA_CURATION_FLOW.csv",
            "03_data_dictionary": PACKAGE / "curation" / "DATA_DICTIONARY.csv",
            "04_structure_validation_audit": PACKAGE / "curation" / "structure_validation.csv",
            "05_duplicate_and_conflict_audit": PACKAGE / "curation" / "DUPLICATE_AND_CONFLICT_AUDIT.csv",
            "06_label_distribution": PACKAGE / "curation" / "POSITIVE_NEGATIVE_DISTRIBUTION.csv",
        }
        for name, source in curation_sources.items():
            target_path = next(
                path for key, path in NUMBERED_OUTPUTS if key == name
            )
            target = PACKAGE / target_path
            if source.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read_bytes())
                output_status[name] = f"copied from {source.relative_to(ROOT)}"
            else:
                write_frame(target, unavailable_frame(name, f"missing {source.name}"))
                output_status[name] = "not available"

        sorting_manifest = PACKAGE / "curation" / "data_sorting_manifest.json"
        output_status["07_data_sorting_manifest"] = (
            "present" if sorting_manifest.is_file() else "not available"
        )

        # 08-09 split audit
        split_report = PACKAGE / "split_audit" / "SPLIT_AUDIT_REPORT.md"
        target = PACKAGE / "reports" / "08_split_audit_report.md"
        if split_report.is_file():
            target.write_text(split_report.read_text(encoding="utf-8"), encoding="utf-8")
            output_status["08_split_audit_report"] = "copied from split_audit/"
        else:
            target.write_text(
                "# Split audit report\n\nNot available.\n", encoding="utf-8"
            )
            output_status["08_split_audit_report"] = "not available"

        independence = PACKAGE / "split_audit" / "split_pairwise_independence.csv"
        output_status["09_split_pairwise_independence"] = (
            "present" if not is_placeholder(independence) else "not available"
        )

        # 10 classical benchmark summary
        classical_folds = collect_classical_folds()
        classical_summary = PACKAGE / "classical" / "CLASSICAL_BENCHMARK_SUMMARY.csv"
        if classical_folds is not None and not classical_folds.empty:
            best = best_candidate_per_group(classical_folds)
            keep = [
                column
                for column in (
                    "split",
                    "model",
                    "representation",
                    "candidate_index",
                    "parameters",
                    "mean_auroc",
                    "std_auroc",
                    "mean_f1",
                    "std_f1",
                    "mean_macro_f1",
                    "std_macro_f1",
                    "mean_auprc",
                    "std_auprc",
                    "mean_mcc",
                    "std_mcc",
                    "mean_brier_score",
                    "std_brier_score",
                    "mean_log_loss",
                    "std_log_loss",
                    "mean_fit_seconds",
                    "std_fit_seconds",
                    "fold_count",
                )
                if column in best.columns
            ]
            write_frame(classical_summary, best[keep])
            output_status["10_classical_benchmark_summary"] = (
                f"aggregated from {len(classical_folds)} candidate-folds"
            )
        else:
            write_frame(classical_summary, unavailable_frame("classical", "no tier results"))
            output_status["10_classical_benchmark_summary"] = "not available"

        # 11 feature ablation table
        ablation = PACKAGE / "classical" / "FEATURE_ABLATION_TABLE.csv"
        tier4 = PACKAGE / "classical" / "tiers" / "tier4_ablation" / "candidate_summary_partial.csv"
        tier4_folds = PACKAGE / "classical" / "tiers" / "tier4_ablation" / "candidate_fold_metrics.csv"
        if tier4_folds.is_file():
            frame = pd.read_csv(tier4_folds)
            if "auroc" in frame.columns:
                grouped = (
                    frame.groupby(["model", "representation"])["auroc"]
                    .agg(["mean", "std", "count"])
                    .reset_index()
                    .rename(
                        columns={
                            "mean": "mean_auroc",
                            "std": "std_auroc",
                            "count": "n_candidate_folds",
                        }
                    )
                )
            else:
                grouped = frame.groupby(["model", "representation"]).size().reset_index(
                    name="n_candidate_folds"
                )
            write_frame(ablation, grouped)
            output_status["11_feature_representation_ablation"] = (
                f"aggregated from {len(frame)} candidate-folds"
            )
        elif tier4.is_file():
            write_frame(ablation, pd.read_csv(tier4))
            output_status["11_feature_representation_ablation"] = "copied from tier 4"
        else:
            write_frame(ablation, unavailable_frame("feature_ablation", "tier 4 not run"))
            output_status["11_feature_representation_ablation"] = "not available"

        # 12-16 experiment summaries
        simple_sources = {
            "12_quantum_vqc_benchmark_summary": (
                PACKAGE / "quantum_vqc" / "QUANTUM_VQC_SUMMARY.csv",
                PACKAGE / "quantum_vqc" / "refine" / "vqc_refine_summary.csv",
            ),
            "13_quantum_kernel_benchmark_summary": (
                PACKAGE / "quantum_kernel" / "QUANTUM_KERNEL_BENCHMARK.csv",
                PACKAGE / "quantum_kernel" / "quantum_kernel_fold_metrics.csv",
            ),
            "15_ensemble_summary": (
                PACKAGE / "ensembles" / "ENSEMBLE_SUMMARY.csv",
                PACKAGE / "ensembles" / "ensemble_summary.csv",
            ),
            "16_learning_curve_summary": (
                PACKAGE / "classical" / "LEARNING_CURVE_SUMMARY.csv",
                PACKAGE / "learning_curves" / "learning_curve_summary.csv",
            ),
        }
        for name, (target_path, source) in simple_sources.items():
            target = PACKAGE / target_path
            if not is_placeholder(target):
                output_status[name] = "present"
            elif source.is_file() and not is_placeholder(source):
                frame = pd.read_csv(source)
                write_frame(target, frame)
                output_status[name] = f"copied from {source.relative_to(ROOT)}"
            else:
                write_frame(target, unavailable_frame(name, "experiment not run"))
                output_status[name] = "not available"

        # 14 perturbation summary
        perturbation_summary = PACKAGE / "perturbation" / "PERTURBATION_SUMMARY.csv"
        perturbation_frame = build_perturbation_summary()
        if perturbation_frame is not None:
            write_frame(perturbation_summary, perturbation_frame)
            output_status["14_perturbation_summary"] = (
                f"aggregated from {len(perturbation_frame)} perturbation rows"
            )
        else:
            write_frame(
                perturbation_summary, unavailable_frame("perturbation", "experiment not run")
            )
            output_status["14_perturbation_summary"] = "not available"

        # 17 paired statistical comparisons
        comparisons = PACKAGE / "statistics" / "PAIRED_COMPARISONS.csv"
        if not is_placeholder(comparisons):
            output_status["17_paired_statistical_comparisons"] = "present"
        else:
            write_frame(
                comparisons,
                unavailable_frame(
                    "paired_comparisons",
                    "requires the final locked-model evaluation stage",
                ),
            )
            output_status["17_paired_statistical_comparisons"] = "not available"

        # 18 model-selection optimism
        optimism = PACKAGE / "statistics" / "MODEL_SELECTION_OPTIMISM.csv"
        if not is_placeholder(optimism):
            output_status["18_model_selection_optimism"] = "present"
        else:
            write_frame(
                optimism,
                unavailable_frame(
                    "model_selection_optimism",
                    "requires the completed selection sweep",
                ),
            )
            output_status["18_model_selection_optimism"] = "not available"

        # 19 external validation
        external = PACKAGE / "external_validation" / "EXTERNAL_VALIDATION_REPORT.md"
        overlap_summary = (
            PACKAGE / "external_validation" / "EXTERNAL_OVERLAP_SUMMARY.json"
        )
        if external.is_file() and "Not available" not in external.read_text(
            encoding="utf-8"
        ):
            # The audit is complete even though the scoring is deferred. The
            # status distinguishes the two, because "the external set is not
            # independent" is itself a result that must be visible.
            if overlap_summary.is_file():
                output_status["19_external_validation_report"] = (
                    "overlap audit complete; scoring deferred until model "
                    "selection is locked"
                )
            else:
                output_status["19_external_validation_report"] = "present"
        else:
            external.parent.mkdir(parents=True, exist_ok=True)
            external.write_text(
                "# External validation report\n\n"
                "Not available. External scoring is deferred until the model-selection\n"
                "protocol is locked, as required by the pre-registered protocol.\n",
                encoding="utf-8",
            )
            output_status["19_external_validation_report"] = (
                "deferred until model selection is locked"
            )

    # ---------------- figures ----------------
    # The figures are built *after* the numbered outputs so that they read the
    # aggregated summaries rather than the raw fold tables.
    with plt.rc_context(FIGURE_STYLE):
        figure_status: dict[str, str] = {}

        figure_status["figure_01_data_curation_flowchart"] = figure_curation_flowchart(
            PACKAGE / "figures" / "01_data_curation_flowchart.png"
        )
        figure_status["figure_02_class_distribution"] = figure_class_distribution(
            PACKAGE / "figures" / "02_class_distribution.png"
        )
        figure_status["figure_03_scaffold_split_distribution"] = figure_split_distribution(
            PACKAGE / "figures" / "03_scaffold_split_distribution.png"
        )
        figure_status["figure_04_feature_representation_comparison"] = figure_feature_ablation(
            PACKAGE / "figures" / "04_feature_representation_comparison.png"
        )
        figure_status["figure_05_classical_model_comparison"] = figure_model_comparison(
            PACKAGE / "figures" / "05_classical_model_comparison.png",
            "Classical model comparison (inner-CV AUROC)",
            PACKAGE / "classical" / "CLASSICAL_BENCHMARK_SUMMARY.csv",
            "classical",
        )
        figure_status["figure_06_quantum_model_comparison"] = figure_model_comparison(
            PACKAGE / "figures" / "06_quantum_model_comparison.png",
            "Quantum model comparison (kernel-SVM AUROC)",
            PACKAGE / "quantum_kernel" / "QUANTUM_KERNEL_BENCHMARK.csv",
            "quantum_kernel",
        )
        figure_status["figure_07_positive_f1_comparison"] = figure_positive_f1(
            PACKAGE / "figures" / "07_positive_f1_comparison.png"
        )
        figure_status["figure_08_roc_curves"] = figure_roc_curves(
            PACKAGE / "figures" / "08_roc_curves.png"
        )
        figure_status["figure_09_precision_recall_curves"] = figure_pr_curves(
            PACKAGE / "figures" / "09_precision_recall_curves.png"
        )
        figure_status["figure_10_confusion_matrices"] = figure_confusion_matrices(
            PACKAGE / "figures" / "10_confusion_matrices.png"
        )
        figure_status["figure_11_learning_curves"] = figure_learning_curves(
            PACKAGE / "figures" / "11_learning_curves.png"
        )
        figure_status["figure_12_perturbation_sensitivity"] = figure_perturbation_sensitivity(
            PACKAGE / "figures" / "12_perturbation_sensitivity.png"
        )
        figure_status["figure_13_quantum_noise_robustness"] = figure_noise_robustness(
            PACKAGE / "figures" / "13_quantum_noise_robustness.png"
        )
        figure_status["figure_14_runtime_comparison"] = figure_runtime(
            PACKAGE / "figures" / "14_runtime_comparison.png"
        )

    # ---------------- reproducibility manifest ----------------
    inputs: dict[str, str] = {}
    outputs: dict[str, str] = {}
    for path in sorted(PACKAGE.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(PACKAGE).as_posix()
        if relative.startswith("figures/"):
            outputs[relative] = sha256(path)
        elif relative.startswith("manifests/"):
            continue
        else:
            outputs[relative] = sha256(path)

    for relative in (
        "data/processed/herg_karim.csv",
        "data/splits/herg_karim_scaffold.json",
        "configs/classical_benchmark_v2.yaml",
    ):
        path = ROOT / relative
        if path.is_file():
            inputs[relative] = sha256(path)

    feature_arrays = (
        ROOT
        / "results/paper_replication/classical/features/herg_karim/"
        "rdkit_2026091_33d946db18/feature_arrays.npz"
    )
    if feature_arrays.is_file():
        inputs["cached_feature_arrays"] = sha256(feature_arrays)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_root": str(PACKAGE.relative_to(ROOT).as_posix()),
        "software_versions": software_versions(),
        "input_checksums": inputs,
        "output_checksums": outputs,
        "numbered_output_status": output_status,
        "figure_status": figure_status,
        "notes": (
            "A status of 'not available' means the corresponding experiment stage "
            "has not been executed at the time this manifest was written. No "
            "value in this package is estimated, imputed or fabricated."
        ),
    }
    manifest_path = PACKAGE / "manifests" / "REPRODUCIBILITY_MANIFEST.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({"figures": figure_status, "outputs": output_status}, indent=2))
    print(f"\nWrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
