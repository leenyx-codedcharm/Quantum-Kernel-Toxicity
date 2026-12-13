"""Summarize training/validation-only QERE smoke outputs without test metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def _metric_column(frame: pd.DataFrame, metric: str) -> str:
    candidates = (
        f"validation_{metric}_at_0.5",
        f"validation_{metric}_at_0_5",
    )
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    raise KeyError(f"No fixed-threshold validation column found for {metric}")


def _load_metrics(path: Path, family: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "model" not in frame.columns and "name" in frame.columns:
        frame = frame.rename(columns={"name": "model"})
    if "model" not in frame.columns:
        raise ValueError(f"{path}: missing model field")
    frame = frame.copy()
    frame["family"] = family
    frame["candidate"] = frame["model"].astype(str)
    if "representation_projection" in frame.columns:
        frame["candidate"] += " / " + frame["representation_projection"].astype(str)
    elif "projection" in frame.columns:
        frame["candidate"] += " / " + frame["projection"].astype(str)
    elif "representation_projection" not in frame.columns:
        frame["candidate"] += " / " + frame.get(
            "representation_projection", pd.Series([""] * len(frame))
        ).astype(str)
    frame["auroc"] = pd.to_numeric(
        frame[_metric_column(frame, "auroc")], errors="raise"
    )
    frame["positive_f1"] = pd.to_numeric(
        frame[_metric_column(frame, "positive_f1")], errors="raise"
    )
    return frame


def run() -> Path:
    pilot_dir = ROOT / "experiments/qere_herg"
    output_dir = pilot_dir / "reports"
    report_path = output_dir / "QERE_HERG_PILOT_REPORT_FINAL.md"
    figure_path = output_dir / "pilot_validation_comparison_final.png"
    if report_path.exists() or figure_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing QERE report outputs in {output_dir}"
        )
    audit_path = output_dir / "phase_a_audit_final.json"
    classical_path = pilot_dir / "pilot/classical/validation_metrics.csv"
    vqc_path = pilot_dir / "pilot/quantum_vqc/validation_metrics.csv"
    kernel_path = pilot_dir / "pilot/quantum_kernel/validation_metrics.csv"
    for path in (audit_path, classical_path, vqc_path, kernel_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required report input missing: {path}")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    classical = _load_metrics(classical_path, "Classical")
    vqc = _load_metrics(vqc_path, "Trainable VQC")
    kernel = _load_metrics(kernel_path, "Fidelity kernel")
    all_metrics = pd.concat((classical, vqc, kernel), ignore_index=True)
    if not all_metrics[["auroc", "positive_f1"]].notna().all().all():
        raise ValueError("Pilot metric table contains missing AUROC or positive F1")

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(11, 7))
    markers = {
        "Classical": "o",
        "Trainable VQC": "^",
        "Fidelity kernel": "s",
    }
    for family, rows in all_metrics.groupby("family", sort=False):
        axis.scatter(
            rows["auroc"],
            rows["positive_f1"],
            label=family,
            marker=markers[family],
            alpha=0.72,
        )
    axis.set(
        xlabel="Validation AUROC",
        ylabel="Validation positive-class F1 at threshold 0.5",
        title="Locked 64/128 train-validation smoke (descriptive only)",
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.0),
    )
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(figure_path, dpi=160)
    plt.close(figure)

    report_lines = [
        "# QERE-hERG Pilot Report",
        "",
        "## Scope and safeguards",
        "",
        "- This report documents a smoke/timing pilot on the locked "
        "`herg_karim/scaffold_r0` subset: 64 training and 128 validation molecules.",
        "- Test labels, test predictions, and test metrics were not loaded or generated.",
        "- Fingerprints were reused from the legacy cache; no fingerprints were regenerated.",
        "- The split, processed table, existing benchmark outputs, and existing predictions "
        "were not modified.",
        "- These single-seed validation metrics are descriptive only. They are not a "
        "five-split benchmark, do not establish superiority, and were not used to select "
        "a final architecture.",
        "",
        "## Input and feature audit",
        "",
        f"- Processed dataset SHA-256: "
        f"`{audit['input_sha256']['processed_dataset']}`.",
        f"- Frozen split SHA-256: `{audit['input_sha256']['frozen_splits']}`.",
        f"- Existing grouped-CV rows: {audit['current_grouped_cv']['trial_rows']}; "
        f"completed model families: "
        f"{', '.join(audit['current_grouped_cv']['completed_model_families'])}.",
        "- The existing grouped-CV process was left untouched. Its manifest indicates "
        "a stale `running` state; no restart was attempted.",
        "- The pilot feature cache has 14 descriptors from RDKit 2022.09.5. The current "
        "grouped-CV cache has 217 descriptors from RDKit 2026.09.1; results using those "
        "different descriptor schemas must not be pooled as a matched comparison.",
        "",
        "## Pilot models",
        "",
        f"- Classical matched-input models: {len(classical) - 1} fitted model/projection "
        "pairs plus one class-prior control.",
        f"- Trainable PennyLane VQC cases: {len(vqc)}.",
        f"- PennyLane fidelity-kernel cases: {len(kernel)}.",
        "- All classical, VQC, and kernel fits used training labels only. Validation labels "
        "were used to report validation metrics and choose the balanced-accuracy threshold.",
        "- Positive-class F1 is reported at the fixed 0.5 threshold. The registered "
        "project-wide primary metric remains AUROC; this pilot does not amend that protocol.",
        "",
        "## Descriptive validation metric table",
        "",
        "| Family | Candidate | AUROC | Positive F1 (0.5) |",
        "|---|---|---:|---:|",
    ]
    for row in all_metrics.itertuples(index=False):
        report_lines.append(
            f"| {row.family} | {row.candidate} | {row.auroc:.4f} | "
            f"{row.positive_f1:.4f} |"
        )
    report_lines.extend(
        [
            "",
            f"![Descriptive validation metric comparison](pilot_validation_comparison_final.png)",
            "",
            "The figure is a validation-only descriptive view. It must not be interpreted "
            "as a final model ranking or evidence of quantum advantage.",
            "",
            "## Runtime environment and warnings",
            "",
            "- RDKit environment: Python 3.11.9, RDKit 2026.09.1, NumPy 2.4.6, "
            "pandas 3.1.0, scikit-learn 1.9.1, PyYAML 6.0.3; `pip check` passed.",
            "- PennyLane environment: Python 3.11.9, PennyLane 0.45.1, NumPy 2.4.6, "
            "pandas 3.1.1, scikit-learn 1.9.1. No packages were installed or upgraded.",
            "- ANOVA selection emitted expected constant-feature/invalid-F-score "
            "warnings for zero-variance fingerprint bits in the 64-molecule training "
            "sample. No validation or test values were used to resolve them.",
            "- scikit-learn 1.9.1 warned that `SVC(probability=True)` is deprecated "
            "for a future release; it still completed using training-only internal "
            "calibration in this pilot.",
            "- Several MLP fits reached the configured 500-iteration limit without "
            "convergence. Those outputs remain smoke results, not tuned references.",
            "",
            "## Incomplete work and risks",
            "",
            "- The full five-scaffold, full-training grouped-CV candidate matrix is not complete.",
            "- The current new grouped-CV run contains only Logistic Regression and class-prior "
            "candidates on `scaffold_r0`; no definitive best practical classical reference "
            "has been established.",
            "- The QERE pilot uses 64 training molecules, one seed, and two fixed epochs. "
            "It is not a full optimization or robustness study.",
            "- No quantum architecture was selected from validation or historical test results.",
            "- No test-set evaluation was run; therefore no test confidence intervals or "
            "statistical comparisons are available.",
            "- xTB coverage and external validation were outside this smoke stage.",
            "- Runtime and fixed-configuration details are recorded in the accompanying "
            "`phase_a_audit_final.json` and pilot run manifests.",
            "",
            "## Next research steps",
            "",
            "1. Confirm the full classical grouped-CV process status and complete its "
            "training-only five-fold runs without overwriting existing result files.",
            "2. Estimate and authorize runtime for multi-seed QERE training on all five "
            "frozen scaffold splits.",
            "3. Pre-register model families, candidate budgets, matched input definitions, "
            "and any F1-primary amendment before using the held-out test partition.",
            "4. Create an immutable model/threshold selection lock before test prediction "
            "or test-label access.",
            "",
        ]
    )
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Report: {report_path}")
    print(f"Figure: {figure_path}")
    print(
        f"Rows: classical={len(classical)}, vqc={len(vqc)}, "
        f"kernel={len(kernel)}; no test labels were read"
    )
    return report_path


if __name__ == "__main__":
    run()
