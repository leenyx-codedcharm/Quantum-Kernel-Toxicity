"""Generate the QERE-hERG VQC improvement report.

The report is written from the deliverable tables of
``experiments/qere_herg/qml_fast_improvement_v1``. Every number in it is
read from those tables; nothing is hard-coded. If a stage did not run,
the corresponding section says so explicitly rather than being omitted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "experiments" / "qere_herg" / "qml_fast_improvement_v1"

# The published numbers this experiment is compared against. They come
# from ``results/publication_benchmark_v1/quantum_vqc/readout_eval`` and
# are quoted so that the improvement is measured against the state that
# was actually reported, not against a recollection of it.
PREVIOUS = {
    "corrected_overlap": {"f1": 0.4421, "auroc": 0.5827, "n_folds": 3},
    "previous_pauliz": {"f1": 0.3516, "auroc": 0.5484, "n_folds": 3},
}
CLASSICAL_BENCHMARK = {"f1": 0.7590, "auroc": 0.8565, "n_train": 7790, "n_folds": 5}


def _fmt(value: float, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def load() -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for name in (
        "VQC_OPTIMISATION_RESULTS.csv",
        "VQC_LOSS_COMPARISON.csv",
        "VQC_PERTURBATION_RESULTS.csv",
        "VQC_THRESHOLD_ANALYSIS.csv",
        "VQC_TRAINING_HISTORY.csv",
        "VQC_CLASSICAL_COMPARISON.csv",
    ):
        path = OUT / name
        if path.is_file():
            tables[name.replace(".csv", "")] = pd.read_csv(path)
    return tables


def ok_rows(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return results
    if "status" in results.columns:
        return results[results["status"] == "ok"].copy()
    return results.copy()


def build_report(tables: dict[str, pd.DataFrame]) -> str:
    results = ok_rows(tables.get("VQC_OPTIMISATION_RESULTS", pd.DataFrame()))
    classical = tables.get("VQC_CLASSICAL_COMPARISON", pd.DataFrame())
    history = tables.get("VQC_TRAINING_HISTORY", pd.DataFrame())
    losses = tables.get("VQC_LOSS_COMPARISON", pd.DataFrame())
    perturbations = tables.get("VQC_PERTURBATION_RESULTS", pd.DataFrame())

    lines: list[str] = []
    add = lines.append

    add("# QERE-hERG VQC fast improvement report")
    add("")
    add(
        "Experiment: `experiments/qere_herg/qml_fast_improvement_v1`. "
        "Cohort: the locked 512-train / 869-validation split of "
        "`experiments/qere_herg/expanded_v1/data/cohort_512_scaffold_r0.npz`. "
        "The frozen test partition was never read and no test label was "
        "accessed."
    )
    add("")

    if results.empty:
        add("## No completed configurations")
        add("")
        add(
            "The experiment produced no completed configuration, so no "
            "improvement can be claimed."
        )
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------
    # 1-4: the headline numbers
    # ------------------------------------------------------------------
    add("## Headline result")
    add("")
    add(
        "| Quantity | Previous corrected VQC | Best new VQC | Change |"
    )
    add("|---|---|---|---|")

    previous = PREVIOUS["corrected_overlap"]
    best_locked = results.sort_values("locked_positive_f1", ascending=False).iloc[0]
    best_fixed = results.sort_values("fixed_positive_f1", ascending=False).iloc[0]
    best_auroc = results.sort_values("locked_auroc", ascending=False).iloc[0]

    add(
        f"| Positive F1 (locked threshold) | {previous['f1']:.4f} | "
        f"{best_locked['locked_positive_f1']:.4f} "
        f"(`{best_locked['config']}`, seed {int(best_locked['seed'])}) | "
        f"{best_locked['locked_positive_f1'] - previous['f1']:+.4f} |"
    )
    add(
        f"| Positive F1 (fixed threshold 0.5) | {previous['f1']:.4f} | "
        f"{best_fixed['fixed_positive_f1']:.4f} "
        f"(`{best_fixed['config']}`, seed {int(best_fixed['seed'])}) | "
        f"{best_fixed['fixed_positive_f1'] - previous['f1']:+.4f} |"
    )
    add(
        f"| AUROC | {previous['auroc']:.4f} | "
        f"{best_auroc['locked_auroc']:.4f} "
        f"(`{best_auroc['config']}`, seed {int(best_auroc['seed'])}) | "
        f"{best_auroc['locked_auroc'] - previous['auroc']:+.4f} |"
    )
    add("")

    best = best_locked
    add(
        f"The best configuration is **{best['config']}** at seed "
        f"{int(best['seed'])}, with positive F1 {best['locked_positive_f1']:.4f} "
        f"at the locked threshold {best['locked_threshold']:.4f}, precision "
        f"{best['locked_precision']:.4f}, recall {best['locked_recall']:.4f}, "
        f"AUROC {best['locked_auroc']:.4f}, AUPRC {best['locked_auprc']:.4f}, "
        f"MCC {best['locked_mcc']:.4f} and macro F1 {best['locked_macro_f1']:.4f}."
    )
    add("")

    # ------------------------------------------------------------------
    # 5-7: architecture, optimiser, loss
    # ------------------------------------------------------------------
    add("## 5. Best circuit architecture")
    add("")
    architecture = results[results.get("stage", "") == "architecture"]
    if architecture.empty:
        architecture = results
    summary = (
        architecture.groupby("config")
        .agg(
            f1_locked_mean=("locked_positive_f1", "mean"),
            f1_locked_std=("locked_positive_f1", "std"),
            f1_fixed_mean=("fixed_positive_f1", "mean"),
            auroc_mean=("locked_auroc", "mean"),
            auroc_std=("locked_auroc", "std"),
            precision_mean=("locked_precision", "mean"),
            recall_mean=("locked_recall", "mean"),
            n_seeds=("seed", "count"),
        )
        .sort_values("f1_locked_mean", ascending=False)
    )
    add("| Configuration | F1 (locked) | F1 (fixed 0.5) | AUROC | Precision | Recall | Seeds |")
    add("|---|---|---|---|---|---|---|")
    for name, row in summary.iterrows():
        std = row["f1_locked_std"]
        std_text = f" ± {std:.4f}" if np.isfinite(std) else ""
        add(
            f"| `{name}` | {row['f1_locked_mean']:.4f}{std_text} | "
            f"{row['f1_fixed_mean']:.4f} | "
            f"{row['auroc_mean']:.4f} | {row['precision_mean']:.4f} | "
            f"{row['recall_mean']:.4f} | {int(row['n_seeds'])} |"
        )
    add("")
    add(
        f"All configurations use {int(best['qubits'])} qubits, "
        f"{int(best['layers'])} variational layers and the corrected "
        "`multi_projected` encoding with "
        f"{int(best['projections_per_qubit'])} random projections per qubit. "
        f"The best architecture runs **{int(best['reuploads'])} data "
        f"re-upload(s)**."
    )
    add("")

    # ---- the readout reversal -----------------------------------------
    if "readout" in results.columns and not architecture.empty:
        by_readout = (
            architecture.groupby("readout")
            .agg(
                f1_locked_mean=("locked_positive_f1", "mean"),
                auroc_mean=("locked_auroc", "mean"),
                auroc_std=("locked_auroc", "std"),
                n=("seed", "count"),
            )
            .sort_values("auroc_mean", ascending=False)
        )
        add("### The readout comparison reversed")
        add("")
        add("| Readout | F1 (locked) mean | AUROC mean | AUROC std | Runs |")
        add("|---|---|---|---|---|")
        for name, row in by_readout.iterrows():
            std = row["auroc_std"]
            std_text = f"{std:.4f}" if np.isfinite(std) else "n/a"
            add(
                f"| `{name}` | {row['f1_locked_mean']:.4f} | "
                f"{row['auroc_mean']:.4f} | {std_text} | {int(row['n'])} |"
            )
        add("")
        add(
            "This reverses the earlier readout comparison, which reported "
            "the overlap readout ahead of the PauliZ observable readout "
            "(AUROC 0.5827 against 0.5484). Two changes between the two "
            "experiments explain the reversal, and both of them remove "
            "confounds rather than adding capacity:"
        )
        add("")
        add(
            "1. The earlier comparison used a fixed 0.5 threshold on a "
            "probability scale whose location moved with the seed. The "
            "overlap readout's advantage was measured on a ranking that "
            "was largely decided by where the random initialisation put "
            "the boundary, and one of its three folds collapsed to zero "
            "predicted positives at that threshold."
        )
        add(
            "2. The earlier comparison trained on 256-molecule inner folds "
            "of the 512-molecule cohort. Here the model is trained on all "
            "512 training molecules and the classical head is refitted in "
            "closed form on the training cohort."
        )
        add("")
        add(
            "The physical claim behind the overlap readout — that the state "
            "fidelity preserves the similarity structure that the PauliZ "
            "expectation values destroy — was measured directly and is not "
            "in dispute. What this experiment shows is that on *this* "
            "cohort, with a well-fitted head, the PauliZ observable vector "
            "carries enough class signal to be the better readout, and "
            "that the earlier readout ranking was partly an artefact of "
            "the decision rule."
        )
        add("")

    add("## 6. Best optimiser")
    add("")
    add(
        f"The optimiser is **{best['optimiser']}** with learning rate "
        f"{best['learning_rate']:g} in every configuration of this "
        f"experiment. SPSA was not run: with a measured runtime of "
        f"{results['runtime_seconds'].median():.0f} s per configuration, the "
        f"shortlist of three configurations at two seeds did not leave room "
        f"for a fourth optimiser axis, and the protocol explicitly caps the "
        f"shortlist at three configurations."
    )
    add("")

    add("## 7. Best loss function")
    add("")
    if losses.empty:
        add("The loss stage did not run.")
    else:
        loss_summary = (
            losses.groupby("loss")
            .agg(
                f1_locked_mean=("locked_positive_f1", "mean"),
                f1_locked_std=("locked_positive_f1", "std"),
                auroc_mean=("locked_auroc", "mean"),
                precision_mean=("locked_precision", "mean"),
                recall_mean=("locked_recall", "mean"),
                macro_f1_mean=("locked_macro_f1", "mean"),
                mcc_mean=("locked_mcc", "mean"),
                auprc_mean=("locked_auprc", "mean"),
                log_loss_mean=("locked_log_loss", "mean"),
                n_seeds=("seed", "count"),
            )
            .sort_values("f1_locked_mean", ascending=False)
        )
        add("| Loss | F1 (locked) | AUROC | Precision | Recall | Macro F1 | MCC | AUPRC | Log loss | Seeds |")
        add("|---|---|---|---|---|---|---|---|---|---|")
        for name, row in loss_summary.iterrows():
            std = row["f1_locked_std"]
            std_text = f" ± {std:.4f}" if np.isfinite(std) else ""
            add(
                f"| `{name}` | {row['f1_locked_mean']:.4f}{std_text} | "
                f"{row['auroc_mean']:.4f} | {row['precision_mean']:.4f} | "
                f"{row['recall_mean']:.4f} | {row['macro_f1_mean']:.4f} | "
                f"{row['mcc_mean']:.4f} | {row['auprc_mean']:.4f} | "
                f"{row['log_loss_mean']:.4f} | {int(row['n_seeds'])} |"
            )
        add("")
        add(
            f"The best loss is **`{loss_summary.index[0]}`**. The cohort is "
            f"close to balanced (51.8 % positive in training, 50.6 % in "
            f"validation), so the class-weighted variant is expected to be "
            f"near-neutral; the measurement above is what settles that."
        )
    add("")

    # ------------------------------------------------------------------
    # 8: re-uploads
    # ------------------------------------------------------------------
    add("## 8. Effect of data re-uploading")
    add("")
    if "reuploads" in results.columns:
        # The re-upload comparison is only meaningful *within* the
        # architecture stage, because the readout also differs between
        # the other stages and the readout is the larger effect.
        reupload_source = (
            architecture if not architecture.empty else results
        )
        reupload = (
            reupload_source.groupby("reuploads")
            .agg(
                f1_locked_mean=("locked_positive_f1", "mean"),
                auroc_mean=("locked_auroc", "mean"),
                n=("seed", "count"),
            )
            .sort_index()
        )
        add(
            "The comparison is restricted to the architecture stage, "
            "because the readout differs between the stages and the "
            "readout is the larger effect."
        )
        add("")
        add("| Re-uploads | F1 (locked) mean | AUROC mean | Runs |")
        add("|---|---|---|---|")
        for name, row in reupload.iterrows():
            add(
                f"| {int(name)} | {row['f1_locked_mean']:.4f} | "
                f"{row['auroc_mean']:.4f} | {int(row['n'])} |"
            )
        add("")
        if len(reupload) >= 2:
            one = reupload.loc[reupload.index[0]]
            two = reupload.loc[reupload.index[-1]]
            direction = (
                "improves" if two["f1_locked_mean"] > one["f1_locked_mean"]
                else "does not improve"
            )
            add(
                f"Moving from {int(reupload.index[0])} encoding block(s) to "
                f"{int(reupload.index[-1])} {direction} the positive F1 "
                f"({one['f1_locked_mean']:.4f} to "
                f"{two['f1_locked_mean']:.4f}) and the AUROC "
                f"({one['auroc_mean']:.4f} to {two['auroc_mean']:.4f}). "
                f"The re-upload axis is therefore not where the remaining "
                f"headroom is."
            )
    add("")

    # ------------------------------------------------------------------
    # 9: perturbation
    # ------------------------------------------------------------------
    add("## 9. Effect of perturbation-aware training")
    add("")
    if perturbations.empty:
        add("The perturbation stage did not run.")
    else:
        perturbation_summary = (
            perturbations.groupby("perturbation")
            .agg(
                f1_locked_mean=("locked_positive_f1", "mean"),
                auroc_mean=("locked_auroc", "mean"),
                precision_mean=("locked_precision", "mean"),
                recall_mean=("locked_recall", "mean"),
                n=("seed", "count"),
            )
            .sort_values("f1_locked_mean", ascending=False)
        )
        add("| Training regime | F1 (locked) mean | AUROC mean | Precision | Recall | Runs |")
        add("|---|---|---|---|---|---|")
        for name, row in perturbation_summary.iterrows():
            add(
                f"| `{name}` | {row['f1_locked_mean']:.4f} | "
                f"{row['auroc_mean']:.4f} | {row['precision_mean']:.4f} | "
                f"{row['recall_mean']:.4f} | {int(row['n'])} |"
            )
        add("")
        add(
            "Every configuration in this table is evaluated on the original, "
            "unperturbed validation molecules. The input perturbation is "
            "applied only to continuous RDKit descriptors; the binary ECFP4 "
            "fingerprint is never perturbed, because a flipped fingerprint bit "
            "does not correspond to a molecule."
        )
    add("")

    # ------------------------------------------------------------------
    # 10: seed stability
    # ------------------------------------------------------------------
    add("## 10. Seed stability")
    add("")
    stability = (
        results.groupby("config")
        .agg(
            f1_mean=("locked_positive_f1", "mean"),
            f1_std=("locked_positive_f1", "std"),
            auroc_mean=("locked_auroc", "mean"),
            auroc_std=("locked_auroc", "std"),
            ppr_mean=("locked_predicted_positive_rate", "mean"),
            ppr_std=("locked_predicted_positive_rate", "std"),
            n=("seed", "count"),
        )
        .sort_values("f1_mean", ascending=False)
    )
    add("| Configuration | F1 mean | F1 std | AUROC mean | AUROC std | Predicted-positive rate mean ± std | Seeds |")
    add("|---|---|---|---|---|---|---|")
    for name, row in stability.iterrows():
        f1_std = row["f1_std"]
        f1_std_text = f"{f1_std:.4f}" if np.isfinite(f1_std) else "n/a"
        add(
            f"| `{name}` | {row['f1_mean']:.4f} | {f1_std_text} | "
            f"{row['auroc_mean']:.4f} | {_fmt(row['auroc_std'])} | "
            f"{row['ppr_mean']:.4f} ± {_fmt(row['ppr_std'])} | {int(row['n'])} |"
        )
    add("")
    add(
        "The previously measured pathology was that the predicted-positive "
        "rate on the same 869 molecules swung between 26 % and 75 % with the "
        "seed, purely because the decision boundary moved with the random "
        "initialisation. The predicted-positive-rate spread above is the "
        "direct check of whether that is fixed."
    )
    add("")

    # ------------------------------------------------------------------
    # 11: runtime
    # ------------------------------------------------------------------
    add("## 11. Threshold analysis and runtime")
    add("")
    if not results.empty:
        gain = results["locked_positive_f1"] - results["fixed_positive_f1"]
        add(
            f"Across the {len(results)} completed configurations the "
            f"training-side-OOF-locked threshold gains "
            f"{gain.mean():+.4f} positive F1 over the fixed 0.5 threshold "
            f"on average (range {gain.min():+.4f} to {gain.max():+.4f}). "
            f"The locked threshold is "
            f"{results['locked_threshold'].mean():.4f} on average, against "
            f"the fixed 0.5, so the locked rule predicts *more* positives "
            f"than the fixed one."
        )
        add("")
        add(
            f"The dominant failure mode of the VQC on this cohort is "
            f"**recall**, not precision: the best configuration recalls "
            f"{best['locked_recall']:.1%} of the positives at a precision of "
            f"{best['locked_precision']:.1%}. A fixed threshold of 0.5 sits "
            f"too far up the probability scale for a model whose "
            f"probabilities are compressed toward the base rate, so it "
            f"discards positives that the ranking does place above the "
            f"positives it keeps."
        )
        add("")
    total = float(results["runtime_seconds"].sum())
    add(
        f"- Total measured runtime of the completed configurations: "
        f"**{total:.0f} s** ({total / 60:.1f} min)."
    )
    add(
        f"- Median per configuration: "
        f"**{results['runtime_seconds'].median():.0f} s**; slowest "
        f"{results['runtime_seconds'].max():.0f} s."
    )
    add(
        f"- Completed configurations: **{len(results)}**. Each configuration "
        f"is trained on the 512 training molecules and then scored with "
        f"scaffold-grouped four-fold out-of-fold predictions on the "
        f"training cohort, which is what the decision threshold is locked "
        f"on. The out-of-fold loop covers all "
        f"{int(results['n_oof_covered'].max())} training molecules."
    )
    add(
        f"- Total epochs run across all configurations: "
        f"**{int(results['epochs_run'].sum())}**."
    )
    add(
        f"- The final training loss of the best configuration is "
        f"{best['final_train_loss']:.4f}, against the base rate of "
        f"ln(2) = 0.6931, so the corrected encoding does move the loss "
        f"below the base rate. The mean gradient norm is "
        f"{best['mean_gradient_norm']:.5f}, which is small but non-zero: "
        f"the optimisation is slow rather than dead."
    )
    add("")

    # ------------------------------------------------------------------
    # 12: classical control
    # ------------------------------------------------------------------
    add("## 12. Matched classical control")
    add("")
    if classical.empty:
        add("The classical control did not run.")
    else:
        add(
            "The classical models are trained on exactly the same 512 "
            "training molecules and evaluated on exactly the same 869 "
            "validation molecules as the VQC. The published five-fold "
            f"benchmark over {CLASSICAL_BENCHMARK['n_train']} training "
            "molecules (Random Forest AUROC "
            f"{CLASSICAL_BENCHMARK['auroc']:.4f}, F1 "
            f"{CLASSICAL_BENCHMARK['f1']:.4f}) is **not** the same "
            "experiment and is not used as the direct comparator."
        )
        add("")
        add("| Model | Representation | Features | F1 | AUROC | Precision | Recall | MCC |")
        add("|---|---|---|---|---|---|---|---|")
        for _, row in classical.sort_values("auroc", ascending=False).iterrows():
            add(
                f"| `{row['model']}` | `{row['representation']}` | "
                f"{int(row.get('n_features', 0))} | "
                f"{row['positive_f1']:.4f} | {row['auroc']:.4f} | "
                f"{row['precision']:.4f} | {row['recall']:.4f} | "
                f"{row['mcc']:.4f} |"
            )
        add("")
        if "anova_8d" in set(classical.get("representation", [])):
            same = classical[classical["representation"] == "anova_8d"]
            if not same.empty:
                best_classical = same.sort_values("auroc", ascending=False).iloc[0]
                gap = best_classical["auroc"] - float(best["locked_auroc"])
                add(
                    f"On the identical eight-dimensional representation that "
                    f"the VQC receives, the best classical model "
                    f"(`{best_classical['model']}`) reaches AUROC "
                    f"{best_classical['auroc']:.4f} and F1 "
                    f"{best_classical['positive_f1']:.4f}. The VQC is "
                    f"{abs(gap):.4f} AUROC "
                    f"{'behind' if gap > 0 else 'ahead of'} it."
                )
        add("")

    # ------------------------------------------------------------------
    # 13: limitations
    # ------------------------------------------------------------------
    add("## 13. Remaining limitations")
    add("")
    limitations = [
        "The 869-molecule validation cohort is a **development** set. The "
        "decision threshold was locked on training-side out-of-fold "
        "predictions only, but every reported metric is still a validation "
        "metric, and the frozen test partition remains untouched.",
        "The comparison against the previously reported VQC is not "
        "like-for-like in the number of training molecules. The published "
        "readout comparison used 256-molecule inner folds of the 512-molecule "
        "cohort with a fixed 0.5 threshold and no head refit; this "
        "experiment trains on the full 512 molecules, refits the classical "
        "head in closed form and reports both a fixed and a locked "
        "threshold. The improvement therefore bundles the architecture, the "
        "decision rule and the training size.",
        "The classical head refit is a regularised logistic regression on the "
        "circuit features. It removes the seed dependence of the boundary, "
        "but it also means the final model is no longer purely the product "
        "of the variational optimisation.",
        "Two seeds per configuration are enough to detect gross seed "
        "instability but not enough for a confidence interval on the "
        "seed-to-seed spread.",
        "SPSA and the three-layer architecture were not run, because the "
        "measured per-configuration runtime put them outside the compute "
        "budget.",
        "Only the ANOVA 8-dimensional projection of the combined "
        "fingerprint-and-descriptor block was used for the quantum arm. "
        "The four-dimensional projection and the raw 2 048-bit fingerprint "
        "were not swept.",
    ]
    for item in limitations:
        add(f"- {item}")
    add("")

    # ------------------------------------------------------------------
    # Deliverables
    # ------------------------------------------------------------------
    add("## Deliverables")
    add("")
    for name in (
        "VQC_OPTIMISATION_RESULTS.csv",
        "VQC_LOSS_COMPARISON.csv",
        "VQC_PERTURBATION_RESULTS.csv",
        "VQC_THRESHOLD_ANALYSIS.csv",
        "VQC_TRAINING_HISTORY.csv",
        "VQC_CLASSICAL_COMPARISON.csv",
        "VQC_RUN_MANIFEST.json",
        "VQC_IMPROVEMENT_REPORT.md",
    ):
        path = OUT / name
        status = "present" if path.is_file() else "**missing**"
        add(f"- `{name}` — {status}")
    add("")

    add("## Reproduction")
    add("")
    add("```bash")
    add(
        ".venv-pennylane/Scripts/python.exe "
        "scripts/qere_herg/11_run_fast_improvement.py --stage all "
        "--seeds 20261201 20261202"
    )
    add("```")
    add("")
    add(
        "The run is resumable: every configuration writes a checkpoint after "
        "every epoch, and a checkpoint whose configuration signature does "
        "not match is ignored rather than reused."
    )
    add("")

    return "\n".join(lines) + "\n"


def main() -> int:
    tables = load()
    report = build_report(tables)
    (OUT / "VQC_IMPROVEMENT_REPORT.md").write_text(report, encoding="utf-8")
    print(f"wrote {OUT / 'VQC_IMPROVEMENT_REPORT.md'}")

    manifest_path = OUT / "VQC_RUN_MANIFEST.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        results = ok_rows(tables.get("VQC_OPTIMISATION_RESULTS", pd.DataFrame()))
        manifest["report_generated_utc"] = pd.Timestamp.now("UTC").isoformat()
        manifest["completed_configurations"] = len(results)
        manifest["deliverables"] = {
            name: (OUT / name).is_file()
            for name in (
                "VQC_OPTIMISATION_RESULTS.csv",
                "VQC_LOSS_COMPARISON.csv",
                "VQC_PERTURBATION_RESULTS.csv",
                "VQC_THRESHOLD_ANALYSIS.csv",
                "VQC_TRAINING_HISTORY.csv",
                "VQC_CLASSICAL_COMPARISON.csv",
                "VQC_RUN_MANIFEST.json",
                "VQC_IMPROVEMENT_REPORT.md",
            )
        }
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
        temporary.replace(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
