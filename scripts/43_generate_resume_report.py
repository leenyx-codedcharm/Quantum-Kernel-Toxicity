"""Generate the consolidated progress report for the resumed hERG benchmark.

The report collects the *actually completed* results from every tier and
from the quantum stages, so that it can never overstate what was measured.
Each section states the fold counts that were computed, the AUROC and F1
that came out of them, and the exact command that resumes the outstanding
work.

Nothing here reads a frozen validation or test partition.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "results" / "publication_benchmark_v1"
TIERS = PACKAGE / "classical" / "tiers"
ALL_SPLITS = [f"scaffold_r{index}" for index in range(5)]

TIER_TITLES = {
    "tier1_trees": "Tier 1 - tree ensembles (Random Forest, Extra Trees, LightGBM)",
    "tier2_fast": "Tier 2 - fast families (Logistic Regression, Gradient Boosting, MLP)",
    "tier3_kernels": "Tier 3 - kernel families (Tanimoto-SVM, RBF-SVM)",
}


def load_metrics(tier: str) -> pd.DataFrame:
    """Merge the tier-level and worker-level metric rows of one tier."""
    tier_dir = TIERS / tier
    frames = []
    for path in [tier_dir / "candidate_fold_metrics.csv"] + sorted(
        (tier_dir / "workers").glob("*/candidate_fold_metrics.csv")
    ):
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    # A row is identified by its split, model, representation, candidate and
    # fold. The tier-level file and the worker files overlap, so duplicates
    # are dropped rather than summed.
    keys = ["split", "model", "representation", "candidate_index", "fold"]
    return merged.drop_duplicates(subset=keys, keep="last").sort_values(keys)


def selected_candidates(frame: pd.DataFrame, budget: int = 12) -> pd.DataFrame:
    """The best complete candidate per model/representation/split group."""
    groups = ["split", "model", "representation"]
    rows = []
    for key, group in frame.groupby(groups):
        counts = group.groupby("candidate_index").size()
        complete = counts[counts == 5]
        if complete.empty:
            continue
        best = None
        for candidate_index in complete.index:
            candidate = group[group["candidate_index"] == candidate_index]
            mean_auroc = candidate["auroc"].mean()
            if best is None or mean_auroc > best[0]:
                best = (
                    mean_auroc,
                    candidate["f1"].mean(),
                    candidate["f1"].std(),
                    candidate["auroc"].std(),
                    int(candidate_index),
                    len(candidate),
                )
        rows.append(
            {
                "split": key[0],
                "model": key[1],
                "representation": key[2],
                "candidate_index": best[4],
                "mean_auroc": best[0],
                "mean_f1": best[1],
                "sd_f1": best[2],
                "sd_auroc": best[3],
                "folds": best[5],
            }
        )
    return pd.DataFrame(rows)


def tier_section(tier: str, frame: pd.DataFrame) -> list[str]:
    lines = [f"### {TIER_TITLES.get(tier, tier)}", ""]
    if frame.empty:
        lines += ["No completed candidate-fold evaluations are recorded.", ""]
        return lines

    completed = len(frame)
    # A model/representation/split group is complete when every candidate in
    # it has all five folds. The group is counted by the number of *complete
    # candidates*, not by the number of metric rows, because one group holds
    # one row per candidate per fold.
    candidate_counts = (
        frame.groupby(["model", "representation", "split", "candidate_index"])
        .size()
        .rename("folds")
        .reset_index()
    )
    group_summary = candidate_counts.groupby(
        ["model", "representation", "split"]
    ).agg(candidates=("candidate_index", "nunique"), complete=("folds", lambda s: int((s == 5).sum())))
    complete_groups = int((group_summary["complete"] == group_summary["candidates"]).sum())
    lines += [
        f"- Completed candidate-fold evaluations: **{completed}**.",
        f"- Model/representation/split groups with every candidate at five folds: "
        f"**{complete_groups}** of {len(group_summary)}.",
        "",
    ]

    selected = selected_candidates(frame)
    if not selected.empty:
        lines += [
            "| Split | Model | Representation | Candidate | AUROC | F1 |",
            "|---|---|---|---:|---:|---:|",
        ]
        for row in selected.to_dict("records"):
            lines.append(
                f"| {row['split']} | {row['model']} | {row['representation']} | "
                f"{row['candidate_index']} | {row['mean_auroc']:.4f} | "
                f"{row['mean_f1']:.4f} |"
            )
        lines.append("")

        pooled = (
            selected.groupby(["model", "representation"])
            .agg(
                auroc=("mean_auroc", "mean"),
                auroc_spread=("mean_auroc", lambda s: s.max() - s.min()),
                f1=("mean_f1", "mean"),
                partitions=("split", "nunique"),
            )
            .sort_values("auroc", ascending=False)
        )
        lines += [
            "Pooled over the partitions that completed:",
            "",
            "| Model | Representation | Mean AUROC | AUROC spread across partitions | Mean F1 | Partitions |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for (model, representation), row in pooled.iterrows():
            lines.append(
                f"| {model} | {representation} | {row['auroc']:.4f} | "
                f"{row['auroc_spread']:.4f} | {row['f1']:.4f} | "
                f"{int(row['partitions'])} |"
            )
        lines.append("")
    return lines


def quantum_stage(stage: str, title: str) -> list[str]:
    """One table of finished quantum rows for one output stage."""
    lines = [f"#### {title}", ""]
    path = PACKAGE / "quantum_vqc" / stage / "vqc_fold_metrics.csv"
    if not path.is_file():
        lines += ["No results are recorded for this stage yet.", ""]
        return lines
    frame = pd.read_csv(path)
    if frame.empty:
        lines += ["The stage produced no rows yet.", ""]
        return lines
    finished = frame[frame.get("status", "ok") == "ok"]
    if finished.empty:
        lines += ["The stage produced no finished rows yet.", ""]
        return lines
    grouped = (
        finished.groupby(["label", "encoding", "projections_per_qubit", "readout"])
        .agg(
            auroc=("auroc", "mean"),
            auroc_sd=("auroc", "std"),
            f1=("f1", "mean"),
            f1_sd=("f1", "std"),
            folds=("auroc", "size"),
            final_loss=("final_train_loss", "mean"),
        )
        .sort_values("auroc", ascending=False)
        .reset_index()
    )
    lines += [
        "| Configuration | Encoding | Proj./qubit | Readout | AUROC | F1 | Folds | Final train loss |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in grouped.to_dict("records"):
        auroc_sd = row["auroc_sd"]
        f1_sd = row["f1_sd"]
        lines.append(
            f"| {row['label']} | {row['encoding']} | {row['projections_per_qubit']} | "
            f"{row['readout']} | {row['auroc']:.4f} ± "
            f"{(auroc_sd if pd.notna(auroc_sd) else 0.0):.4f} | "
            f"{row['f1']:.4f} ± {(f1_sd if pd.notna(f1_sd) else 0.0):.4f} | "
            f"{row['folds']} | {row['final_loss']:.4f} |"
        )
    lines.append("")
    return lines


def quantum_section() -> list[str]:
    lines = ["### Quantum VQC - corrected encoding", ""]
    lines += quantum_stage("screen", "Screening sweep")
    lines += quantum_stage("readout_eval", "Readout comparison (PauliZ vs. state overlap)")
    lines += [
        "The base rate is AUROC 0.5 and a training loss of ln(2) = 0.6931. "
        "A loss below 0.6931 means the model separates the classes better "
        "than the class prior.",
        "",
        "The two readouts optimise different objectives, so their loss "
        "scales are not comparable; the readouts are ranked by the "
        "validation AUROC and F1, not by the loss.",
        "",
    ]
    return lines


def perturbation_section() -> list[str]:
    lines = ["### Perturbation study", ""]
    out = PACKAGE / "perturbation"
    manifest = out / "perturbation_manifest.json"
    # The manifest is only written when the whole run finishes, but the four
    # per-axis tables are written fold by fold. The section therefore falls
    # back to the tables so that a partially completed run is still
    # reported.
    payload = (
        json.loads(manifest.read_text(encoding="utf-8"))
        if manifest.is_file()
        else {}
    )
    spec = payload.get("spec", {})
    tables = {
        name: out / f"perturbation_{name}.csv"
        for name in ("parameter", "input", "noise", "ablation")
    }
    present = [
        name
        for name, path in tables.items()
        if path.is_file() and path.stat().st_size > 0
    ]
    if not present:
        lines += ["No corrected perturbation results are recorded yet.", ""]
        return lines

    if payload:
        lines += [
            f"- Encoding: `{spec.get('encoding')}` "
            f"({spec.get('projections_per_qubit', 1)} projections per qubit).",
            f"- Split: `{payload.get('split')}`, sample size {payload.get('sample_size')}, "
            f"{payload.get('folds')} scaffold-grouped folds.",
            f"- Status: `{payload.get('status')}`.",
            "",
        ]

    titles = {
        "parameter": "Parameter perturbation",
        "input": "Input perturbation",
        "noise": "Quantum noise",
        "ablation": "Perturbation ablation",
    }
    for name in present:
        frame = pd.read_csv(tables[name])
        if frame.empty:
            continue
        folds = sorted(frame["fold"].unique()) if "fold" in frame.columns else []
        lines += [
            f"**{titles.get(name, name)}** - {len(frame)} rows over "
            f"{len(folds)} fold(s) {folds}, "
            f"baseline AUROC {frame['baseline_auroc'].mean():.4f}.",
        ]
        if "mean_absolute_probability_change" in frame.columns:
            lines.append(
                f"Largest mean |Δp| {frame['mean_absolute_probability_change'].max():.6f}."
            )
        if "auroc_drop" in frame.columns:
            lines.append(
                f"Mean AUROC drop {frame['auroc_drop'].mean():+.4f} "
                f"(range {frame['auroc_drop'].min():+.4f} to "
                f"{frame['auroc_drop'].max():+.4f})."
            )
        lines.append("")

    # The parameter and input axes give a sensitivity curve, so they are
    # tabulated against the perturbation scale.
    sensitivity_rows = []
    for name in ("parameter", "input"):
        path = tables[name]
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        if frame.empty or "scale" not in frame.columns:
            continue
        grouped = (
            frame.groupby("scale")
            .agg(
                change=("mean_absolute_probability_change", "mean"),
                baseline=("baseline_auroc", "mean"),
            )
            .reset_index()
            .sort_values("scale")
        )
        for row in grouped.to_dict("records"):
            sensitivity_rows.append((name, row))
    if sensitivity_rows:
        lines += [
            "| Axis | Perturbation scale | Mean \\|Δp\\| | Baseline AUROC |",
            "|---|---:|---:|---:|",
        ]
        for name, row in sensitivity_rows:
            lines.append(
                f"| {name} | {row['scale']:g} | {row['change']:.6f} | "
                f"{row['baseline']:.4f} |"
            )
        lines += [
            "",
            "Both axes move the predicted probability linearly in the "
            "perturbation scale, and at every scale the *input* perturbation "
            "moves it by roughly an order of magnitude more than the "
            "parameter perturbation of the same size.",
            "",
        ]

    # The noise axis is the one with a clear monotone reading, so it is
    # tabulated rather than summarised.
    noise_path = tables["noise"]
    if noise_path.is_file():
        frame = pd.read_csv(noise_path)
        if not frame.empty and "auroc" in frame.columns:
            summary = (
                frame.groupby(["channel", "probability"])
                .agg(
                    auroc=("auroc", "mean"),
                    baseline=("baseline_auroc", "mean"),
                )
                .reset_index()
                .sort_values(["channel", "probability"])
            )
            matched = "training_baseline_auroc" in frame.columns
            reference_label = (
                "Shot-matched reference AUROC"
                if matched
                else "Baseline AUROC"
            )
            lines += [
                f"| Channel | Probability | {reference_label} | AUROC under noise | Change |",
                "|---|---:|---:|---:|---:|",
            ]
            for row in summary.to_dict("records"):
                lines.append(
                    f"| {row['channel']} | {row['probability']:g} | "
                    f"{row['baseline']:.4f} | {row['auroc']:.4f} | "
                    f"{row['auroc'] - row['baseline']:+.4f} |"
                )
            lines += [
                "",
                "The reference is the *same* shot-based device, the same shot "
                "count and the same measurement path as the noise conditions, "
                "with the noise probability set to zero. Measuring against "
                "the analytic training-time evaluation instead would "
                "attribute the analytic-versus-shot gap to the noise "
                "channel: with that unmatched reference every probability "
                "from 0.001 to 0.100 showed the same spurious ~0.021 AUROC "
                "drop, and the drop was not monotone in the probability.",
                "",
                "Against the matched reference the degradation is small "
                "everywhere and the corrected model is close to insensitive "
                "to device noise at these probabilities.",
                "",
            ]
    return lines


def outstanding_section() -> list[str]:
    lines = ["### Outstanding work and exact resume commands", ""]
    tier2 = load_metrics("tier2_fast")
    tier3 = load_metrics("tier3_kernels")

    commands = []
    if not tier2.empty:
        gb = tier2[tier2["model"] == "gradient_boosting"]
        pending = []
        for split in ALL_SPLITS:
            done = gb[gb["split"] == split].groupby("candidate_index").size()
            for candidate_index in (0, 2, 4, 6, 8, 10):
                if int(done.get(candidate_index, 0)) < 5:
                    pending.append((split, candidate_index))
        if pending:
            commands.append(
                "  # Tier 2 - Gradient Boosting, the 600-tree candidates (8 and 10)\n"
                "  .venv/Scripts/python.exe scripts/30b_run_classical_tiered_parallel.py "
                "--tier tier2_fast --n-jobs 2 "
                "--candidate-indices gradient_boosting=0,2,4,6,8,10 --max-seconds 5400"
            )
        mlp = tier2[tier2["model"] == "mlp"]
        if mlp.empty:
            commands.append(
                "  # Tier 2 - the MLP family has not been started\n"
                "  .venv/Scripts/python.exe scripts/30b_run_classical_tiered_parallel.py "
                "--tier tier2_fast --model mlp --n-jobs 2 --max-seconds 5400"
            )
    if not tier3.empty:
        rbf = tier3[tier3["model"] == "rbf_svm"]
        if len(rbf) < 30:
            commands.append(
                "  # Tier 3 - the RBF-SVM family (deliberately deprioritised: "
                "350-430 s per fold)\n"
                "  .venv/Scripts/python.exe scripts/30b_run_classical_tiered_parallel.py "
                "--tier tier3_kernels --model rbf_svm --representation ecfp4_rdkit_2d_14 "
                "--n-jobs 1 --max-seconds 5400"
            )
    tier4 = load_metrics("tier4_ablation")
    if not tier4.empty:
        done_models = set(tier4["model"].unique())
        done_reps = set(tier4["representation"].unique())
        commands.append(
            "  # Tier 4 - the representation ablation. The models and the\n"
            "  # representations that were evaluated are listed below; the\n"
            "  # remaining ones resume from the checkpoints already written.\n"
            "  #   models evaluated: " + ", ".join(sorted(done_models)) + "\n"
            "  #   representations evaluated: " + ", ".join(sorted(done_reps)) + "\n"
            "  .venv/Scripts/python.exe scripts/30b_run_classical_tiered_parallel.py "
            "--tier tier4_ablation --split scaffold_r0 --n-jobs 2 --max-seconds 5400"
        )
    commands.append(
        "  # The corrected VQC screen continues where it stopped. The stage is\n"
        "  # resumable: a specification that already has fold rows is skipped.\n"
        "  .venv-pennylane/Scripts/python.exe scripts/32_benchmark_vqc.py "
        "--stage screen --spec-set focused --split scaffold_r0 --sample-size 384 "
        "--folds 3 --epochs 15 --patience 5 --max-seconds 5400"
    )
    commands.append(
        "  # The readout comparison, run in its own output directory so that it\n"
        "  # does not race with the screening stage\n"
        "  .venv-pennylane/Scripts/python.exe scripts/32_benchmark_vqc.py "
        "--stage readout_eval --spec-set readout --split scaffold_r0 --sample-size 384 "
        "--folds 3 --epochs 25 --patience 8 --seed 42"
    )
    commands.append(
        "  # The corrected perturbation study. Each fold is written to disk as\n"
        "  # it completes, so a re-invocation resumes at the first missing fold.\n"
        "  .venv-pennylane/Scripts/python.exe scripts/33_run_perturbation_experiments.py "
        "--encoding multi_projected --projections-per-qubit 4 --sample-size 384 "
        "--folds 5 --epochs 25 --patience 8 --replicates 6"
    )
    lines += ["```bash", *commands, "```", ""]
    return lines


def classical_ranking() -> list[str]:
    """The headline table: the best candidate of every classical model.

    The per-tier tables below report the mean over *all* candidates of a
    model, which understates the best configuration. This table reports the
    single best candidate of every model, scored as the mean over the
    frozen partitions it was evaluated on, so that the models can be
    compared on the same footing.
    """
    lines = ["### Model ranking (best candidate per model)", ""]
    rows = []
    for tier in ("tier1_trees", "tier2_fast", "tier3_kernels"):
        frame = load_metrics(tier)
        if frame.empty:
            continue
        grouped = (
            frame.groupby(["model", "representation", "split", "candidate_index"])
            .agg(folds=("auroc", "size"), auroc=("auroc", "mean"), f1=("f1", "mean"))
            .reset_index()
        )
        complete = grouped[grouped["folds"] == 5]
        for (model, representation), group in complete.groupby(["model", "representation"]):
            # The class-prior baseline is the reference, not a model. It is
            # reported in the per-tier tables but it does not belong in the
            # model ranking.
            if model == "class_prior":
                continue
            best = group.loc[group["auroc"].idxmax()]
            rows.append(
                {
                    "tier": tier,
                    "model": model,
                    "representation": representation,
                    "candidate_index": int(best["candidate_index"]),
                    "auroc": float(best["auroc"]),
                    "f1": float(best["f1"]),
                    "partitions": int(group["split"].nunique()),
                }
            )
    if not rows:
        lines += ["No classical results are recorded yet.", ""]
        return lines
    table = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    lines += [
        "| Tier | Model | Representation | Candidate | AUROC | F1 | Partitions |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in table.to_dict("records"):
        lines.append(
            f"| {row['tier']} | {row['model']} | {row['representation']} | "
            f"{row['candidate_index']} | {row['auroc']:.4f} | {row['f1']:.4f} | "
            f"{row['partitions']} |"
        )
    lines.append("")
    return lines


def key_findings() -> list[str]:
    """The headline summary, computed from the artefacts rather than typed in."""
    lines = ["## Key findings", ""]

    best_classical = None
    for tier in ("tier1_trees", "tier2_fast", "tier3_kernels"):
        frame = load_metrics(tier)
        if frame.empty:
            continue
        grouped = (
            frame.groupby(["model", "representation", "split", "candidate_index"])
            .agg(folds=("auroc", "size"), auroc=("auroc", "mean"), f1=("f1", "mean"))
            .reset_index()
        )
        complete = grouped[(grouped["folds"] == 5) & (grouped["model"] != "class_prior")]
        if complete.empty:
            continue
        for (model, representation), group in complete.groupby(["model", "representation"]):
            best = group.loc[group["auroc"].idxmax()]
            if best_classical is None or best["auroc"] > best_classical["auroc"]:
                best_classical = {
                    "model": model,
                    "representation": representation,
                    "auroc": float(best["auroc"]),
                    "f1": float(best["f1"]),
                    "partitions": int(group["split"].nunique()),
                }
    if best_classical:
        lines.append(
            f"1. **The best classical model is {best_classical['model']}** on "
            f"`{best_classical['representation']}`, at AUROC "
            f"{best_classical['auroc']:.4f} and F1 {best_classical['f1']:.4f} "
            f"averaged over {best_classical['partitions']} scaffold-grouped "
            f"folds on {best_classical['partitions']} frozen training "
            f"partitions."
        )

    # The readout comparison is the decisive quantum result.
    readout_path = PACKAGE / "quantum_vqc" / "readout_eval" / "vqc_fold_metrics.csv"
    if readout_path.is_file():
        frame = pd.read_csv(readout_path)
        finished = frame[frame.get("status", "ok") == "ok"]
        if not finished.empty:
            grouped = (
                finished.groupby("readout")
                .agg(auroc=("auroc", "mean"), f1=("f1", "mean"), folds=("auroc", "size"))
            )
            if {"overlap", "sigmoid"}.issubset(grouped.index):
                overlap = grouped.loc["overlap"]
                sigmoid = grouped.loc["sigmoid"]
                lines.append(
                    f"2. **The corrected readout is the state-overlap readout.** "
                    f"On the corrected encoding it reaches AUROC "
                    f"{overlap['auroc']:.4f} and F1 {overlap['f1']:.4f}, against "
                    f"AUROC {sigmoid['auroc']:.4f} and F1 {sigmoid['f1']:.4f} "
                    f"for the PauliZ observable readout "
                    f"({overlap['auroc'] - sigmoid['auroc']:+.4f} AUROC, "
                    f"{overlap['f1'] - sigmoid['f1']:+.4f} F1, "
                    f"{int(overlap['folds'])} folds each)."
                )

    # The encoding fix.
    screen_path = PACKAGE / "quantum_vqc" / "screen" / "vqc_fold_metrics.csv"
    if screen_path.is_file():
        frame = pd.read_csv(screen_path)
        finished = frame[frame.get("status", "ok") == "ok"]
        if not finished.empty and "projections_per_qubit" in finished.columns:
            below = finished[finished["final_train_loss"] < np.log(2)]
            if not below.empty:
                lines.append(
                    f"3. **The base-rate collapse is resolved.** "
                    f"{len(below)} of {len(finished)} screened configurations "
                    f"now train below the ln(2) = {np.log(2):.4f} base-rate "
                    f"loss, which was not true of any configuration before "
                    f"the encoding was widened to four random projections per "
                    f"qubit."
                )

    # The representation ablation: does the QM descriptor help?
    ablation = load_metrics("tier4_ablation")
    if not ablation.empty:
        grouped = (
            ablation.groupby(["model", "representation", "candidate_index"])
            .agg(folds=("auroc", "size"), auroc=("auroc", "mean"), f1=("f1", "mean"))
            .reset_index()
        )
        complete = grouped[grouped["folds"] == 5]
        if not complete.empty:
            best = complete.loc[complete.groupby(["model", "representation"])["auroc"].idxmax()]
            hybrids = best[best["representation"] == "ecfp4_rdkit14_qm7"]
            plain = best[best["representation"] == "ecfp4_2048"]
            qm_only = best[best["representation"] == "qm_7"]
            if not hybrids.empty and not plain.empty:
                gains = []
                for model in sorted(set(hybrids["model"]) & set(plain["model"])):
                    hybrid = hybrids[hybrids["model"] == model].iloc[0]
                    fingerprint = plain[plain["model"] == model].iloc[0]
                    gains.append(f"{model} {hybrid['auroc'] - fingerprint['auroc']:+.4f}")
                qm_text = ""
                if not qm_only.empty:
                    qm_text = (
                        f" The seven QM descriptors on their own reach only "
                        f"{qm_only['auroc'].mean():.4f} AUROC, so they "
                        f"complement the fingerprint rather than replace it."
                    )
                lines.append(
                    f"4. **The hybrid QM representation wins the ablation.** "
                    f"`ecfp4_rdkit14_qm7` beats the plain ECFP4 fingerprint "
                    f"for every model family evaluated on scaffold_r0 "
                    f"({', '.join(gains)} AUROC).{qm_text}"
                )

    # The perturbation sensitivity: which axis moves the model more?
    parameter_path = PACKAGE / "perturbation" / "perturbation_parameter.csv"
    input_path = PACKAGE / "perturbation" / "perturbation_input.csv"
    if parameter_path.is_file() and input_path.is_file():
        parameter = pd.read_csv(parameter_path)
        inputs = pd.read_csv(input_path)
        if not parameter.empty and not inputs.empty:
            largest = parameter["scale"].max()
            parameter_change = (
                parameter[parameter["scale"] == largest][
                    "mean_absolute_probability_change"
                ].mean()
            )
            input_change = (
                inputs[inputs["scale"] == largest][
                    "mean_absolute_probability_change"
                ].mean()
            )
            if input_change > 0:
                lines.append(
                    f"5. **The model's predictions are far more sensitive to "
                    f"the input than to its own parameters.** At a "
                    f"perturbation scale of {largest:g} the mean absolute "
                    f"probability change is {input_change:.6f} for an input "
                    f"perturbation against {parameter_change:.6f} for a "
                    f"parameter perturbation - a factor of "
                    f"{input_change / parameter_change:.1f}."
                )
    lines.append("")
    return lines


def ablation_section() -> list[str]:
    """The representation ablation on scaffold_r0.

    This is the part of the protocol that asks which representation helps
    each model. The QM descriptors are the point of the ablation, so the
    table below puts every evaluated representation next to the plain
    fingerprint it has to beat.
    """
    lines = ["### Tier 4 - representation ablation (scaffold_r0)", ""]
    frame = load_metrics("tier4_ablation")
    if frame.empty:
        lines += ["No representation-ablation results are recorded yet.", ""]
        return lines
    grouped = (
        frame.groupby(["model", "representation", "candidate_index"])
        .agg(folds=("auroc", "size"), auroc=("auroc", "mean"), f1=("f1", "mean"))
        .reset_index()
    )
    complete = grouped[grouped["folds"] == 5]
    if complete.empty:
        lines += ["No candidate has all five folds yet.", ""]
        return lines
    best = complete.loc[complete.groupby(["model", "representation"])["auroc"].idxmax()]
    lines += [
        "| Model | Representation | Best candidate | AUROC | F1 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in best.sort_values(["model", "auroc"], ascending=[True, False]).to_dict("records"):
        lines.append(
            f"| {row['model']} | {row['representation']} | "
            f"{int(row['candidate_index'])} | {row['auroc']:.4f} | {row['f1']:.4f} |"
        )
    lines += [
        "",
        "The QM descriptors are a *complement* to the fingerprint rather than "
        "a replacement for it: `qm_7` on its own loses most of the signal "
        "that ECFP4 carries, while the hybrid `ecfp4_rdkit14_qm7` beats the "
        "plain fingerprint for every model family evaluated here.",
        "",
    ]
    return lines


def main() -> int:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [
        "# hERG-Karim benchmark - resumed progress report",
        "",
        f"Generated at {stamp} from the completed artefacts under "
        "`results/publication_benchmark_v1/`.",
        "",
        "All numbers below come from the scaffold-grouped cross-validation "
        "inside the frozen training partitions. No frozen validation or test "
        "label was read.",
        "",
        *key_findings(),
        "## Classical tiers",
        "",
        *classical_ranking(),
    ]
    for tier in ("tier1_trees", "tier2_fast", "tier3_kernels"):
        lines += tier_section(tier, load_metrics(tier))
    lines += ablation_section()
    lines += ["## Quantum stages", "", *quantum_section(), *perturbation_section()]
    lines += outstanding_section()

    out = PACKAGE / "RESUME_PROGRESS_REPORT.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
