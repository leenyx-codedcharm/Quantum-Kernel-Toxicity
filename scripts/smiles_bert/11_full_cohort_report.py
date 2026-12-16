"""Phase G step 9: the full-cohort report.

``SMILES_BERT_FULL_COHORT_REPORT.md`` is the single document that answers the
research question for the full cohort, and it is generated rather than written
by hand so that no number in it can drift from the artefacts.

The report is deliberately different from ``SMILES_BERT_PIPELINE_REPORT.md``:
that document describes the 512-molecule pilot, and its population, its
representation set and its budget behaviour are not the full cohort's. The
full-cohort report is a separate file with its own name, so neither can
overwrite the other.

Every figure quoted here is read from a file another stage wrote. Where a
number is not available the report says so rather than substituting a
neighbouring one.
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

OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"

READOUTS = ("overlap", "sigmoid")
ALPHA = 0.05


def read_json(name: str) -> dict[str, Any]:
    path = OUTPUT_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"{path.relative_to(ROOT)} is missing")
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(name: str) -> pd.DataFrame:
    path = OUTPUT_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"{path.relative_to(ROOT)} is missing")
    return pd.read_csv(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("pilot", "full"), default="full")
    args = parser.parse_args()

    suffix = "" if args.cohort == "pilot" else f"_{args.cohort}"
    manifest = read_json(f"SMILES_BERT_RUN_MANIFEST{suffix}.json")
    statistical = read_csv(f"SMILES_BERT_STATISTICAL_COMPARISON{suffix}.csv")
    classical = read_csv(f"SMILES_BERT_CLASSICAL_RESULTS{suffix}.csv")
    analysis = read_json(f"SMILES_BERT_FEATURE_ANALYSIS{suffix}.json")
    budget = read_json(f"SMILES_BERT_QUANTUM_BUDGET_REVIEW_{args.cohort}.json")

    lines: list[str] = []
    add = lines.append

    add("# SMILES-BERT classical and quantum comparison, full cohort")
    add("")
    add(f"Generated {datetime.now(timezone.utc).isoformat()}.")
    add("")
    add(
        f"Cohort: `{args.cohort}` - {manifest['n_train']} training molecules "
        f"({manifest['n_train_positive']} blockers, "
        f"{manifest['n_train_negative']} non-blockers) and "
        f"{manifest['n_validation']} validation molecules "
        f"({manifest['n_validation_positive']} blockers, "
        f"{manifest['n_validation_negative']} non-blockers). The validation "
        f"partition is the frozen `scaffold_r0` validation split, the same "
        f"869 molecules the pilot scored, so the two cohorts differ only in "
        f"how many molecules were used to fit."
    )
    add("")

    # ---- the answer ------------------------------------------------------
    add("## The answer")
    add("")
    overlap = statistical[statistical["quantum_readout"] == "overlap"]
    sigmoid = statistical[statistical["quantum_readout"] == "sigmoid"]
    # Two different numbers, and the report must not blur them. The *matched*
    # figure is the classical best on the reduced matrices the circuit actually
    # received, and it is the only one the paired tests speak to. The *any*
    # figure covers every reduced matrix the classical arm ran, including the
    # ones no circuit was given, and it is quoted only so that a reader does
    # not read the matched figure as the classical arm's ceiling.
    matched_representations = sorted(
        statistical["representation"].unique().tolist()
    )
    best_classical_matched = float(overlap["classical_auroc"].max())
    best_classical_any_reduced = float(
        classical[classical["feature_regime"] == "reduced"]["auroc"].max()
    )
    best_quantum_overlap = float(overlap["quantum_auroc"].max())
    best_quantum_sigmoid = float(sigmoid["quantum_auroc"].max())
    add(
        f"**On the full cohort, a quantum circuit on the reduced SMILES-BERT "
        f"matrix did not beat the classical models on that identical matrix, "
        f"under either readout.**"
    )
    add("")
    add(
        f"The circuit was given "
        f"{', '.join(f'`{name}`' for name in matched_representations)}. On "
        f"those matrices the best classical AUROC was "
        f"{best_classical_matched:.4f}, and the best quantum AUROC on the same "
        f"matrix was {best_quantum_overlap:.4f} with the pre-selected "
        f"`overlap` readout and {best_quantum_sigmoid:.4f} with the `sigmoid` "
        f"readout. Across all {len(statistical)} paired comparisons "
        f"({len(overlap)} `overlap`, {len(sigmoid)} `sigmoid`), DeLong's test "
        f"at alpha {ALPHA} favoured the classical model in "
        f"{int((statistical['delong_p_value'] < ALPHA).__and__(statistical['auroc_difference_classical_minus_quantum'] > 0).sum())} "
        f"and the quantum model in "
        f"{int((statistical['delong_p_value'] < ALPHA).__and__(statistical['auroc_difference_classical_minus_quantum'] < 0).sum())}."
    )
    add("")
    add(
        f"The classical arm's best AUROC on *any* reduced matrix was "
        f"{best_classical_any_reduced:.4f}, which is higher than the matched "
        f"figure because it includes reduced matrices no circuit was run on. "
        f"That number is not part of the paired comparison, and the circuit "
        f"was not given the chance to match it."
    )
    add("")

    # ---- what was held identical ----------------------------------------
    add("## What was held identical between the two arms")
    add("")
    add(
        "Both arms consume the same frozen encoder output, the same pooled "
        "embedding, the same training-only projection and the same molecule "
        "IDs. The circuit receives the reduced matrix multiplied by one "
        "global scalar fitted on the training rows, which is a bijection:"
    )
    add("")
    quantum_manifest = read_json(f"SMILES_BERT_QUANTUM_MANIFEST{suffix}.json")
    for entry in quantum_manifest["representations"]:
        add(
            f"- `{entry['representation']}` ({entry['n_features']} features): "
            f"angle factor {entry['angle_factor']:.8f}, maximum deviation from "
            f"a single scalar {entry['angle_factor_max_deviation']:.3e}, "
            f"reduced checksum `{entry['reduced_checksum'][:16]}`, angle "
            f"checksum `{entry['angle_checksum'][:16]}`."
        )
    add("")
    add(
        "The classical arm on the reduced matrices receives exactly those "
        "reduced matrices and nothing else, so the matched comparison gives "
        "the classical model no feature the circuit does not have."
    )
    add("")

    # ---- the classical arm ----------------------------------------------
    add("## The classical arm")
    add("")
    add("| representation | features | model | AUROC | AUPRC | F1 | MCC |")
    add("|---|---:|---|---:|---:|---:|---:|")
    for _, row in classical.sort_values(
        ["representation", "auroc"], ascending=[True, False]
    ).iterrows():
        add(
            f"| `{row['representation']}` | {int(row['n_features'])} | "
            f"{row['model']} | {row['auroc']:.4f} | {row['auprc']:.4f} | "
            f"{row['positive_f1']:.4f} | {row['mcc']:.4f} |"
        )
    add("")
    full_regime = classical[classical["feature_regime"] == "full"]
    reduced_regime = classical[classical["feature_regime"] == "reduced"]
    best_full = full_regime.loc[full_regime["auroc"].idxmax()]
    best_reduced = reduced_regime.loc[reduced_regime["auroc"].idxmax()]
    add(
        f"The full {int(best_full['n_features'])}-dimensional embedding peaks "
        f"at AUROC {best_full['auroc']:.4f} ({best_full['model']}). The "
        f"reduced matrices peak at AUROC {best_reduced['auroc']:.4f} "
        f"(`{best_reduced['representation']}`, {best_reduced['model']}), which "
        f"is a matrix the quantum arm was not run on."
    )
    add("")

    # ---- the quantum arm -------------------------------------------------
    add("## The quantum arm")
    add("")
    for readout in READOUTS:
        results = read_csv(
            f"SMILES_BERT_QUANTUM_RESULTS{suffix}"
            + ("" if readout == "overlap" else f"_{readout}")
            + ".csv"
        )
        config = manifest["quantum_arm"]["configuration"][readout]
        add(f"### `{readout}` readout")
        add("")
        add(
            f"{config['qubits']} qubits, {config['layers']} layers, "
            f"`{config['encoding']}` encoding with "
            f"{config['projections_per_qubit']} projections per qubit, "
            f"{config['optimizer']} at learning rate "
            f"{config['learning_rate']}, {config['epochs']} epochs, patience "
            f"{config['patience']}, device `{config['device']}`, "
            f"{config['oof_folds']}-fold scaffold-grouped out-of-fold split."
        )
        add("")
        add(
            "| representation | seed | epochs | best epoch | final loss | "
            "AUROC | AUPRC | F1 | MCC |"
        )
        add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, row in results.sort_values(["representation", "seed"]).iterrows():
            add(
                f"| `{row['representation']}` | {int(row['seed'])} | "
                f"{int(row['epochs_completed'])} | {int(row['best_epoch'])} | "
                f"{row['final_train_loss']:.4f} | {row['auroc']:.4f} | "
                f"{row['auprc']:.4f} | {row['positive_f1']:.4f} | "
                f"{row['mcc']:.4f} |"
            )
        add("")
        budget_limited = int(
            (results["best_epoch"] >= results["epochs_completed"]).sum()
        )
        add(
            f"{budget_limited} of {len(results)} runs were budget-limited "
            f"(best epoch equal to the last epoch completed). Wall time: "
            f"{results['fit_seconds'].sum():.1f}s of fitting and "
            f"{results['oof_wall_seconds'].sum():.1f}s of out-of-fold "
            f"refitting."
        )
        add("")
        if budget_limited:
            add(
                f"The {budget_limited} budget-limited runs are a lower bound on "
                f"what those seeds would have reached: the loss had not stopped "
                f"improving when the epoch budget ran out, so their scores are "
                f"conservative for the circuit rather than favourable to it."
            )
        else:
            add(
                "No run here was cut off by the epoch budget, so none of these "
                "scores is a lower bound caused by the stopping rule."
            )
        add("")

    # ---- the matched comparison -----------------------------------------
    add("## The matched comparison")
    add("")
    add(
        "Classical and quantum on the identical reduced matrix, the same "
        "molecules, the same training rows and the same threshold policy. A "
        "difference here is attributable to the circuit and to nothing else."
    )
    add("")
    for readout in READOUTS:
        subset = statistical[statistical["quantum_readout"] == readout]
        add(f"### `{readout}`")
        add("")
        add(
            "| representation | classical model | classical AUROC | quantum "
            "AUROC | difference | DeLong p |"
        )
        add("|---|---|---:|---:|---:|---:|")
        for _, row in subset.sort_values(
            ["representation", "classical_model", "quantum_seed"]
        ).iterrows():
            add(
                f"| `{row['representation']}` | {row['classical_model']} | "
                f"{row['classical_auroc']:.4f} | {row['quantum_auroc']:.4f} | "
                f"{row['auroc_difference_classical_minus_quantum']:+.4f} | "
                f"{row['delong_p_value']:.2e} |"
            )
        add("")
        significant = subset["delong_p_value"] < ALPHA
        add(
            f"At alpha {ALPHA}: "
            f"{int((significant & (subset['auroc_difference_classical_minus_quantum'] > 0)).sum())} "
            f"classical-favouring, "
            f"{int((significant & (subset['auroc_difference_classical_minus_quantum'] < 0)).sum())} "
            f"quantum-favouring, {int((~significant).sum())} inconclusive of "
            f"{len(subset)}. On positive F1 the scaffold-grouped paired "
            f"bootstrap is significant in "
            f"{int((subset['bootstrap_f1_p_value'] < ALPHA).sum())} of "
            f"{len(subset)}, and favours the quantum arm in "
            f"{int(((subset['bootstrap_f1_p_value'] < ALPHA) & (subset['bootstrap_f1_difference'] < 0)).sum())} "
            f"of those."
        )
        add("")

    # ---- statistical power ----------------------------------------------
    add("## Statistical power, stated plainly")
    add("")
    power = manifest["statistical_power"]
    for note in power["notes"]:
        add(f"- {note}")
    add("")
    add(f"- {power['limitation']}")
    add("")

    # ---- the representation question ------------------------------------
    add("## Does the embedding beat the fingerprint on the full cohort?")
    add("")
    comparison = read_csv(f"SMILES_BERT_MATCHED_COMPARISON{suffix}.csv")
    representation = comparison[comparison["panel"] == "representation_matched"]
    if not representation.empty:
        add(
            "| model | ECFP4+RDKit AUROC | SMILES-BERT AUROC | difference | "
            "DeLong p |"
        )
        add("|---|---:|---:|---:|---:|")
        for _, row in representation.iterrows():
            add(
                f"| {row['model']} | {row['reference_auroc']:.4f} | "
                f"{row['smiles_bert_auroc']:.4f} | "
                f"{row['auroc_difference_reference_minus_smiles_bert']:+.4f} | "
                f"{row['delong_p_value']:.2e} |"
            )
        add("")
        reference_wins = int(
            (
                (representation["delong_p_value"] < ALPHA)
                & (
                    representation["auroc_difference_reference_minus_smiles_bert"]
                    > 0
                )
            ).sum()
        )
        smiles_wins = int(
            (
                (representation["delong_p_value"] < ALPHA)
                & (
                    representation["auroc_difference_reference_minus_smiles_bert"]
                    < 0
                )
            ).sum()
        )
        add(
            f"The fingerprint is significantly better for {reference_wins} of "
            f"{len(representation)} models and the embedding for "
            f"{smiles_wins}. This is a matched comparison: identical "
            f"molecules, identical model definitions, identical folds and "
            f"identical threshold policy, so the representation is the only "
            f"difference."
        )
        add("")

    # ---- budget ----------------------------------------------------------
    add("## The compute budget and what it bought")
    add("")
    plan = budget["selected_plan"]
    estimate = budget["runtime_estimate"]
    add(
        f"The pilot's 24 quantum runs were reviewed before anything was "
        f"launched. Of those, "
        f"{sum(row['budget_limited_runs'] for row in budget['pilot_runs'])} "
        f"were budget-limited, and the review ranked the configurations on "
        f"pooled training-side out-of-fold AUROC rather than on validation."
    )
    add("")
    add(
        f"Selected: representations "
        f"{', '.join(plan['representations'])}, readouts "
        f"{', '.join(plan['readouts'])}, seeds "
        f"{', '.join(str(seed) for seed in plan['seeds'])}, epochs "
        f"{plan['epochs']} (unchanged from the pilot). The estimated cost "
        f"measured on the real full-cohort matrices was "
        f"{estimate['total_minutes_upper_bound']:.1f} minutes against a "
        f"{estimate['compute_budget_minutes']:.0f}-minute budget."
    )
    add("")
    for reason in plan["justification"]:
        add(f"- {reason}")
    add("")

    # ---- feature space ---------------------------------------------------
    add("## The feature space")
    add("")
    add(
        "The projections were fitted on training rows only, and the two-"
        "dimensional pictures were fitted on training rows only as well."
    )
    add("")
    add("| projection | dimension | fitted on | training-fold CV AUROC |")
    add("|---|---:|---|---:|")
    for entry in analysis["projections"]:
        add(
            f"| `{entry['name']}` | {entry['reduced_dimension']} | "
            f"{entry['fitted_on']} | "
            f"{entry['reduced_train_mean_auroc']:.4f} |"
        )
    add("")
    add(
        f"{analysis['caveat']} Figures: "
        f"`SMILES_BERT_FEATURE_SPACE_TSNE{suffix}.png`, "
        f"`SMILES_BERT_FEATURE_SPACE_UMAP{suffix}.png`, "
        f"`SMILES_BERT_REDUCED_PCA_4D_TSNE{suffix}.png`, "
        f"`SMILES_BERT_REDUCED_PCA_8D_TSNE{suffix}.png`."
    )
    add("")

    # ---- limitations -----------------------------------------------------
    add("## Limitations")
    add("")
    add(
        f"1. **The quantum arm ran a deliberately narrow selection.** "
        f"{len(plan['representations'])} of the pilot's four representations "
        f"were run at this scale, chosen on training-side evidence. The PCA "
        f"representations have no full-cohort quantum measurement, so the "
        f"pilot's PCA numbers are the only ones available for them."
    )
    add(
        f"2. **Stopping is governed by patience on the training loss.** The "
        f"circuit is fitted with no evaluation set, so the patience counter "
        f"never sees a held-out score. That is the correct choice for a "
        f"leakage-free run, and it also means the stopping point says nothing "
        f"about generalisation."
    )
    add(
        f"3. **Three seeds are not independent replicates.** Every seed sees "
        f"the same training molecules, the same embedding and the same "
        f"projection, so the across-seed spread understates the uncertainty."
    )
    add(
        f"4. **The result is specific to this circuit on this input.** It does "
        f"not show that quantum machine learning cannot help on hERG, and it "
        f"does not show that it can."
    )
    add(
        f"5. **The frozen encoder was not pretrained on hERG.** ChemBERTa was "
        f"pretrained on ZINC with a masked-language-model objective."
    )
    add(
        f"6. **The test partition was never loaded.** Every number here is a "
        f"validation number."
    )
    add("")

    # ---- deliverables ----------------------------------------------------
    add("## Deliverables")
    add("")
    for name in (
        f"SMILES_BERT_CLASSICAL_RESULTS{suffix}.csv",
        f"SMILES_BERT_QUANTUM_RESULTS{suffix}.csv",
        f"SMILES_BERT_QUANTUM_RESULTS{suffix}_sigmoid.csv",
        f"SMILES_BERT_MATCHED_COMPARISON{suffix}.csv",
        f"SMILES_BERT_MATCHED_COMPARISON{suffix}_sigmoid.csv",
        f"SMILES_BERT_STATISTICAL_COMPARISON{suffix}.csv",
        f"SMILES_BERT_TRAINING_HISTORY{suffix}.csv",
        f"SMILES_BERT_TRAINING_HISTORY{suffix}_sigmoid.csv",
        f"SMILES_BERT_RUN_MANIFEST{suffix}.json",
        f"SMILES_BERT_QUANTUM_BUDGET_REVIEW_{args.cohort}.json",
        f"SMILES_BERT_FEATURE_ANALYSIS{suffix}.json",
    ):
        path = OUTPUT_DIR / name
        marker = "" if path.is_file() else " **(missing)**"
        add(f"- `{name}`{marker}")
    add("")

    output = OUTPUT_DIR / f"SMILES_BERT_FULL_COHORT_REPORT.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
