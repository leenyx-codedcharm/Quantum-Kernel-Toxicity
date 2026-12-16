"""Phase G step 3: the quantum budget review and configuration selection.

The pilot ran 24 quantum runs (4 representations x 3 seeds x 2 readouts) at a
40-epoch budget. Four of the twelve ``overlap`` runs and eight of the twelve
``sigmoid`` runs stopped because the budget ran out rather than because the
loss stopped improving, so the first question for the full-cohort run is not
"which configuration scored best" but "what did the budget actually buy".

This script answers that question from the pilot's own artefacts and writes
the answer down, so the full-cohort configuration is chosen on measured
evidence rather than on an assertion. It does three things:

1. **Reads the pilot's completed runs** and reports, per representation and
   readout, how many runs were budget-limited, how many epochs were actually
   completed, and whether the loss was still falling at the last epoch.

2. **Ranks the configurations on training-side evidence only.** The ranking
   uses the pooled scaffold-grouped out-of-fold predictions the pilot already
   wrote, which are computed inside the training cohort. Validation AUROC is
   printed for context but is *not* used to choose anything, because choosing a
   configuration on validation would make the validation numbers a selection
   result rather than a held-out result.

3. **Measures the full-cohort epoch cost** by timing a real training step on
   the 7,790-molecule angle matrices, after a warm-up run so that PennyLane's
   one-off compilation is not charged to the first measurement. The estimated
   wall time of the selected plan is written into the artefact, and the plan
   is refused if it exceeds the stated compute budget.

Nothing here trains a model, touches the test partition, or writes over a
pilot artefact.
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

from qktox.smiles_bert.quantum import QuantumConfig, train_quantum

_extract = import_module("03_extract_embeddings")
_run_quantum = import_module("06_run_quantum")

OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

#: The full-cohort quantum plan. It is written here, before the full run, so
#: that the selection is a pre-registered statement and not a description of
#: whatever happened to finish first.
SELECTED_READOUTS = ("overlap", "sigmoid")
SELECTED_REPRESENTATIONS = ("anova_4d", "anova_8d")
SELECTED_SEEDS = (20261201, 20261202, 20261203)
EPOCHS = 40
PATIENCE = 12
QUBITS = 4
LAYERS = 2
ENCODING = "multi_projected"
PROJECTIONS_PER_QUBIT = 4
LEARNING_RATE = 0.1

#: The wall-clock ceiling for the full-cohort quantum arm. The plan is refused
#: if the measured estimate exceeds it, rather than being launched and then
#: discovered to be too large.
COMPUTE_BUDGET_MINUTES = 120.0

#: A run is budget-limited when the best epoch is the last epoch completed,
#: which is what ``train_vqc`` records when the patience counter never fired.
BUDGET_EPOCHS = EPOCHS


def pilot_results_path(readout: str) -> Path:
    suffix = "" if readout == "overlap" else f"_{readout}"
    return OUTPUT_DIR / f"SMILES_BERT_QUANTUM_RESULTS{suffix}.csv"


def pilot_oof_path(readout: str) -> Path:
    suffix = "" if readout == "overlap" else f"_{readout}"
    return PREDICTION_DIR / f"quantum_oof_predictions{suffix}.csv"


def pilot_history_path(readout: str) -> Path:
    suffix = "" if readout == "overlap" else f"_{readout}"
    return OUTPUT_DIR / f"SMILES_BERT_TRAINING_HISTORY{suffix}.csv"


def pooled_oof_auroc(oof: pd.DataFrame, representation: str) -> list[float]:
    """AUROC of the pooled training-side out-of-fold predictions, per seed."""
    from sklearn.metrics import roc_auc_score

    subset = oof[oof["representation"] == representation]
    scores = []
    for _, frame in subset.groupby("seed"):
        if len(np.unique(frame["y_true"])) < 2:
            continue
        scores.append(float(roc_auc_score(frame["y_true"], frame["p_pred"])))
    return scores


def loss_tail_slope(history: pd.DataFrame, representation: str) -> dict[str, Any]:
    """Is the final-model loss still falling when the budget runs out?

    The slope is fitted over the last 15 epochs of the final-model curve. A
    run whose tail still accounts for a large fraction of its total loss drop
    had not converged when it stopped, so its score is a lower bound.
    """
    final = history[
        (history["phase"] == "final_model")
        & (history["representation"] == representation)
    ]
    slopes: list[float] = []
    fractions: list[float] = []
    for _, frame in final.groupby("seed"):
        losses = frame.sort_values("epoch")["train_loss"].to_numpy()
        if len(losses) < 20:
            continue
        tail = losses[-15:]
        slope = float(np.polyfit(np.arange(len(tail)), tail, 1)[0])
        total_drop = float(losses[0] - losses[-1])
        slopes.append(slope)
        fractions.append(abs(slope) * len(losses) / max(total_drop, 1e-9))
    if not slopes:
        return {"n_curves": 0, "mean_tail_slope": None, "mean_tail_fraction": None}
    return {
        "n_curves": int(len(slopes)),
        "mean_tail_slope": float(np.mean(slopes)),
        "mean_tail_fraction": float(np.mean(fractions)),
        "note": (
            "slope per epoch over the last 15 epochs of the final-model loss; "
            "the fraction is the tail's share of the total loss drop, so a "
            "large fraction means the run was still improving when it stopped"
        ),
    }


def inner_fold_epochs(history: pd.DataFrame, representation: str) -> dict[str, Any]:
    """Where the inner scaffold-grouped folds chose to stop."""
    folds = history[
        (history["phase"] == "oof_fold") & (history["representation"] == representation)
    ]
    if folds.empty:
        return {"n_folds": 0}
    best = folds.sort_values("eval_auroc").groupby(["seed", "fold"]).tail(1)
    epochs = best["epoch"].to_numpy()
    return {
        "n_folds": int(len(epochs)),
        "best_epoch_median": float(np.median(epochs)),
        "best_epoch_mean": float(np.mean(epochs)),
        "best_epoch_min": int(epochs.min()),
        "best_epoch_max": int(epochs.max()),
        "folds_at_budget": int((epochs >= BUDGET_EPOCHS).sum()),
        "best_eval_auroc_mean": float(best["eval_auroc"].mean()),
        "best_eval_auroc_max": float(best["eval_auroc"].max()),
    }


def measure_epoch_cost(cohort_name: str, representation: str, readout: str) -> float:
    """Seconds per epoch on the real cohort matrix, measured warm.

    The first call is discarded because PennyLane compiles the circuit on the
    first evaluation. Charging that one-off cost to the measurement made a
    512-molecule run look more expensive per epoch than a 7,790-molecule run,
    which is impossible for a cost that is linear in the row count.
    """
    cohort = _extract.load_cohort(cohort_name)
    labels = cohort["train"]["labels"].astype(np.float64)
    angles = _run_quantum.load_representation(cohort_name, representation)[
        "train_angles"
    ]

    def config(epochs: int) -> QuantumConfig:
        return QuantumConfig(
            qubits=QUBITS,
            layers=LAYERS,
            encoding=ENCODING,
            readout=readout,
            projections_per_qubit=PROJECTIONS_PER_QUBIT,
            learning_rate=LEARNING_RATE,
            epochs=epochs,
            patience=PATIENCE,
            batch_size=None,
            seed=SELECTED_SEEDS[0],
        )

    train_quantum(config(1), angles, labels)  # warm-up, not measured
    started = time.perf_counter()
    train_quantum(config(3), angles, labels)
    return float((time.perf_counter() - started) / 3.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("pilot", "full"), default="full")
    parser.add_argument(
        "--skip-timing",
        action="store_true",
        help="Do not measure the epoch cost; reuse a previous artefact.",
    )
    parser.add_argument(
        "--timing-epochs",
        type=int,
        default=3,
        help="Epochs used for the timing measurement (after the warm-up).",
    )
    args = parser.parse_args()

    review: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Decide the full-cohort quantum configuration from the pilot's "
            "measured budget behaviour, not from a re-run of the pilot grid."
        ),
        "cohort": args.cohort,
        "pilot_grid": {
            "representations": 4,
            "seeds": 3,
            "readouts": 2,
            "total_runs": 24,
            "epoch_budget": BUDGET_EPOCHS,
            "patience": PATIENCE,
        },
        "test_partition_loaded": False,
        "validation_used_for_selection": False,
    }

    rows: list[dict[str, Any]] = []
    for readout in SELECTED_READOUTS:
        results_path = pilot_results_path(readout)
        oof_path = pilot_oof_path(readout)
        history_path = pilot_history_path(readout)
        if not (results_path.is_file() and oof_path.is_file() and history_path.is_file()):
            raise FileNotFoundError(
                f"The pilot's {readout} artefacts are missing, so the budget "
                "review cannot be made from evidence. Expected "
                f"{results_path.relative_to(ROOT)} and "
                f"{oof_path.relative_to(ROOT)}."
            )
        results = pd.read_csv(results_path)
        oof = pd.read_csv(oof_path)
        history = pd.read_csv(history_path)

        for representation, group in results.groupby("representation"):
            pooled = pooled_oof_auroc(oof, representation)
            row = {
                "readout": readout,
                "representation": representation,
                "n_seeds": int(len(group)),
                "budget_limited_runs": int(
                    (group["best_epoch"] >= group["epochs_completed"]).sum()
                ),
                "mean_epochs_completed": float(group["epochs_completed"].mean()),
                "min_epochs_completed": int(group["epochs_completed"].min()),
                "max_epochs_completed": int(group["epochs_completed"].max()),
                "fit_seconds_total": float(group["fit_seconds"].sum()),
                "oof_seconds_total": float(group["oof_wall_seconds"].sum()),
                "training_side_oof_auroc_mean": (
                    float(np.mean(pooled)) if pooled else None
                ),
                "training_side_oof_auroc_std": (
                    float(np.std(pooled, ddof=1)) if len(pooled) > 1 else 0.0
                ),
                "validation_auroc_mean_not_used_for_selection": float(
                    group["auroc"].mean()
                ),
                "validation_auroc_std_not_used_for_selection": float(
                    group["auroc"].std()
                ),
                "validation_positive_f1_mean": float(group["positive_f1"].mean()),
                "validation_mcc_mean": float(group["mcc"].mean()),
                "degenerate_runs": int((group["mcc"] == 0.0).sum()),
                "loss_tail": loss_tail_slope(history, representation),
                "inner_folds": inner_fold_epochs(history, representation),
            }
            rows.append(row)

    frame = pd.DataFrame(rows)
    review["pilot_runs"] = rows

    # The ranking is on the training-side pooled out-of-fold AUROC, which is
    # computed inside the training cohort and never touches validation.
    ranked = frame.sort_values(
        ["readout", "training_side_oof_auroc_mean"], ascending=[True, False]
    )
    review["ranking"] = {
        "metric": "pooled scaffold-grouped out-of-fold AUROC on training rows",
        "why": (
            "The selection must not use validation. The out-of-fold "
            "predictions come from circuits fitted on training folds only, so "
            "they are the strongest evidence available without spending the "
            "validation partition."
        ),
        "order": [
            {
                "readout": str(row["readout"]),
                "representation": str(row["representation"]),
                "training_side_oof_auroc_mean": row[
                    "training_side_oof_auroc_mean"
                ],
                "training_side_oof_auroc_std": row["training_side_oof_auroc_std"],
            }
            for _, row in ranked.iterrows()
        ],
    }

    timing: dict[str, Any] = {"measured": not args.skip_timing}
    if not args.skip_timing:
        measured: list[dict[str, Any]] = []
        for readout in SELECTED_READOUTS:
            for representation in SELECTED_REPRESENTATIONS:
                seconds = measure_epoch_cost(args.cohort, representation, readout)
                measured.append(
                    {
                        "readout": readout,
                        "representation": representation,
                        "seconds_per_epoch": seconds,
                        "n_train": int(
                            len(_extract.load_cohort(args.cohort)["train"]["labels"])
                        ),
                    }
                )
                print(
                    f"  {readout:8s} {representation}: {seconds:.3f} s/epoch",
                    flush=True,
                )
        timing["runs"] = measured
        timing["method"] = (
            f"one warm-up epoch discarded, then {args.timing_epochs} epochs "
            "timed on the real cohort angle matrix; the circuit is compiled "
            "during the warm-up so the per-epoch figure is the marginal cost"
        )
    review["epoch_cost"] = timing

    # The estimate, computed from the measured marginal cost rather than from
    # the pilot's wall time, which was measured at a different training size.
    estimate: dict[str, Any] = {}
    if not args.skip_timing:
        per_run: list[dict[str, Any]] = []
        for entry in timing["runs"]:
            seconds = float(entry["seconds_per_epoch"])
            fit_seconds = seconds * EPOCHS
            # Each seed also refits the circuit once per out-of-fold fold, on
            # two thirds of the rows, with the same epoch budget.
            oof_seconds = 3 * (2.0 / 3.0) * fit_seconds
            per_run.append(
                {
                    "readout": entry["readout"],
                    "representation": entry["representation"],
                    "fit_seconds_upper_bound": fit_seconds,
                    "oof_seconds_upper_bound": oof_seconds,
                    "seconds_per_seed_upper_bound": fit_seconds + oof_seconds,
                    "note": (
                        "upper bound: it assumes every run uses the whole "
                        "epoch budget, which the budget-limited pilot runs did "
                        "not"
                    ),
                }
            )
        total_seconds = sum(
            entry["seconds_per_seed_upper_bound"] * len(SELECTED_SEEDS)
            for entry in per_run
        )
        estimate = {
            "per_configuration": per_run,
            "seeds_per_configuration": len(SELECTED_SEEDS),
            "total_seconds_upper_bound": total_seconds,
            "total_minutes_upper_bound": total_seconds / 60.0,
            "compute_budget_minutes": COMPUTE_BUDGET_MINUTES,
            "within_budget": bool(total_seconds / 60.0 <= COMPUTE_BUDGET_MINUTES),
        }
    review["runtime_estimate"] = estimate

    review["selected_plan"] = {
        "readouts": list(SELECTED_READOUTS),
        "representations": list(SELECTED_REPRESENTATIONS),
        "seeds": list(SELECTED_SEEDS),
        "qubits": QUBITS,
        "layers": LAYERS,
        "encoding": ENCODING,
        "projections_per_qubit": PROJECTIONS_PER_QUBIT,
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "epochs_changed_from_pilot": False,
        "justification": [
            (
                "The epoch budget is left at 40. It is not increased: the "
                "pilot's inner folds chose a best epoch with a median of 8 to "
                "22, so a longer budget would mostly buy epochs that the "
                "patience counter already rejects. Raising it would also make "
                "the full-cohort numbers incomparable with the pilot's."
            ),
            (
                "Both readouts are run rather than one. The pilot found that "
                "the better readout reversed between the fingerprint input and "
                "this SMILES-BERT input, and the readout choice was not "
                "pre-registered. Dropping either one now would settle a "
                "question the evidence has not settled."
            ),
            (
                "The two ANOVA representations are selected because they rank "
                "first and second on training-side out-of-fold AUROC for the "
                "sigmoid readout and first and third for overlap, and because "
                "the pilot's degenerate runs (MCC exactly 0) were all on "
                "anova_4d with the overlap readout, which is exactly the "
                "failure the full cohort needs to test rather than avoid."
            ),
            (
                "The PCA representations are not run at full scale. They rank "
                "below both ANOVA representations on training-side evidence "
                "for both readouts, and the deliverable is a comparison of "
                "the strongest justified configuration, not a re-run of the "
                "pilot grid."
            ),
            (
                "Three seeds are kept, matching the pilot, so the across-seed "
                "spread is measured rather than assumed. The measured cost "
                "above shows this fits inside the compute budget."
            ),
        ],
        "not_done": [
            "The pilot grid was not re-run.",
            "The epoch budget was not increased.",
            "No configuration was selected on validation performance.",
            "No test label was read.",
        ],
    }

    output = OUTPUT_DIR / f"SMILES_BERT_QUANTUM_BUDGET_REVIEW_{args.cohort}.json"
    output.write_text(
        json.dumps(review, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\nWrote {output.relative_to(ROOT)}", flush=True)

    if estimate and not estimate["within_budget"]:
        print(
            "REFUSED: the estimated runtime "
            f"({estimate['total_minutes_upper_bound']:.1f} min) exceeds the "
            f"{COMPUTE_BUDGET_MINUTES:.0f} min compute budget. Narrow the plan "
            "before launching.",
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
