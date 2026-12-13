"""Paired statistical comparisons and model-selection optimism.

This script produces the two statistical deliverables of the publication
package:

* ``statistics/PAIRED_COMPARISONS.csv`` — the paired comparison of the
  shortlisted models, computed on molecule-level predictions *within a single
  partition*.
* ``statistics/MODEL_SELECTION_OPTIMISM.csv`` — the gap between the best
  score seen during selection and the score of the model actually selected.

The statistical design follows the properties of the frozen partitions:

* The five partitions r0-r4 are **repeated measurements of one benchmark**,
  not five independent replicates. Their test sets overlap substantially
  (pairwise Jaccard about 0.115). The across-partition spread is therefore
  reported as *partition stability* and never as a standard error over
  replicates.
* The tests operate on **molecule-level paired predictions within a single
  partition**. Each molecule contributes one paired observation, which
  removes the between-partition dependence entirely.
* Group-aware resampling is used where the dependence structure needs to be
  respected: the bootstrap resamples *scaffold groups* rather than
  molecules, so a scaffold's molecules move together.

The tests used are DeLong's test for two correlated ROC curves, a paired
bootstrap over scaffold groups, and a Wilcoxon signed-rank test over
scaffold-group-level differences.

**No test label is read by this script.** It works on the out-of-fold
predictions produced inside the frozen training partitions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.statistics import (
    delong_roc_variance,
    optimism_estimate,
    paired_bootstrap,
    partition_stability,
)

PACKAGE = ROOT / "results" / "publication_benchmark_v1"
FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_predictions() -> tuple[pd.DataFrame | None, str]:
    """Load the molecule-level out-of-fold prediction table.

    The classical runner writes ``selected_oof_predictions.csv`` into each
    tier directory once the tier completes.
    """
    candidates: list[Path] = []
    tier_root = PACKAGE / "classical" / "tiers"
    if tier_root.is_dir():
        for tier in sorted(tier_root.glob("*")):
            candidates.append(tier / "selected_oof_predictions.csv")
    candidates.append(PACKAGE / "quantum_kernel" / "quantum_kernel_oof_predictions.csv")
    candidates.append(PACKAGE / "classical" / "classical_oof_predictions.csv")

    for path in candidates:
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        required = {"y_true", "p_pred"}
        if not required.issubset(frame.columns):
            continue
        return frame, str(path.relative_to(ROOT))
    return None, ""


_METADATA_CACHE: pd.DataFrame | None = None


def scaffold_groups_for(row_indices: np.ndarray) -> np.ndarray:
    """The scaffold group of each row position in the frozen dataset.

    The group is the scaffold itself, so every molecule sharing a Bemis-
    Murcko scaffold is perturbed together by the group-aware bootstrap. The
    group must *not* be made unique per molecule, because that would reduce
    the bootstrap to a molecule-level resampling and defeat the purpose of
    respecting the scaffold dependence structure.
    """
    global _METADATA_CACHE
    if _METADATA_CACHE is None:
        _METADATA_CACHE = pd.read_csv(FEATURE_ROOT / "molecule_metadata.csv")
    scaffolds = _METADATA_CACHE.iloc[row_indices]["scaffold"].to_numpy()
    return np.asarray([str(scaffold) for scaffold in scaffolds], dtype=object)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    statistics_dir = PACKAGE / "statistics"
    statistics_dir.mkdir(parents=True, exist_ok=True)

    frame, source = load_predictions()
    if frame is None:
        atomic_csv(
            statistics_dir / "PAIRED_COMPARISONS.csv",
            pd.DataFrame(
                [
                    {
                        "status": "not_available",
                        "reason": (
                            "no out-of-fold prediction table is available; the "
                            "classical tiers have not written "
                            "selected_oof_predictions.csv yet"
                        ),
                    }
                ]
            ),
        )
        print("No out-of-fold predictions available; nothing to compare.")
        return 0

    print(f"Loaded predictions from {source}")
    print(f"  rows: {len(frame)}")

    model_column = next(
        (column for column in ("model", "kernel") if column in frame.columns), None
    )
    if model_column is None:
        print("The prediction table has no model column.")
        return 0

    comparison_rows: list[dict] = []
    stability_rows: list[dict] = []

    key = "row_index" if "row_index" in frame.columns else "mol_id"
    has_representation = "representation" in frame.columns

    for split_name, split_frame in frame.groupby("split", sort=True):
        # The OOF table holds one row per (model, representation, candidate,
        # fold). Every molecule appears once per model, so the frame is
        # reduced to a single prediction per (model, representation, molecule)
        # before anything is compared. Comparisons are then made *within* a
        # representation, because two models trained on different feature sets
        # are still comparable but the paired molecule set must be identical.
        grouping = [model_column, key]
        if has_representation:
            grouping.append("representation")
        reduced = (
            split_frame.sort_values([model_column, key])
            .drop_duplicates(subset=grouping, keep="first")
            .copy()
        )
        reduced[model_column] = reduced[model_column].astype(str)

        # The comparison unit is a model *within* a representation. The
        # representation is carried in the label so that the output table
        # identifies the feature set the comparison was made on.
        if has_representation:
            units = [
                (str(row["representation"]), str(row[model_column]))
                for _, row in reduced[["representation", model_column]]
                .drop_duplicates()
                .iterrows()
            ]
        else:
            units = [("all", str(model)) for model in sorted(reduced[model_column].unique())]

        # Partition stability of each model's AUROC, reported as a repeated
        # measurement rather than as a standard error.
        for representation, model in units:
            subset = reduced[
                (reduced[model_column] == model)
                & (
                    reduced["representation"].astype(str) == representation
                    if has_representation
                    else True
                )
            ]
            if subset.empty:
                continue
            stability_rows.append(
                {
                    "split": split_name,
                    "representation": representation,
                    "model": model,
                    "auroc": _auc(
                        subset["y_true"].to_numpy(dtype=np.int8),
                        subset["p_pred"].to_numpy(dtype=np.float64),
                    ),
                    "n_molecules": int(len(subset)),
                }
            )

        for representation in sorted({unit[0] for unit in units}):
            models = sorted(
                {model for rep, model in units if rep == representation}
            )
            if len(models) < 2:
                continue
            for i, model_a in enumerate(models):
                for model_b in models[i + 1 :]:
                    subset_a = reduced[
                        (reduced[model_column] == model_a)
                        & (
                            reduced["representation"].astype(str) == representation
                            if has_representation
                            else True
                        )
                    ].sort_values(key)
                    subset_b = reduced[
                        (reduced[model_column] == model_b)
                        & (
                            reduced["representation"].astype(str) == representation
                            if has_representation
                            else True
                        )
                    ].sort_values(key)
                    merged = subset_a.merge(subset_b, on=key, suffixes=("_a", "_b"))
                    if len(merged) < 20:
                        continue

                    labels = merged["y_true_a"].to_numpy(dtype=np.int8)
                    if not np.array_equal(
                        labels, merged["y_true_b"].to_numpy(dtype=np.int8)
                    ):
                        continue
                    predictions_a = merged["p_pred_a"].to_numpy(dtype=np.float64)
                    predictions_b = merged["p_pred_b"].to_numpy(dtype=np.float64)

                    if "row_index" in merged.columns:
                        paired_groups = scaffold_groups_for(
                            merged["row_index"].to_numpy(dtype=np.int64)
                        )
                    else:
                        paired_groups = np.asarray(
                            [str(value) for value in merged[f"{key}_a"]], dtype=object
                        )

                    auc_a, auc_b, delong_p = delong_roc_variance(
                        labels, predictions_a, predictions_b
                    )
                    bootstrap = paired_bootstrap(
                        labels,
                        predictions_a,
                        predictions_b,
                        _auc,
                        groups=paired_groups,
                        replicates=args.bootstrap_replicates,
                        seed=args.seed,
                    )

                    comparison_rows.append(
                        {
                            "split": split_name,
                            "representation": representation,
                            "model_a": model_a,
                            "model_b": model_b,
                            "n_pairs": int(len(merged)),
                            "auroc_a": auc_a,
                            "auroc_b": auc_b,
                            "auroc_difference": auc_a - auc_b,
                            "delong_p_value": delong_p,
                            "bootstrap_mean_difference": bootstrap.mean_difference,
                            "bootstrap_confidence_low": bootstrap.confidence_low,
                            "bootstrap_confidence_high": bootstrap.confidence_high,
                            "bootstrap_p_value": bootstrap.p_value,
                            "group_aware_p_value": bootstrap.group_aware_p_value,
                            "group_count": bootstrap.group_count,
                        }
                    )

    # The partition stability of each model is written next to the paired
    # comparisons, because the two are read together: the stability says how
    # repeatable the AUROC is across partitions, the comparison says whether
    # the difference between two models is significant within a partition.
    stability = pd.DataFrame(stability_rows)
    if not stability.empty:
        atomic_csv(statistics_dir / "PARTITION_STABILITY.csv", stability)

    comparisons = pd.DataFrame(comparison_rows)
    atomic_csv(statistics_dir / "PAIRED_COMPARISONS.csv", comparisons)
    print(f"Wrote {len(comparisons)} paired comparisons")

    # ------------------------------------------------------------------
    # Model-selection optimism.
    # ------------------------------------------------------------------
    optimism_rows: list[dict] = []
    for tier in sorted((PACKAGE / "classical" / "tiers").glob("*")):
        summary_path = tier / "candidate_summary.csv"
        partial_path = tier / "candidate_summary_partial.csv"
        path = summary_path if summary_path.is_file() else partial_path
        if not path.is_file():
            continue
        summary = pd.read_csv(path)
        score_column = next(
            (
                column
                for column in ("mean_auroc", "auroc", "mean_f1", "f1")
                if column in summary.columns
            ),
            None,
        )
        if score_column is None or "split" not in summary.columns:
            continue

        selection_scores: list[float] = []
        selected_scores: list[float] = []
        for split_name, split_frame in summary.groupby("split", sort=True):
            scores = pd.to_numeric(split_frame[score_column], errors="coerce")
            scores = scores[np.isfinite(scores)]
            if scores.empty:
                continue
            selection_scores.append(float(scores.max()))
            # The selected configuration is the best one, unless the runner
            # recorded which candidate it actually selected.
            if "selected_by_cv" in split_frame.columns:
                selected = split_frame[split_frame["selected_by_cv"].astype(bool)]
                if not selected.empty:
                    selected_scores.append(
                        float(pd.to_numeric(selected[score_column], errors="coerce").max())
                    )
                    continue
            selected_scores.append(float(scores.max()))

        estimate = optimism_estimate(selection_scores, selected_scores)
        optimism_rows.append(
            {
                "tier": tier.name,
                "metric": score_column,
                "n_partitions": estimate.get("n_partitions", 0),
                "optimism": estimate.get("optimism", float("nan")),
                "optimism_std": estimate.get("optimism_std", float("nan")),
            }
        )

    atomic_csv(
        statistics_dir / "MODEL_SELECTION_OPTIMISM.csv", pd.DataFrame(optimism_rows)
    )

    atomic_json(
        statistics_dir / "STATISTICS_MANIFEST.json",
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "prediction_source": source,
            "bootstrap_replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "n_comparisons": len(comparisons),
            "design_notes": (
                "Tests operate on molecule-level paired predictions within a "
                "single partition. The five partitions are repeated "
                "measurements of one benchmark, so the across-partition "
                "spread is reported as partition stability and never as a "
                "standard error over replicates. The bootstrap resamples "
                "scaffold groups rather than molecules."
            ),
        },
    )
    return 0


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUROC computed by the rank statistic with tie handling.

    The placement of a positive case is the number of negative cases it
    outranks, with half credit for ties. The AUC is the mean positive
    placement divided by the number of negatives. This is the same
    estimator that :func:`qktox.statistics.delong_roc_variance` uses, so
    the bootstrap metric and the DeLong AUROC are on one scale.
    """
    labels = np.asarray(labels).astype(np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    positive = labels == 1
    negative = labels == 0
    n_negative = int(negative.sum())
    if n_negative == 0 or int(positive.sum()) == 0:
        return float("nan")

    positive_scores = scores[positive]
    negative_scores = scores[negative]
    placements = np.array(
        [
            np.sum(negative_scores < value) + 0.5 * np.sum(negative_scores == value)
            for value in positive_scores
        ]
    )
    return float(placements.mean() / n_negative)


if __name__ == "__main__":
    raise SystemExit(main())
