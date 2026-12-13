"""Lock the model-selection decision before any test label is read.

PART 10 of the protocol requires that the model and its decision threshold
are locked *before* the final test set is touched, and that the final test
evaluation is performed exactly once. This script produces that lock.

The selection rule is deliberately simple and stated in advance:

* The **registered primary metric is AUROC**.
* For each (model, representation) pair the candidate scores are the
  mean inner-cross-validation AUROC over the five frozen partitions.
* The selected configuration is the (model, representation, candidate) with
  the highest mean inner-CV AUROC across the partitions. Ties are broken by
  the lower candidate index, which is the deterministic order in which the
  candidates were generated.
* The **decision threshold is fixed at 0.50** for the primary comparison.
  A separate training-side out-of-fold threshold analysis is reported
  separately and does not change the locked threshold.

Only inner-cross-validation results are read. The frozen validation and test
partitions are never opened by this script, and the threshold is not tuned
on any test data.

The lock is written as a JSON document with the SHA-256 checksum of every
input it consumed, so the final evaluation can verify that it used exactly
the selection that was locked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PACKAGE = ROOT / "results" / "publication_benchmark_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_candidate_summaries() -> tuple[pd.DataFrame, list[Path]]:
    """The candidate summaries from every completed classical tier."""
    frames: list[pd.DataFrame] = []
    sources: list[Path] = []
    tier_root = PACKAGE / "classical" / "tiers"
    if tier_root.is_dir():
        for tier in sorted(tier_root.glob("*")):
            path = tier / "candidate_summary.csv"
            if not path.is_file():
                path = tier / "candidate_summary_partial.csv"
            if not path.is_file():
                continue
            frame = pd.read_csv(path)
            if frame.empty or "mean_auroc" not in frame.columns:
                continue
            frame = frame.copy()
            frame["tier"] = tier.name
            frames.append(frame)
            sources.append(path)
    if not frames:
        return pd.DataFrame(), sources
    return pd.concat(frames, ignore_index=True), sources


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(PACKAGE / "statistics" / "MODEL_SELECTION_LOCK.json"))
    args = parser.parse_args()

    summary, sources = load_candidate_summaries()
    if summary.empty:
        payload = {
            "status": "not_available",
            "reason": "no completed candidate summary was found",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(Path(args.output), payload)
        print("No candidate summaries available; cannot lock a model.")
        return 0

    # A candidate counts as eligible only when it has a complete inner
    # cross-validation across the partitions. A partially evaluated candidate
    # must never be selectable, because its mean would be computed over a
    # different number of partitions than its competitors.
    #
    # The requirement is the *frozen* five partitions, not the number of
    # partitions that happen to appear in the file. A partial summary that
    # covers only one partition would otherwise silently satisfy the
    # requirement and lock a model on the strength of a single split.
    required_partitions = 5
    available_partitions = sorted(summary["split"].astype(str).unique())
    complete = summary[summary["fold_count"] == 5]

    grouped = (
        complete.groupby(["model", "representation", "candidate_index"], sort=False)
        .agg(
            mean_auroc=("mean_auroc", "mean"),
            std_auroc=("mean_auroc", lambda values: values.std(ddof=1)),
            mean_f1=("mean_f1", "mean") if "mean_f1" in complete.columns else ("mean_auroc", "mean"),
            n_partitions=("split", "nunique"),
            tiers=("tier", lambda values: sorted(set(values))),
        )
        .reset_index()
    )
    grouped = grouped[grouped["n_partitions"] == required_partitions]

    if grouped.empty:
        payload = {
            "status": "not_available",
            "reason": (
                "no candidate completed the inner cross-validation on all "
                f"{required_partitions} frozen partitions; the summaries "
                f"currently cover {len(available_partitions)} "
                f"({', '.join(available_partitions)})"
            ),
            "required_partitions": required_partitions,
            "available_partitions": available_partitions,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(Path(args.output), payload)
        print(
            "No candidate is complete across all frozen partitions; "
            f"cannot lock (have {len(available_partitions)}/"
            f"{required_partitions})."
        )
        return 0

    grouped = grouped.sort_values(
        ["mean_auroc", "candidate_index"], ascending=[False, True], kind="stable"
    )
    best = grouped.iloc[0]

    # The runner's own per-split selection is recorded alongside, so the
    # locked global choice can be compared against what each partition would
    # have chosen on its own. A large disagreement would indicate that the
    # selection is unstable across partitions.
    per_split_selection = (
        complete[complete.get("selected_by_cv", False) == True]  # noqa: E712
        if "selected_by_cv" in complete.columns
        else complete.iloc[0:0]
    )

    payload = {
        "status": "locked",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "registered_primary_metric": "auroc",
        "decision_threshold": 0.5,
        "threshold_policy": (
            "Fixed at 0.50 for the primary comparison. The threshold was not "
            "tuned on any test data. A separate training-side out-of-fold "
            "threshold analysis is reported as an exploratory secondary "
            "analysis and does not alter this locked threshold."
        ),
        "selection_rule": (
            "The (model, representation, candidate) with the highest mean "
            "inner-cross-validation AUROC across all five frozen partitions. "
            "Ties are broken by the lower candidate index. Only candidates "
            "with a complete five-fold inner cross-validation on every "
            "partition are eligible."
        ),
        "selected": {
            "model": str(best["model"]),
            "representation": str(best["representation"]),
            "candidate_index": int(best["candidate_index"]),
            "mean_inner_cv_auroc": float(best["mean_auroc"]),
            "std_across_partitions": float(best["std_auroc"]),
            "n_partitions": int(best["n_partitions"]),
            "tiers": list(best["tiers"]),
        },
        "runner_up": (
            {
                "model": str(grouped.iloc[1]["model"]),
                "representation": str(grouped.iloc[1]["representation"]),
                "candidate_index": int(grouped.iloc[1]["candidate_index"]),
                "mean_inner_cv_auroc": float(grouped.iloc[1]["mean_auroc"]),
            }
            if len(grouped) > 1
            else None
        ),
        "eligible_candidates": int(len(grouped)),
        "required_partitions": required_partitions,
        "available_partitions": available_partitions,
        "per_split_selection_agreement": {
            "n_partitions_with_a_selection": int(len(per_split_selection)),
            "selected_models": sorted(per_split_selection["model"].astype(str).unique().tolist())
            if not per_split_selection.empty
            else [],
            "selected_representations": sorted(
                per_split_selection["representation"].astype(str).unique().tolist()
            )
            if not per_split_selection.empty
            else [],
        },
        "input_checksums": {
            str(path.relative_to(ROOT)): sha256(path) for path in sources
        },
        "label_access_policy": (
            "Only inner-cross-validation summaries produced from the frozen "
            "training partitions were read. No frozen validation or test "
            "partition was opened by this script."
        ),
    }
    atomic_json(Path(args.output), payload)

    print(f"Locked: {payload['selected']['model']} / "
          f"{payload['selected']['representation']} "
          f"candidate {payload['selected']['candidate_index']} "
          f"(mean inner-CV AUROC {payload['selected']['mean_inner_cv_auroc']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
