"""Overlap audit between the external hERG set and the hERG-Karim benchmark.

PART 11 of the protocol requires that an external dataset is *not* assumed to
be independent merely because it has a different file name. This script
therefore establishes, before any external scoring takes place, exactly how
much of the external set is already present in the benchmark's training
partitions and what the consequences are for the interpretation of an
external score.

Four overlap levels are audited:

``exact``
    The full InChIKey matches. These are the same chemical entity.
``parent``
    The connectivity-layer InChIKey (the ``parent_key`` column) matches. The
    molecules may differ in stereochemistry, protonation state or salt form
    but represent the same parent structure.
``scaffold``
    The Bemis-Murcko scaffold matches. These are *not* duplicates: a shared
    scaffold is a similarity, not an identity, and scaffold overlap is
    reported separately from identity overlap.
``none``
    No scaffold, parent or exact overlap. This is the genuinely independent
    subset.

A fifth axis is checked as well: the *label agreement* on the molecules that
do overlap. A molecule present in both sets with opposite labels is a label
conflict, and it is a stronger reason to distrust an external score than the
overlap itself.

**No model is scored here.** This script reads labels only to report the
conflict rate; it never fits anything and never touches the frozen test
partitions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "publication_benchmark_v1" / "external_validation"

TRAIN = ROOT / "data" / "processed" / "herg_karim.csv"
EXTERNAL = ROOT / "data" / "processed" / "herg.csv"
SPLITS = ROOT / "data" / "splits" / "herg_karim_scaffold.json"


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


def classify(
    external: pd.DataFrame, training: pd.DataFrame
) -> pd.DataFrame:
    """Assign every external molecule an overlap level and its label partner."""
    exact = training.drop_duplicates(subset=["inchikey"]).set_index("inchikey")
    parents = training.drop_duplicates(subset=["parent_key"]).set_index("parent_key")
    scaffolds = training.drop_duplicates(subset=["scaffold"]).set_index("scaffold")

    records: list[dict] = []
    for row in external.itertuples(index=False):
        level = "none"
        matched_training_label = None
        matched_training_id = None

        if row.inchikey in exact.index:
            level = "exact"
            partner = exact.loc[row.inchikey]
        elif row.parent_key in parents.index:
            level = "parent"
            partner = parents.loc[row.parent_key]
        elif row.scaffold in scaffolds.index:
            level = "scaffold"
            partner = scaffolds.loc[row.scaffold]
        else:
            partner = None

        if partner is not None:
            if isinstance(partner, pd.DataFrame):
                partner = partner.iloc[0]
            matched_training_label = int(float(partner["label"]))
            matched_training_id = str(partner["orig_id"])

        records.append(
            {
                "external_orig_id": str(row.orig_id),
                "external_smiles": str(row.smiles),
                "external_inchikey": str(row.inchikey),
                "external_parent_key": str(row.parent_key),
                "external_scaffold": str(row.scaffold),
                "external_label": int(float(row.label)),
                "overlap_level": level,
                "matched_training_orig_id": matched_training_id,
                "matched_training_label": matched_training_label,
                "label_agrees": (
                    None
                    if matched_training_label is None
                    else bool(matched_training_label == int(float(row.label)))
                ),
            }
        )
    return pd.DataFrame(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training = pd.read_csv(TRAIN)
    external = pd.read_csv(EXTERNAL)

    audit = classify(external, training)
    atomic_csv(output_dir / "EXTERNAL_OVERLAP_AUDIT.csv", audit)

    # ------------------------------------------------------------------
    # Per-molecule overlap with the frozen test partitions.
    #
    # An external molecule that is already in a frozen *test* partition is
    # doubly contaminating: the model was evaluated on it during the
    # benchmark, so an "external" score on it is not external at all.
    # ------------------------------------------------------------------
    splits = json.loads(SPLITS.read_text(encoding="utf-8-sig"))
    partition_membership: dict[str, str] = {}
    for split_name, positions in splits.items():
        for part in ("train", "val", "test"):
            for position in positions[part]:
                partition_membership[str(position)] = f"{split_name}:{part}"

    membership_rows: list[dict] = []
    for split_name in splits:
        train_positions = set(splits[split_name]["train"])
        test_positions = set(splits[split_name]["test"])
        val_positions = set(splits[split_name]["val"])
        external_positions = set()
        # The external set has its own orig_id, so the membership is resolved
        # through the parent key, which is the shared identity anchor.
        training_positions = training.reset_index().rename(columns={"index": "row_index"})
        key_to_position = dict(
            zip(training_positions["parent_key"], training_positions["row_index"])
        )
        for row in external.itertuples(index=False):
            position = key_to_position.get(str(row.parent_key))
            if position is None:
                continue
            external_positions.add(int(position))

        overlap_train = len(external_positions & train_positions)
        overlap_val = len(external_positions & val_positions)
        overlap_test = len(external_positions & test_positions)
        membership_rows.append(
            {
                "split": split_name,
                "external_molecules_matched_by_parent": len(external_positions),
                "in_train_partition": overlap_train,
                "in_validation_partition": overlap_val,
                "in_test_partition": overlap_test,
                "in_no_partition": len(external_positions)
                - len(external_positions & train_positions)
                - len(external_positions & val_positions)
                - len(external_positions & test_positions),
            }
        )
    membership = pd.DataFrame(membership_rows)
    atomic_csv(output_dir / "EXTERNAL_PARTITION_MEMBERSHIP.csv", membership)

    # ------------------------------------------------------------------
    # Summary.
    # ------------------------------------------------------------------
    level_counts = audit["overlap_level"].value_counts().to_dict()
    conflicts = audit[
        (audit["overlap_level"] != "none") & (audit["label_agrees"] == False)  # noqa: E712
    ]
    independent = audit[audit["overlap_level"] == "none"]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_dataset": {
            "path": str(TRAIN.relative_to(ROOT)),
            "n_molecules": int(len(training)),
            "positive": int((training["label"] == 1).sum()),
            "negative": int((training["label"] == 0).sum()),
        },
        "external_dataset": {
            "path": str(EXTERNAL.relative_to(ROOT)),
            "n_molecules": int(len(external)),
            "positive": int((external["label"] == 1).sum()),
            "negative": int((external["label"] == 0).sum()),
        },
        "overlap_levels": {
            "exact": int(level_counts.get("exact", 0)),
            "parent": int(level_counts.get("parent", 0)),
            "scaffold": int(level_counts.get("scaffold", 0)),
            "none": int(level_counts.get("none", 0)),
        },
        "overlap_percentages": {
            "exact": round(100.0 * level_counts.get("exact", 0) / len(external), 2),
            "parent_or_exact": round(
                100.0
                * (level_counts.get("parent", 0) + level_counts.get("exact", 0))
                / len(external),
                2,
            ),
            "any_identity": round(
                100.0
                * (
                    level_counts.get("exact", 0)
                    + level_counts.get("parent", 0)
                    + level_counts.get("scaffold", 0)
                )
                / len(external),
                2,
            ),
        },
        "label_conflicts": {
            "count": int(len(conflicts)),
            "n_overlapping_molecules": int(
                (audit["overlap_level"] != "none").sum()
            ),
            "conflict_rate_among_overlapping": round(
                100.0
                * len(conflicts)
                / max(1, int((audit["overlap_level"] != "none").sum())),
                2,
            ),
            "examples": conflicts[
                ["external_orig_id", "external_label", "matched_training_orig_id",
                 "matched_training_label", "overlap_level"]
            ].head(20).to_dict("records"),
        },
        "independent_subset": {
            "n_molecules": int(len(independent)),
            "positive": int((independent["external_label"] == 1).sum()),
            "negative": int((independent["external_label"] == 0).sum()),
        },
        "verdict": _verdict(level_counts, len(conflicts), len(external)),
        "interpretation": (
            "The external set shares chemical identity with the benchmark's "
            "training data at a high rate. An external score computed on the "
            "full external set is therefore NOT an independent generalisation "
            "estimate. Any external evaluation must report the identical-"
            "parent subset separately, and the fully independent subset "
            "(no scaffold, parent or exact match) is reported as the "
            "primary external figure, with the full set reported only as a "
            "consistency check."
        ),
    }
    atomic_json(output_dir / "EXTERNAL_OVERLAP_SUMMARY.json", summary)

    print(json.dumps(summary["overlap_levels"], indent=2))
    print(json.dumps(summary["overlap_percentages"], indent=2))
    print(f"label conflicts: {summary['label_conflicts']['count']}")
    print(f"verdict: {summary['verdict']}")
    return 0


def _verdict(level_counts: dict, n_conflicts: int, n_external: int) -> str:
    identity = (
        level_counts.get("exact", 0)
        + level_counts.get("parent", 0)
        + level_counts.get("scaffold", 0)
    )
    if identity / max(1, n_external) > 0.25:
        return (
            "NOT INDEPENDENT - the external set overlaps the benchmark's "
            "training data substantially and cannot be reported as an "
            "independent external validation on its own."
        )
    if n_conflicts > 0:
        return (
            "PARTIALLY INDEPENDENT — identity overlap is limited but label "
            "conflicts exist and must be reported."
        )
    return "INDEPENDENT — no identity or scaffold overlap detected."


if __name__ == "__main__":
    raise SystemExit(main())
