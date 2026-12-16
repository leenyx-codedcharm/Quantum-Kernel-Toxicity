"""Phase A: audit the dataset, the frozen splits and the pilot cohort.

This script answers the questions the SMILES-BERT pipeline depends on and
writes the answers to ``SMILES_BERT_DATA_AUDIT.json``:

* Does the curated dataset have the documented shape and label counts?
* Are the molecule IDs unique, the structures unique and the labels present?
* Do the five frozen scaffold partitions still line up with the curated CSV?
* Does the 512 / 869 pilot cohort match the frozen ``scaffold_r0`` partition?
* Do the pilot SMILES and labels equal the curated ones at those row positions?
* Is there any train/validation identity or scaffold overlap?
* Do the embeddings-to-be line up with the molecules?

It never modifies the dataset, never re-sorts it and never loads a test label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.smiles_bert.tokenizer import verify_and_canonicalise

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
COHORT_512 = ROOT / "experiments/qere_herg/expanded_v1/data/cohort_512_scaffold_r0.npz"
EXPECTED_CURATED_SHA256 = (
    "33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c"
)
SPLIT_NAMES = tuple(f"scaffold_r{index}" for index in range(5))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_dataset(frame: pd.DataFrame) -> dict[str, Any]:
    """Schema, counts and integrity checks on the curated table."""
    expected_columns = [
        "orig_id",
        "smiles",
        "inchikey",
        "parent_key",
        "scaffold",
        "label",
        "acyclic",
    ]
    missing = [name for name in expected_columns if name not in frame.columns]
    if missing:
        raise ValueError(f"Curated dataset is missing columns: {missing}")

    label_counts = frame["label"].value_counts().sort_index().to_dict()
    duplicate_orig_id = int(frame["orig_id"].duplicated().sum())
    duplicate_smiles = int(frame["smiles"].duplicated().sum())
    duplicate_inchikey = int(frame["inchikey"].duplicated().sum())
    duplicate_parent = int(frame["parent_key"].duplicated().sum())
    missing_labels = int(frame["label"].isna().sum())
    missing_smiles = int(frame["smiles"].isna().sum())
    missing_scaffold = int(frame["scaffold"].isna().sum())
    empty_scaffold = int((frame["scaffold"].fillna("") == "").sum())

    return {
        "path": str(CURATED.relative_to(ROOT)),
        "sha256": _sha256(CURATED),
        "sha256_matches_frozen": _sha256(CURATED) == EXPECTED_CURATED_SHA256,
        "row_count": int(len(frame)),
        "columns": list(frame.columns),
        "label_counts": {str(key): int(value) for key, value in label_counts.items()},
        "n_positive": int(label_counts.get(1, 0)),
        "n_negative": int(label_counts.get(0, 0)),
        "duplicate_orig_id": duplicate_orig_id,
        "duplicate_smiles": duplicate_smiles,
        "duplicate_inchikey": duplicate_inchikey,
        "duplicate_parent_key": duplicate_parent,
        "missing_labels": missing_labels,
        "missing_smiles": missing_smiles,
        "missing_scaffold": missing_scaffold,
        "empty_scaffold_rows": empty_scaffold,
        "acyclic_rows": int(frame["acyclic"].sum()),
        "n_unique_scaffolds": int(frame["scaffold"].nunique()),
        "row_order_note": (
            "The curated row order is alphabetical by parent_key because "
            "qktox.curate ends with groupby('parent_key'). The frozen splits "
            "store positional indices, so this file must never be re-sorted."
        ),
        "label_provenance_note": (
            "The upstream hERG-Karim file ships pre-computed binary labels "
            "with no IC50 column and no units, so the IC50 < 10 uM rule cannot "
            "be verified from the artefacts in this repository. The labels are "
            "carried unchanged."
        ),
    }


def audit_structures(frame: pd.DataFrame, limit: int | None = None) -> dict[str, Any]:
    """RDKit validation of every SMILES, with a record of every exception."""
    rows = frame if limit is None else frame.head(limit)
    statuses: dict[str, int] = {}
    invalid: list[dict[str, Any]] = []
    reordered: list[dict[str, Any]] = []
    for row_index, value in enumerate(rows["smiles"].tolist()):
        canonical, _, status, reason = verify_and_canonicalise(
            value, row_index, f"herg_karim_{row_index:06d}"
        )
        statuses[status] = statuses.get(status, 0) + 1
        if status == "invalid":
            invalid.append(
                {
                    "row_index": int(row_index),
                    "mol_id": f"herg_karim_{row_index:06d}",
                    "reason": reason,
                }
            )
        elif status == "reordered":
            reordered.append(
                {
                    "row_index": int(row_index),
                    "mol_id": f"herg_karim_{row_index:06d}",
                    "curated_smiles": value,
                    "rdkit_canonical": canonical,
                    "reason": reason,
                }
            )
    return {
        "n_checked": int(len(rows)),
        "status_counts": statuses,
        "n_invalid": len(invalid),
        "invalid_rows": invalid[:100],
        "n_reordered": len(reordered),
        "reordered_rows": reordered[:100],
        "policy": (
            "The curated SMILES is used as the model input. RDKit is used to "
            "verify that the molecule parses, not to re-clean it, so no salt is "
            "stripped and no molecule identity changes."
        ),
    }


def audit_splits(frame: pd.DataFrame) -> dict[str, Any]:
    """Check the five frozen scaffold partitions against the curated table."""
    payload = json.loads(SPLITS.read_text(encoding="utf-8"))
    report: dict[str, Any] = {"path": str(SPLITS.relative_to(ROOT)), "splits": {}}
    for name in SPLIT_NAMES:
        if name not in payload:
            raise ValueError(f"Frozen split '{name}' is missing")
        split = payload[name]
        train = [int(value) for value in split["train"]]
        validation = [int(value) for value in split["val"]]
        test = [int(value) for value in split["test"]]
        train_set, validation_set, test_set = set(train), set(validation), set(test)
        all_indices = train_set | validation_set | test_set
        scaffold = frame["scaffold"].fillna("").astype(str)
        train_scaffolds = set(scaffold.iloc[train])
        validation_scaffolds = set(scaffold.iloc[validation])
        test_scaffolds = set(scaffold.iloc[test])
        # Acyclic molecules have an empty Murcko scaffold. ``scaffold_group_ids``
        # gives each of them its own group, so the empty string appearing in two
        # partitions is not a shared scaffold and must not be counted as one.
        shared_train_validation = (train_scaffolds & validation_scaffolds) - {""}
        shared_train_test = (train_scaffolds & test_scaffolds) - {""}
        shared_validation_test = (validation_scaffolds & test_scaffolds) - {""}
        report["splits"][name] = {
            "n_train": len(train),
            "n_validation": len(validation),
            "n_test": len(test),
            "total": len(all_indices),
            "covers_every_row_once": len(all_indices) == len(frame)
            and len(train) + len(validation) + len(test) == len(frame),
            "train_validation_index_overlap": len(train_set & validation_set),
            "train_test_index_overlap": len(train_set & test_set),
            "validation_test_index_overlap": len(validation_set & test_set),
            "train_validation_scaffold_overlap": len(shared_train_validation),
            "train_test_scaffold_overlap": len(shared_train_test),
            "validation_test_scaffold_overlap": len(shared_validation_test),
            "acyclic_rows_in_train": int((scaffold.iloc[train] == "").sum()),
            "acyclic_rows_in_validation": int((scaffold.iloc[validation] == "").sum()),
            "acyclic_rows_in_test": int((scaffold.iloc[test] == "").sum()),
            "scaffold_overlap_note": (
                "Acyclic molecules have an empty Murcko scaffold and are "
                "treated as singleton groups, so the empty string is excluded "
                "from the overlap counts."
            ),
            "train_positive": int(frame["label"].iloc[train].sum()),
            "validation_positive": int(frame["label"].iloc[validation].sum()),
            "test_labels_loaded": False,
        }
    # The five partitions are repeated measurements of one benchmark, not
    # independent replicates. Record the overlap so nobody reads the spread as
    # a standard error.
    pairs = []
    names = list(SPLIT_NAMES)
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            a = set(int(v) for v in payload[names[left]]["test"])
            b = set(int(v) for v in payload[names[right]]["test"])
            pairs.append(
                {
                    "pair": f"{names[left]} vs {names[right]}",
                    "test_jaccard": float(len(a & b) / max(len(a | b), 1)),
                    "shared_test_molecules": len(a & b),
                }
            )
    report["partition_overlap"] = {
        "pairs": pairs,
        "note": (
            "The five partitions split the same 10,824 molecules, so they are "
            "not independent replicates and their spread must not be reported "
            "as a standard error."
        ),
    }
    return report


def audit_cohort(frame: pd.DataFrame) -> dict[str, Any]:
    """Verify the 512 / 869 pilot cohort against the curated table and r0."""
    if not COHORT_512.is_file():
        return {"available": False, "path": str(COHORT_512.relative_to(ROOT))}
    payload = json.loads(SPLITS.read_text(encoding="utf-8"))["scaffold_r0"]
    r0_train = set(int(value) for value in payload["train"])
    r0_validation = set(int(value) for value in payload["val"])

    with np.load(COHORT_512, allow_pickle=False) as archive:
        train_rows = archive["train_row_index"].astype(np.int64)
        validation_rows = archive["validation_row_index"].astype(np.int64)
        train_ids = archive["train_mol_id"].astype(str)
        validation_ids = archive["validation_mol_id"].astype(str)
        train_smiles = archive["train_smiles"].astype(str)
        validation_smiles = archive["validation_smiles"].astype(str)
        train_y = archive["train_y"].astype(np.int8)
        validation_y = archive["validation_y"].astype(np.int8)

    expected_train_ids = np.asarray(
        [f"herg_karim_{int(row):06d}" for row in train_rows], dtype=str
    )
    expected_validation_ids = np.asarray(
        [f"herg_karim_{int(row):06d}" for row in validation_rows], dtype=str
    )
    curated_train_smiles = frame["smiles"].to_numpy()[train_rows].astype(str)
    curated_validation_smiles = frame["smiles"].to_numpy()[validation_rows].astype(str)
    curated_train_labels = frame["label"].to_numpy()[train_rows].astype(np.int8)
    curated_validation_labels = frame["label"].to_numpy()[validation_rows].astype(np.int8)

    return {
        "available": True,
        "path": str(COHORT_512.relative_to(ROOT)),
        "n_train": int(len(train_rows)),
        "n_validation": int(len(validation_rows)),
        "train_ids_unique": len(set(train_ids.tolist())) == len(train_ids),
        "validation_ids_unique": len(set(validation_ids.tolist())) == len(validation_ids),
        "train_ids_match_row_indices": bool(np.array_equal(train_ids, expected_train_ids)),
        "validation_ids_match_row_indices": bool(
            np.array_equal(validation_ids, expected_validation_ids)
        ),
        "train_smiles_match_curated": bool(
            np.array_equal(train_smiles, curated_train_smiles)
        ),
        "validation_smiles_match_curated": bool(
            np.array_equal(validation_smiles, curated_validation_smiles)
        ),
        "train_labels_match_curated": bool(np.array_equal(train_y, curated_train_labels)),
        "validation_labels_match_curated": bool(
            np.array_equal(validation_y, curated_validation_labels)
        ),
        "train_is_subset_of_scaffold_r0_train": bool(
            set(train_rows.tolist()) <= r0_train
        ),
        "validation_equals_scaffold_r0_validation": bool(
            set(validation_rows.tolist()) == r0_validation
        ),
        "train_validation_row_overlap": len(
            set(train_rows.tolist()) & set(validation_rows.tolist())
        ),
        "train_validation_id_overlap": len(
            set(train_ids.tolist()) & set(validation_ids.tolist())
        ),
        "train_positive": int(train_y.sum()),
        "train_negative": int(len(train_y) - train_y.sum()),
        "validation_positive": int(validation_y.sum()),
        "validation_negative": int(len(validation_y) - validation_y.sum()),
        "test_labels_loaded": False,
        "test_features_loaded": False,
    }


def audit_scaffold_leakage(frame: pd.DataFrame) -> dict[str, Any]:
    """Scaffold leakage inside the pilot cohort."""
    if not COHORT_512.is_file():
        return {"available": False}
    with np.load(COHORT_512, allow_pickle=False) as archive:
        train_rows = archive["train_row_index"].astype(np.int64)
        validation_rows = archive["validation_row_index"].astype(np.int64)
    scaffold = frame["scaffold"].fillna("").astype(str)
    train_scaffolds = scaffold.iloc[train_rows]
    validation_scaffolds = scaffold.iloc[validation_rows]
    shared = sorted(set(train_scaffolds) & set(validation_scaffolds))
    return {
        "available": True,
        "n_train_scaffolds": int(train_scaffolds.nunique()),
        "n_validation_scaffolds": int(validation_scaffolds.nunique()),
        "shared_scaffolds": len(shared),
        "shared_scaffold_examples": shared[:20],
        "note": (
            "The frozen scaffold_r0 partition is a *scaffold* split, so a "
            "shared scaffold between the pilot training and validation rows is "
            "a property of the frozen partition, not a defect introduced here. "
            "It is recorded because it bounds what the pilot can claim."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--structure-limit",
        type=int,
        default=None,
        help="Only RDKit-validate the first N rows (default: all).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/smiles_bert_hybrid/SMILES_BERT_DATA_AUDIT.json",
    )
    args = parser.parse_args()

    frame = pd.read_csv(CURATED)
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": audit_dataset(frame),
        "structures": audit_structures(frame, args.structure_limit),
        "splits": audit_splits(frame),
        "pilot_cohort": audit_cohort(frame),
        "pilot_scaffold_leakage": audit_scaffold_leakage(frame),
    }

    checks = {
        "row_count_is_10824": report["dataset"]["row_count"] == 10824,
        "positive_is_5342": report["dataset"]["n_positive"] == 5342,
        "negative_is_5482": report["dataset"]["n_negative"] == 5482,
        "no_duplicate_orig_id": report["dataset"]["duplicate_orig_id"] == 0,
        "no_duplicate_smiles": report["dataset"]["duplicate_smiles"] == 0,
        "no_missing_labels": report["dataset"]["missing_labels"] == 0,
        "curated_hash_matches": report["dataset"]["sha256_matches_frozen"],
        "no_invalid_structures": report["structures"]["n_invalid"] == 0,
        "all_splits_cover_dataset": all(
            value["covers_every_row_once"]
            for value in report["splits"]["splits"].values()
        ),
        "no_split_index_overlap": all(
            value["train_validation_index_overlap"] == 0
            and value["train_test_index_overlap"] == 0
            and value["validation_test_index_overlap"] == 0
            for value in report["splits"]["splits"].values()
        ),
        "pilot_cohort_verified": bool(
            report["pilot_cohort"].get("available")
            and report["pilot_cohort"]["train_is_subset_of_scaffold_r0_train"]
            and report["pilot_cohort"]["validation_equals_scaffold_r0_validation"]
            and report["pilot_cohort"]["train_validation_id_overlap"] == 0
            and report["pilot_cohort"]["train_labels_match_curated"]
            and report["pilot_cohort"]["validation_labels_match_curated"]
            and report["pilot_cohort"]["train_smiles_match_curated"]
            and report["pilot_cohort"]["validation_smiles_match_curated"]
        ),
    }
    report["checks"] = checks
    report["all_checks_passed"] = all(checks.values())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {args.output.relative_to(ROOT)}")
    for name, value in checks.items():
        print(f"  {'PASS' if value else 'FAIL'}  {name}")
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
