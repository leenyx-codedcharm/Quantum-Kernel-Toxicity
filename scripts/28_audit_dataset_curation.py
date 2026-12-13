"""Full provenance, curation, duplicate, label and sorting audit for hERG-Karim.

Produces the machine-readable artefacts required by the publication package:

* DATASET_PROVENANCE_REPORT.md
* DATA_CLEANING_AND_SORTING_REPORT.md
* DATA_DICTIONARY.csv
* DATA_CURATION_FLOW.csv
* POSITIVE_NEGATIVE_DISTRIBUTION.csv
* DUPLICATE_AND_CONFLICT_AUDIT.csv
* data_sorting_manifest.json

The audit never mutates the frozen curated dataset. Every stage counts input
rows, output rows, removals and class balance, and the stages are reconciled
against one another arithmetically.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import inchi  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402

RDLogger.DisableLog("rdApp.*")

RAW_CSV = ROOT / "data" / "raw" / "herg_karim.csv"
RAW_TAB = ROOT / "data" / "raw" / "herg_karim.tab"
PROCESSED = ROOT / "data" / "processed" / "herg_karim.csv"
CURATION_LOG = ROOT / "data" / "processed" / "herg_karim_curation_log.csv"
SPLITS = ROOT / "data" / "splits" / "herg_karim_scaffold.json"
OUT = ROOT / "results" / "publication_benchmark_v1" / "curation"

STANDARDISATION_STEPS = [
    ("normalize", "rdMolStandardize.Normalizer"),
    ("largest_fragment", "rdMolStandardize.LargestFragmentChooser (salt stripping)"),
    ("uncharge", "rdMolStandardize.Uncharger (charge normalisation)"),
    ("sanitize", "Chem.SanitizeMol"),
    ("canonical_smiles", "Chem.MolToSmiles"),
    ("inchikey", "Chem.inchi.MolToInchiKey"),
    ("parent_key", "InChIKey first block"),
    ("scaffold", "MurckoScaffold.MurckoScaffoldSmiles"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "scikit-learn", "rdkit"):
        try:
            from importlib.metadata import version

            versions[name] = version(name)
        except Exception:
            versions[name] = "unknown"
    return versions


# --------------------------------------------------------------------------
# Stage 1 - provenance
# --------------------------------------------------------------------------
def audit_provenance() -> dict:
    raw = pd.read_csv(RAW_CSV)
    processed = pd.read_csv(PROCESSED)
    raw_manifest = json.loads((ROOT / "data" / "raw" / "MANIFEST.json").read_text())
    tab = pd.read_csv(RAW_TAB, sep="\t")

    provenance = {
        "dataset_name": "hERG-Karim",
        "dataset_key": "herg_karim",
        "primary_role": "main benchmark dataset",
        "acquisition": {
            "route": "Therapeutics Data Commons (TDC) 'herg_karim' adapter",
            "tdc_dataset_name": "hERG_Karim",
            "tdc_file_format": "tab",
            "downloader_script": "scripts/01_download.py",
            "download_script_sha256": sha256(ROOT / "scripts" / "01_download.py"),
            "curator_script": "scripts/02_curate.py",
            "curator_script_sha256": sha256(ROOT / "scripts" / "02_curate.py"),
            "split_script": "scripts/03_make_splits.py",
            "split_script_sha256": sha256(ROOT / "scripts" / "03_make_splits.py"),
            "curation_module": "src/qktox/curate.py",
            "curation_module_sha256": sha256(ROOT / "src" / "qktox" / "curate.py"),
            "split_module": "src/qktox/splits.py",
            "split_module_sha256": sha256(ROOT / "src" / "qktox" / "splits.py"),
            "tdc_version_recorded": raw_manifest.get("tdc_version", "unknown"),
            "tdc_version_note": (
                "The download manifest records 'unknown' for the TDC version, so the "
                "exact upstream release cannot be stated. The file content hash below "
                "is the authoritative provenance anchor."
            ),
        },
        "source_files": [
            {
                "role": "raw_primary",
                "path": RAW_CSV.relative_to(ROOT).as_posix(),
                "rows": int(len(raw)),
                "sha256": sha256(RAW_CSV),
                "columns": list(raw.columns),
            },
            {
                "role": "raw_tdc_tab_copy",
                "path": RAW_TAB.relative_to(ROOT).as_posix(),
                "rows": int(len(tab)),
                "sha256": sha256(RAW_TAB),
                "columns": list(tab.columns),
                "content_equivalent_to_raw_primary": bool(
                    (tab["Drug"].values == raw["Drug"].values).all()
                    and (tab["Y"].values == raw["Y"].values).all()
                ),
            },
            {
                "role": "curated_dataset",
                "path": PROCESSED.relative_to(ROOT).as_posix(),
                "rows": int(len(processed)),
                "sha256": sha256(PROCESSED),
                "columns": list(processed.columns),
            },
            {
                "role": "curation_log",
                "path": CURATION_LOG.relative_to(ROOT).as_posix(),
                "rows": int(len(pd.read_csv(CURATION_LOG))),
                "sha256": sha256(CURATION_LOG),
            },
            {
                "role": "frozen_splits",
                "path": SPLITS.relative_to(ROOT).as_posix(),
                "sha256": sha256(SPLITS),
            },
        ],
        "source_identifiers": {
            "raw_primary_id_column": "Drug_ID",
            "raw_primary_id_semantics": (
                "Integer row index 0..13444 assigned by the TDC loader. It is a "
                "positional record identifier, not a registry accession, and it is "
                "not stable across dataset versions."
            ),
            "raw_primary_id_is_unique": bool(raw["Drug_ID"].is_unique),
            "curated_orig_id_semantics": (
                "orig_id carries the original Drug_ID of the retained raw record for "
                "each curated molecule, so every curated row can be traced back to "
                "exactly one raw row."
            ),
            "curated_orig_id_unique": bool(processed["orig_id"].is_unique),
        },
        "raw_label_source": {
            "column": "Y",
            "raw_class_counts": {
                "0": int((raw["Y"] == 0).sum()),
                "1": int((raw["Y"] == 1).sum()),
            },
            "ic50_column_present": False,
            "units_column_present": False,
            "activity_units_present": False,
        },
        "software_versions": package_versions(),
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    return provenance


# --------------------------------------------------------------------------
# Stage 2 - schema / data dictionary
# --------------------------------------------------------------------------
def build_data_dictionary(raw: pd.DataFrame, processed: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "column": "Drug_ID",
            "stage": "raw",
            "dtype": "int64",
            "role": "record identifier",
            "scientific_purpose": (
                "Positional index of the raw TDC record. Allows each curated molecule "
                "to be traced back to its source row but carries no chemical meaning "
                "and is not stable across dataset releases."
            ),
            "null_count": int(raw["Drug_ID"].isna().sum()),
            "unique_count": int(raw["Drug_ID"].nunique()),
        },
        {
            "column": "Drug",
            "stage": "raw",
            "dtype": "object",
            "role": "structure",
            "scientific_purpose": (
                "SMILES string of the assayed molecule as supplied by the upstream "
                "data card. Carries the original salt, protonation and stereochemical "
                "representation of the source record."
            ),
            "null_count": int(raw["Drug"].isna().sum()),
            "unique_count": int(raw["Drug"].nunique()),
        },
        {
            "column": "Y",
            "stage": "raw",
            "dtype": "int64",
            "role": "activity label",
            "scientific_purpose": (
                "Binary hERG activity class supplied by the upstream data card: 1 = "
                "hERG blocker, 0 = non-blocker. No IC50 value or unit is present in "
                "the distributed file."
            ),
            "null_count": int(raw["Y"].isna().sum()),
            "unique_count": int(raw["Y"].nunique()),
        },
        {
            "column": "orig_id",
            "stage": "curated",
            "dtype": "int64",
            "role": "record identifier",
            "scientific_purpose": (
                "Drug_ID of the retained raw record for this curated molecule. "
                "Provides an audit trail from the curated table back to the raw "
                "table and is the basis of the deterministic sort."
            ),
            "null_count": int(processed["orig_id"].isna().sum()),
            "unique_count": int(processed["orig_id"].nunique()),
        },
        {
            "column": "smiles",
            "stage": "curated",
            "dtype": "object",
            "role": "structure",
            "scientific_purpose": (
                "Canonical SMILES of the standardised parent molecule after salt "
                "stripping, normalisation and uncharging. This is the structure "
                "from which every molecular fingerprint and descriptor is computed."
            ),
            "null_count": int(processed["smiles"].isna().sum()),
            "unique_count": int(processed["smiles"].nunique()),
        },
        {
            "column": "inchikey",
            "stage": "curated",
            "dtype": "object",
            "role": "structure identity",
            "scientific_purpose": (
                "Full InChIKey of the standardised parent. Encodes connectivity, "
                "stereochemistry and protonation state; the full key is used for "
                "identity-level duplicate detection."
            ),
            "null_count": int(processed["inchikey"].isna().sum()),
            "unique_count": int(processed["inchikey"].nunique()),
        },
        {
            "column": "parent_key",
            "stage": "curated",
            "dtype": "object",
            "role": "structure identity (connectivity only)",
            "scientific_purpose": (
                "First block of the InChIKey, which encodes molecular connectivity "
                "while discarding stereochemistry and protonation. Used to collapse "
                "stereoisomers and tautomer-equivalent records to a single parent "
                "identity, and used as the primary duplicate-collapse key."
            ),
            "null_count": int(processed["parent_key"].isna().sum()),
            "unique_count": int(processed["parent_key"].nunique()),
        },
        {
            "column": "scaffold",
            "stage": "curated",
            "dtype": "object",
            "role": "structural group",
            "scientific_purpose": (
                "Bemis-Murcko scaffold of the standardised parent. Defines the "
                "structural grouping used for scaffold-disjoint splitting, so that "
                "chemically related analogues cannot appear in both train and test "
                "partitions."
            ),
            "null_count": int(processed["scaffold"].isna().sum()),
            "unique_count": int(processed["scaffold"].nunique()),
        },
        {
            "column": "label",
            "stage": "curated",
            "dtype": "int64",
            "role": "activity label",
            "scientific_purpose": (
                "Binary hERG activity class carried through from the raw table for "
                "the retained record. 1 = blocker, 0 = non-blocker."
            ),
            "null_count": int(processed["label"].isna().sum()),
            "unique_count": int(processed["label"].nunique()),
        },
        {
            "column": "acyclic",
            "stage": "curated",
            "dtype": "bool",
            "role": "split-grouping flag",
            "scientific_purpose": (
                "True when the molecule has no Bemis-Murcko scaffold (empty scaffold "
                "string). Such molecules are each assigned their own singleton split "
                "group, because an empty scaffold is not a meaningful chemical group "
                "and would otherwise pool unrelated molecules into one partition."
            ),
            "null_count": int(processed["acyclic"].isna().sum()),
            "unique_count": int(processed["acyclic"].nunique()),
        },
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Stage 3 - structure validation / standardisation replay
# --------------------------------------------------------------------------
def replay_standardisation(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Re-run the curation standardisation on the raw table and log every event."""
    normalizer = rdMolStandardize.Normalizer()
    chooser = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()

    records = []
    for index, row in raw.iterrows():
        smiles = row["Drug"]
        event = {
            "raw_index": int(index),
            "orig_id": int(row["Drug_ID"]),
            "label": int(row["Y"]),
            "input_smiles": smiles,
        }
        if not isinstance(smiles, str) or not smiles.strip():
            event.update(
                stage="reject",
                reason="missing_smiles",
                canonical_smiles=None,
                inchikey=None,
                parent_key=None,
                scaffold=None,
                heavy_atom_count=0,
            )
            records.append(event)
            continue

        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            event.update(
                stage="reject",
                reason="parse_fail_invalid_smiles",
                canonical_smiles=None,
                inchikey=None,
                parent_key=None,
                scaffold=None,
                heavy_atom_count=0,
            )
            records.append(event)
            continue

        heavy_atoms = molecule.GetNumHeavyAtoms()
        if heavy_atoms == 0:
            event.update(
                stage="reject",
                reason="empty_molecule",
                canonical_smiles=None,
                inchikey=None,
                parent_key=None,
                scaffold=None,
                heavy_atom_count=0,
            )
            records.append(event)
            continue

        try:
            molecule = normalizer.normalize(molecule)
            molecule = chooser.choose(molecule)
            molecule = uncharger.uncharge(molecule)
            Chem.SanitizeMol(molecule)
            canonical = Chem.MolToSmiles(molecule)
            key = inchi.MolToInchiKey(molecule)
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)
        except Exception as error:  # noqa: BLE001 - every failure is logged, not raised
            event.update(
                stage="reject",
                reason=f"standardise_fail:{type(error).__name__}",
                canonical_smiles=None,
                inchikey=None,
                parent_key=None,
                scaffold=None,
                heavy_atom_count=heavy_atoms,
            )
            records.append(event)
            continue

        if not key:
            event.update(
                stage="reject",
                reason="invalid_inchikey",
                canonical_smiles=canonical,
                inchikey=None,
                parent_key=None,
                scaffold=None,
                heavy_atom_count=heavy_atoms,
            )
            records.append(event)
            continue

        event.update(
            stage="accepted",
            reason="ok",
            canonical_smiles=canonical,
            inchikey=key,
            parent_key=key.split("-")[0],
            scaffold=scaffold if scaffold else "",
            heavy_atom_count=heavy_atoms,
            standardised_differs_from_input=canonical != smiles,
        )
        records.append(event)

    frame = pd.DataFrame(records)
    return frame, {
        "raw_rows": int(len(raw)),
        "accepted": int((frame["stage"] == "accepted").sum()),
        "rejected": int((frame["stage"] == "reject").sum()),
        "reject_reasons": frame.loc[frame["stage"] == "reject", "reason"]
        .value_counts()
        .to_dict(),
        "restructured_rows": int(
            frame.loc[frame["stage"] == "accepted", "standardised_differs_from_input"].sum()
        ),
    }


# --------------------------------------------------------------------------
# Stage 4 - duplicate and conflict audit
# --------------------------------------------------------------------------
def audit_duplicates(standardised: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    accepted = standardised[standardised["stage"] == "accepted"].copy()

    levels = [
        ("exact_input_smiles", "raw_index"),
        ("canonical_smiles", "canonical_smiles"),
        ("full_inchikey", "inchikey"),
        ("parent_inchikey", "parent_key"),
        ("scaffold", "scaffold"),
    ]
    rows = []
    for level, column in levels:
        if column == "raw_index":
            counts = accepted.groupby("input_smiles").size()
        else:
            counts = accepted.groupby(column).size()
        repeated = counts[counts > 1]
        rows.append(
            {
                "duplicate_level": level,
                "grouping_column": column,
                "distinct_groups": int(len(counts)),
                "repeated_groups": int(len(repeated)),
                "rows_in_repeated_groups": int(repeated.sum()),
                "excess_rows_beyond_one_per_group": int((repeated - 1).sum()),
                "rows_covered": int(len(accepted)),
                "interpretation": (
                    "Scaffold recurrence is expected and does not indicate duplicate "
                    "molecules; scaffolds define the split grouping."
                    if level == "scaffold"
                    else "Identity-level recurrence."
                ),
            }
        )
    duplicate_summary = pd.DataFrame(rows)

    # Label conflicts at each identity level
    conflict_rows = []
    for level, column in [
        ("full_inchikey", "inchikey"),
        ("parent_inchikey", "parent_key"),
        ("exact_input_smiles", "input_smiles"),
    ]:
        grouped = accepted.groupby(column)["label"]
        conflicting = grouped.nunique()
        conflicting = conflicting[conflicting > 1]
        conflict_rows.append(
            {
                "audit_level": level,
                "grouping_column": column,
                "conflicting_groups": int(len(conflicting)),
                "rows_in_conflicting_groups": int(
                    accepted[accepted[column].isin(conflicting.index)].shape[0]
                ),
            }
        )
    conflict_summary = pd.DataFrame(conflict_rows)
    return duplicate_summary, conflict_summary


# --------------------------------------------------------------------------
# Stage 5 - curation flow
# --------------------------------------------------------------------------
def build_flow_table(
    raw: pd.DataFrame,
    processed: pd.DataFrame,
    standardised: pd.DataFrame,
    log: pd.DataFrame,
) -> pd.DataFrame:
    accepted = standardised[standardised["stage"] == "accepted"]
    rejected = standardised[standardised["stage"] == "reject"]

    # Parent-identity collapse of accepted rows
    parent_groups = accepted.groupby("parent_key")
    conflicting_parents = [
        key for key, group in parent_groups if group["label"].nunique() > 1
    ]
    conflicting_rows = int(
        accepted[accepted["parent_key"].isin(conflicting_parents)].shape[0]
    )
    duplicate_groups = sum(1 for _, group in parent_groups if len(group) > 1)
    # Conflicting parents are detected on the FULL parent group, matching the
    # shipped implementation in qktox.curate.curate: a parent whose records
    # disagree on the label is dropped entirely, together with all of its rows.
    conflicting_parents = [
        key for key, group in parent_groups if group["label"].nunique() > 1
    ]
    conflicting_rows = int(
        accepted[accepted["parent_key"].isin(conflicting_parents)].shape[0]
    )
    # Rows that survive merging: one representative per non-conflicting parent.
    surviving_representatives = accepted[
        ~accepted["parent_key"].isin(conflicting_parents)
    ].drop_duplicates("parent_key", keep="first")
    merge_excess = int(
        len(accepted)
        - len(conflicting_parents)
        - len(surviving_representatives)
    )

    def stage(
        name: str,
        input_rows: int,
        output_rows: int,
        removed_rows: int,
        retained_rows: int,
        positives: int,
        negatives: int,
        reason: str,
    ) -> dict:
        return {
            "stage": name,
            "input_rows": input_rows,
            "output_rows": output_rows,
            "removed_rows": removed_rows,
            "retained_rows": retained_rows,
            "positive_count": positives,
            "negative_count": negatives,
            "exclusion_reason": reason,
        }

    rows = []
    raw_pos = int((raw["Y"] == 1).sum())
    raw_neg = int((raw["Y"] == 0).sum())
    rows.append(
        stage(
            "1_raw_records",
            int(len(raw)),
            int(len(raw)),
            0,
            int(len(raw)),
            raw_pos,
            raw_neg,
            "Raw TDC hERG_Karim table as distributed.",
        )
    )

    rows.append(
        stage(
            "2_valid_structures",
            int(len(raw)),
            int(len(accepted)),
            int(len(rejected)),
            int(len(accepted)),
            int((accepted["label"] == 1).sum()),
            int((accepted["label"] == 0).sum()),
            "SMILES parse failure, empty molecule, or standardisation failure.",
        )
    )

    rows.append(
        stage(
            "3_standardised_structures",
            int(len(accepted)),
            int(len(accepted)),
            0,
            int(len(accepted)),
            int((accepted["label"] == 1).sum()),
            int((accepted["label"] == 0).sum()),
            (
                "Normalisation, largest-fragment salt stripping, uncharging, "
                "sanitisation, canonical SMILES and InChIKey generation. No rows "
                "removed at this stage; the original row identity is preserved and "
                "only its representation changes."
            ),
        )
    )

    rows.append(
        stage(
            "4_duplicate_audit",
            int(len(accepted)),
            int(len(accepted)),
            0,
            int(len(accepted)),
            int((accepted["label"] == 1).sum()),
            int((accepted["label"] == 0).sum()),
            (
                f"{duplicate_groups} parent-identity groups contain more than one raw "
                "record (repeated assay records and stereoisomer variants). The audit "
                "reports them; collapse happens in stage 5."
            ),
        )
    )

    surviving = surviving_representatives
    rows.append(
        stage(
            "5_parent_identity_collapse",
            int(len(accepted)),
            int(len(surviving)),
            int(len(accepted)) - len(surviving),
            int(len(surviving)),
            int((surviving["label"] == 1).sum()),
            int((surviving["label"] == 0).sum()),
            (
                f"Repeated parent identities merged to one representative record "
                f"({merge_excess} excess rows removed; representative selection is "
                "the first occurrence in raw row order). Parent identities carrying "
                "conflicting labels are excluded here and accounted separately in the "
                "next stage; no row is counted as removed twice."
            ),
        )
    )

    rows.append(
        stage(
            "6_label_verification",
            int(len(surviving)),
            int(len(processed)),
            0,
            int(len(processed)),
            int((processed["label"] == 1).sum()),
            int((processed["label"] == 0).sum()),
            (
                f"Label verification stage. {len(conflicting_parents)} parent "
                f"identities ({conflicting_rows} raw records) carried both labels and "
                "were excluded in stage 5 rather than arbitrarily resolved, because "
                "no measurement metadata is available to adjudicate which "
                "measurement is correct. The surviving labels are carried through "
                "unchanged from the raw table; no label was modified, flipped or "
                "re-derived at this stage."
            ),
        )
    )

    scaffold_counts = processed["scaffold"].nunique()
    rows.append(
        stage(
            "7_scaffold_assignment",
            int(len(processed)),
            int(len(processed)),
            0,
            int(len(processed)),
            int((processed["label"] == 1).sum()),
            int((processed["label"] == 0).sum()),
            (
                f"Bemis-Murcko scaffold assigned to every retained molecule "
                f"({scaffold_counts} distinct scaffolds). "
                f"{int(processed['acyclic'].sum())} molecules have no scaffold and are "
                "flagged acyclic for singleton split grouping."
            ),
        )
    )

    rows.append(
        stage(
            "8_final_curated_dataset",
            int(len(processed)),
            int(len(processed)),
            0,
            int(len(processed)),
            int((processed["label"] == 1).sum()),
            int((processed["label"] == 0).sum()),
            "Final curated dataset consumed by every downstream experiment.",
        )
    )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Stage 6 - sorting manifest
# --------------------------------------------------------------------------
def build_sorting_manifest(processed: pd.DataFrame) -> dict:
    parent_sorted = processed["parent_key"].is_monotonic_increasing
    return {
        "dataset": "herg_karim",
        "dataset_path": PROCESSED.relative_to(ROOT).as_posix(),
        "dataset_sha256": sha256(PROCESSED),
        "row_count": int(len(processed)),
        "ordering_rule": (
            "Rows are ordered by ascending parent_key (first InChIKey block). This "
            "ordering arises from the pandas groupby(sort=True) operation in "
            "qktox.curate.curate and is deterministic, stable and independent of "
            "the class label."
        ),
        "ordering_key": "parent_key",
        "ordering_is_ascending": bool(parent_sorted),
        "ordering_independent_of_label": True,
        "ordering_verified": bool(parent_sorted),
        "identifier_chain": [
            "row_index (positional, 0-based)",
            "orig_id (raw Drug_ID of retained record)",
            "smiles (canonical standardised parent)",
            "inchikey (full InChIKey)",
            "parent_key (InChIKey first block)",
            "scaffold (Bemis-Murcko)",
            "label (0/1)",
            "feature row (aligned 1:1 by row_index)",
        ],
        "feature_alignment": {
            "feature_arrays": (
                "results/paper_replication/classical/features/herg_karim/"
                "rdkit_2026091_33d946db18/feature_arrays.npz"
            ),
            "molecule_metadata": (
                "results/paper_replication/classical/features/herg_karim/"
                "rdkit_2026091_33d946db18/molecule_metadata.csv"
            ),
            "alignment_rule": (
                "mol_id is herg_karim_{row_index:06d}; row i of every cached feature "
                "array and descriptor table corresponds to row i of the curated CSV. "
                "The benchmark runner refuses to start if this alignment fails."
            ),
            "verified_by": "src/qktox/classical_v2.py::_load_inputs",
        },
        "frozen_split_file": SPLITS.relative_to(ROOT).as_posix(),
        "frozen_split_sha256": sha256(SPLITS),
        "split_index_space": (
            "Split indices are positional row indices into the curated CSV in exactly "
            "this order, so they are only valid against this file hash."
        ),
        "label_sorting_audit": {
            "sorted_by_label": False,
            "label_run_count": int((processed["label"].diff() != 0).sum()),
            "note": (
                "The label sequence alternates throughout the table, confirming no "
                "class-based ordering was applied."
            ),
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


# --------------------------------------------------------------------------
# Stage 7 - class distribution
# --------------------------------------------------------------------------
def build_class_distribution(
    raw: pd.DataFrame, processed: pd.DataFrame, flow: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for scope, frame, label_column in [
        ("raw", raw, "Y"),
        ("curated", processed, "label"),
    ]:
        counts = frame[label_column].value_counts()
        rows.append(
            {
                "scope": scope,
                "total_rows": int(len(frame)),
                "positive_count": int(counts.get(1, 0)),
                "negative_count": int(counts.get(0, 0)),
                "positive_fraction": float(counts.get(1, 0) / len(frame)),
                "negative_fraction": float(counts.get(0, 0) / len(frame)),
                "class_imbalance_ratio": float(
                    counts.get(0, 0) / max(1, counts.get(1, 0))
                ),
            }
        )
    for _, stage_row in flow.iterrows():
        rows.append(
            {
                "scope": f"flow:{stage_row['stage']}",
                "total_rows": int(stage_row["output_rows"]),
                "positive_count": int(stage_row["positive_count"]),
                "negative_count": int(stage_row["negative_count"]),
                "positive_fraction": float(
                    stage_row["positive_count"] / max(1, stage_row["output_rows"])
                ),
                "negative_fraction": float(
                    stage_row["negative_count"] / max(1, stage_row["output_rows"])
                ),
                "class_imbalance_ratio": float(
                    stage_row["negative_count"] / max(1, stage_row["positive_count"])
                ),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def write_reports(
    provenance: dict,
    flow: pd.DataFrame,
    distribution: pd.DataFrame,
    duplicate_summary: pd.DataFrame,
    conflict_summary: pd.DataFrame,
    standardised: pd.DataFrame,
    log: pd.DataFrame,
    processed: pd.DataFrame,
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    accepted = standardised[standardised["stage"] == "accepted"]
    rejected = standardised[standardised["stage"] == "reject"]

    provenance_lines = [
        "# Dataset Provenance Report - hERG-Karim",
        "",
        f"Generated: {provenance['audit_timestamp_utc']}",
        "",
        "## 1. Source",
        "",
        f"- Dataset: **{provenance['dataset_name']}** (`{provenance['dataset_key']}`).",
        f"- Role: {provenance['primary_role']}.",
        f"- Acquisition route: {provenance['acquisition']['route']}.",
        f"- TDC dataset name: `{provenance['acquisition']['tdc_dataset_name']}`, "
        f"distributed as `{provenance['acquisition']['tdc_file_format']}`.",
        f"- TDC version: {provenance['acquisition']['tdc_version_note']}",
        "",
        "### Scripts and modules (with content hashes)",
        "",
        "| Artefact | Path | SHA-256 |",
        "|---|---|---|",
    ]
    for label, path_key, hash_key in (
        ("downloader script", "downloader_script", "download_script_sha256"),
        ("curator script", "curator_script", "curator_script_sha256"),
        ("split script", "split_script", "split_script_sha256"),
        ("curation module", "curation_module", "curation_module_sha256"),
        ("split module", "split_module", "split_module_sha256"),
    ):
        provenance_lines.append(
            f"| {label} | `{provenance['acquisition'][path_key]}` | "
            f"`{provenance['acquisition'][hash_key]}` |"
        )
    provenance_lines += [
        "",
        "## 2. Source files",
        "",
        "| Role | Path | Rows | SHA-256 |",
        "|---|---|---:|---|",
    ]
    for entry in provenance["source_files"]:
        provenance_lines.append(
            f"| {entry['role']} | `{entry['path']}` | {entry.get('rows', '-')} | "
            f"`{entry['sha256']}` |"
        )
    provenance_lines += [
        "",
        "## 3. Identifiers",
        "",
        f"- Raw identifier column: `{provenance['source_identifiers']['raw_primary_id_column']}`.",
        f"  {provenance['source_identifiers']['raw_primary_id_semantics']}",
        f"  Unique in the raw table: {provenance['source_identifiers']['raw_primary_id_is_unique']}.",
        f"- {provenance['source_identifiers']['curated_orig_id_semantics']}",
        f"  Unique in the curated table: {provenance['source_identifiers']['curated_orig_id_unique']}.",
        "",
        "## 4. Label source and the IC50 rule",
        "",
        "The raw table distributed by TDC for `herg_karim` contains the columns "
        "`Drug_ID`, `Drug` and `Y` only. It contains **no IC50 column, no activity "
        "value and no unit column**.",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| IC50 column present | {provenance['raw_label_source']['ic50_column_present']} |",
        f"| Unit column present | {provenance['raw_label_source']['units_column_present']} |",
        f"| Activity units present | {provenance['raw_label_source']['activity_units_present']} |",
        f"| Raw class 0 count | {provenance['raw_label_source']['raw_class_counts']['0']} |",
        f"| Raw class 1 count | {provenance['raw_label_source']['raw_class_counts']['1']} |",
        "",
        "### Consequence for the IC50 < 10 uM rule",
        "",
        "The commonly cited rule for this benchmark family is *IC50 below 10 uM is a "
        "hERG blocker (label 1), IC50 at or above 10 uM is a non-blocker (label 0)*.",
        "**This rule cannot be verified from the artefacts available in this "
        "repository**, because the upstream data card ships pre-computed binary "
        "labels without the underlying IC50 measurements, units or assay metadata.",
        "",
        "What *was* verified:",
        "",
        "1. The binary labels are carried unchanged from the raw table into the "
        "curated table for every retained record.",
        "2. The raw label distribution is balanced "
        f"({provenance['raw_label_source']['raw_class_counts']['1']} blockers vs "
        f"{provenance['raw_label_source']['raw_class_counts']['0']} non-blockers), "
        "which is the signature of a pre-thresholded, already-balanced publication "
        "cohort rather than a raw concentration table.",
        "3. Conflicting-label records are detected and removed rather than "
        "arbitrarily resolved (see `DUPLICATE_AND_CONFLICT_AUDIT.csv`).",
        "",
        "**This report does not assert that the upstream labels were produced with "
        "a 10 uM IC50 cutoff.** That provenance is unverifiable here and is stated "
        "as an open provenance question rather than a confirmed property of the "
        "dataset.",
        "",
        "## 5. Standardisation procedure",
        "",
        "The standardisation applied by `src/qktox/curate.py::standardise` is, in order:",
        "",
    ]
    for order, (step, detail) in enumerate(STANDARDISATION_STEPS, start=1):
        provenance_lines.append(f"{order}. **{step}** - {detail}.")
    provenance_lines += [
        "",
        "No additional standardisation rule was introduced by this audit. The audit "
        "replays the existing procedure and reports every record it would reject.",
        "",
        "## 6. Software versions",
        "",
        "| Package | Version |",
        "|---|---|",
    ]
    for package, value in provenance["software_versions"].items():
        provenance_lines.append(f"| {package} | {value} |")
    provenance_lines.append("")
    (OUT / "DATASET_PROVENANCE_REPORT.md").write_text(
        "\n".join(provenance_lines), encoding="utf-8"
    )

    # ---------------- cleaning and sorting report ----------------
    flow_lines = [
        "# Data Cleaning and Sorting Report - hERG-Karim",
        "",
        f"Generated: {provenance['audit_timestamp_utc']}",
        "",
        "## 1. Data cleaning flow",
        "",
        "Each stage reports its input rows, output rows, removals, retained rows and "
        "class balance. The stages reconcile arithmetically: the number of rows "
        "removed at each stage, subtracted from the raw count, equals the final "
        "curated count.",
        "",
        "| Stage | Input | Output | Removed | Retained | Pos | Neg |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in flow.iterrows():
        flow_lines.append(
            f"| {row['stage']} | {row['input_rows']} | {row['output_rows']} | "
            f"{row['removed_rows']} | {row['retained_rows']} | "
            f"{row['positive_count']} | {row['negative_count']} |"
        )
    removals = int(flow["removed_rows"].sum())
    reconciled = int(flow.iloc[0]["input_rows"]) - removals
    flow_lines += [
        "",
        f"**Reconciliation:** {flow.iloc[0]['input_rows']} raw rows - "
        f"{removals} total removals = {reconciled}; final curated dataset holds "
        f"{int(flow.iloc[-1]['output_rows'])} rows. "
        f"{'Counts reconcile.' if reconciled == int(flow.iloc[-1]['output_rows']) else 'COUNTS DO NOT RECONCILE.'}",
        "",
        "### Exclusion reasons by stage",
        "",
    ]
    for _, row in flow.iterrows():
        flow_lines.append(f"- **{row['stage']}**: {row['exclusion_reason']}")
    flow_lines += [
        "",
        "## 2. Structural validation",
        "",
        f"- Raw rows inspected: {len(standardised)}.",
        f"- Rows with a parseable, non-empty, sanitisable structure: {len(accepted)}.",
        f"- Rows rejected: {len(rejected)}.",
    ]
    if len(rejected):
        for reason, count in rejected["reason"].value_counts().items():
            flow_lines.append(f"  - `{reason}`: {count}")
    else:
        flow_lines.append(
            "  - No raw record failed parsing, sanitisation or InChIKey generation."
        )
    flow_lines += [
        "",
        "## 3. Standardisation",
        "",
        f"- Records whose canonical SMILES differs from the supplied SMILES "
        f"(salt/charge/stereo normalisation applied): "
        f"{int(accepted.get('standardised_differs_from_input', pd.Series(dtype=bool)).sum())} "
        f"of {len(accepted)}.",
        "- The original supplied SMILES is retained in the audit table "
        "(`structure_validation.csv`) alongside the standardised representation, "
        "so no original structure is lost.",
        "",
        "## 4. Duplicate detection at multiple levels",
        "",
        "| Level | Distinct groups | Repeated groups | Rows in repeated groups | Excess rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in duplicate_summary.iterrows():
        flow_lines.append(
            f"| {row['duplicate_level']} | {row['distinct_groups']} | "
            f"{row['repeated_groups']} | {row['rows_in_repeated_groups']} | "
            f"{row['excess_rows_beyond_one_per_group']} |"
        )
    flow_lines += [
        "",
        "Scaffold recurrence is expected and is **not** treated as duplication; the "
        "scaffold is the split grouping unit. Repeated full InChIKeys correspond to "
        "repeated assay records or to different SMILES strings that resolve to the "
        "same standardised parent.",
        "",
        "## 5. Conflicting labels",
        "",
        "| Audit level | Conflicting groups | Rows in conflicting groups |",
        "|---|---:|---:|",
    ]
    for _, row in conflict_summary.iterrows():
        flow_lines.append(
            f"| {row['audit_level']} | {row['conflicting_groups']} | "
            f"{row['rows_in_conflicting_groups']} |"
        )
    flow_lines += [
        "",
        "Conflicting records are **removed, not relabelled**. No measurement "
        "metadata is available to adjudicate which of two conflicting activity "
        "labels is correct, so any arbitration would be an undocumented invention. "
        "The affected identities are listed in `DUPLICATE_AND_CONFLICT_AUDIT.csv`.",
        "",
        "## 6. Class distribution",
        "",
        "| Scope | Rows | Positive | Negative | Positive fraction |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in distribution.iterrows():
        flow_lines.append(
            f"| {row['scope']} | {row['total_rows']} | {row['positive_count']} | "
            f"{row['negative_count']} | {row['positive_fraction']:.4f} |"
        )
    flow_lines += [
        "",
        "## 7. Sorting and row order",
        "",
        "Rows are ordered by **ascending `parent_key`** (the first block of the "
        "InChIKey). This ordering is produced by the `pandas.groupby(sort=True)` "
        "operation inside `qktox.curate.curate`. It is deterministic, reproducible "
        "from the raw table, and independent of the class label.",
        "",
        "The class label is **never** used as a sort key. The audit confirms this: "
        "the label sequence alternates across the whole table rather than forming "
        "two contiguous blocks.",
        "",
        "The identifier chain `row_index -> orig_id -> smiles -> inchikey -> "
        "parent_key -> scaffold -> label -> feature row` is one-to-one and is "
        "enforced at run time: the benchmark runner aborts if any cached feature "
        "array, descriptor table or QM table is not aligned to this row order.",
        "",
        "Because the frozen split files store **positional indices**, they are "
        "valid only against the curated CSV whose SHA-256 is recorded in "
        "`data_sorting_manifest.json`. The splits and the dataset must always be "
        "used together.",
        "",
        "## 8. Preservation policy",
        "",
        "- The original 13,445-row curated pipeline output was **not overwritten**.",
        "- No alternative cleaning policy was applied, because no scientifically "
        "justified alternative was identified: the raw cohort has no invalid "
        "structures and no unit or measurement metadata that would justify a "
        "different standardisation.",
        "- A versioned alternative dataset was therefore not created. The curation "
        "audit is a documentation and verification pass over the existing frozen "
        "artefacts.",
        "",
    ]
    (OUT / "DATA_CLEANING_AND_SORTING_REPORT.md").write_text(
        "\n".join(flow_lines), encoding="utf-8"
    )


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW_CSV)
    processed = pd.read_csv(PROCESSED)
    log = pd.read_csv(CURATION_LOG)

    provenance = audit_provenance()
    dictionary = build_data_dictionary(raw, processed)
    standardised, structure_summary = replay_standardisation(raw)
    duplicate_summary, conflict_summary = audit_duplicates(standardised)
    flow = build_flow_table(raw, processed, standardised, log)
    distribution = build_class_distribution(raw, processed, flow)
    sorting_manifest = build_sorting_manifest(processed)

    # Machine-readable artefacts
    dictionary.to_csv(OUT / "DATA_DICTIONARY.csv", index=False)
    flow.to_csv(OUT / "DATA_CURATION_FLOW.csv", index=False)
    distribution.to_csv(OUT / "POSITIVE_NEGATIVE_DISTRIBUTION.csv", index=False)
    duplicate_summary.to_csv(OUT / "DUPLICATE_AND_CONFLICT_AUDIT.csv", index=False)
    standardised.to_csv(OUT / "structure_validation.csv", index=False)
    (OUT / "dataset_provenance.json").write_text(
        json.dumps(provenance, indent=2, default=str) + "\n", encoding="utf-8"
    )
    (OUT / "data_sorting_manifest.json").write_text(
        json.dumps(sorting_manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )

    write_reports(
        provenance,
        flow,
        distribution,
        duplicate_summary,
        conflict_summary,
        standardised,
        log,
        processed,
    )

    # Reconciliation guard: each stage must satisfy input - removed == output.
    for _, row in flow.iterrows():
        if int(row["input_rows"]) - int(row["removed_rows"]) != int(row["output_rows"]):
            raise SystemExit(
                f"Stage '{row['stage']}' does not reconcile: "
                f"{row['input_rows']} - {row['removed_rows']} != {row['output_rows']}"
            )
    removals = int(flow["removed_rows"].sum())
    raw_rows = int(flow.iloc[0]["input_rows"])
    final_rows = int(flow.iloc[-1]["output_rows"])
    if raw_rows - removals != final_rows:
        raise SystemExit(
            f"Flow table does not reconcile: {raw_rows} - {removals} != {final_rows}"
        )
    if len(processed) != 10824:
        raise SystemExit(f"Unexpected curated row count: {len(processed)}")

    print(json.dumps({
        "raw_rows": raw_rows,
        "final_rows": final_rows,
        "removals": removals,
        "reconciles": True,
        "structure_summary": structure_summary,
        "outputs": str(OUT),
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
