"""Shared read-only data checks for the hERG-LTN reproduction."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "experiments" / "herg_ltn_replication" / "data"
RESULTS_ROOT = REPO_ROOT / "results" / "herg_ltn_replication"
PUBLISHED_CLASS_MAP = {"blocks": 1, "non-blocks": 0}
PUBLISHED_SOURCE_COUNTS = {
    "ChEMBL": (5460, 6320),
    "hERG-Karim": (2628, 2469),
    "BindingDB": (952, 955),
    "PubChem": (719, 749),
    "hERG Blockers": (65, 88),
    "GTP": (2, 2),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def normalize_for_comparison(values: pd.Series) -> pd.Series:
    return values.map(lambda value: "" if pd.isna(value) else str(value))


def map_published_labels(labels: pd.Series) -> pd.Series:
    mapped = labels.map(PUBLISHED_CLASS_MAP)
    if mapped.isna().any():
        unknown = sorted({str(value) for value in labels[mapped.isna()].dropna().unique()})
        raise ValueError(f"Unknown or missing published class labels: {unknown}")
    return mapped.astype("int8")


def molecule_identity(smiles: Any) -> dict[str, Any]:
    if not isinstance(smiles, str) or not smiles.strip():
        return {"valid": False, "canonical_smiles": None, "inchikey": None, "parent_key": None}
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return {"valid": False, "canonical_smiles": None, "inchikey": None, "parent_key": None}
    with rdBase.BlockLogs():
        canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        inchikey = Chem.MolToInchiKey(molecule)
    return {
        "valid": True,
        "canonical_smiles": canonical,
        "inchikey": inchikey or None,
        "parent_key": inchikey.split("-")[0] if inchikey else None,
    }


def morgan_fingerprints(smiles_values: list[str], radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    fingerprints: list[np.ndarray] = []
    with rdBase.BlockLogs():
        for index, smiles in enumerate(smiles_values):
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                raise ValueError(f"Invalid SMILES at row {index}")
            fingerprint = AllChem.GetMorganFingerprintAsBitVect(molecule, radius, n_bits)
            fingerprints.append(np.asarray(fingerprint, dtype=np.uint8))
    return np.vstack(fingerprints)


def compare_metadata(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    field_pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    mismatches: dict[str, int] = {}
    if len(actual) != len(expected):
        return {"row_count_match": False, "fields": {}, "mismatch_rows": None}
    for actual_name, expected_name in field_pairs:
        left = normalize_for_comparison(actual[actual_name].reset_index(drop=True))
        right = normalize_for_comparison(expected[expected_name].reset_index(drop=True))
        mismatches[actual_name] = int(left.ne(right).sum())
    return {
        "row_count_match": True,
        "fields": mismatches,
        "mismatch_rows": int(
            pd.concat(
                [
                    normalize_for_comparison(actual[left].reset_index(drop=True)).ne(
                        normalize_for_comparison(expected[right].reset_index(drop=True))
                    )
                    for left, right in field_pairs
                ],
                axis=1,
            ).any(axis=1).sum()
        ),
    }


def inspect_parquet(path: Path, metadata_fields: list[str] | None = None) -> dict[str, Any]:
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    names = schema.names
    vector_column = next((name for name in ("Embeddings", "emb", "element") if name in names), None)
    vector_dimension = None
    vector_nulls = 0
    vector_value_nulls = 0
    finite_values = True
    if vector_column:
        column_index = names.index(vector_column)
        for batch in parquet.iter_batches(columns=[vector_column], batch_size=256):
            values = batch.column(0)
            vector_nulls += values.null_count
            lengths = pc.list_value_length(values).to_numpy(zero_copy_only=False)
            non_null_lengths = lengths[~np.isnan(lengths)]
            if non_null_lengths.size:
                current_dimensions = np.unique(non_null_lengths)
                if current_dimensions.size != 1:
                    vector_dimension = "inconsistent"
                elif vector_dimension is None:
                    vector_dimension = int(current_dimensions[0])
                elif vector_dimension != int(current_dimensions[0]):
                    vector_dimension = "inconsistent"
            flat_values = pc.list_flatten(values)
            vector_value_nulls += flat_values.null_count
            if flat_values.null_count == 0:
                numeric_values = flat_values.to_numpy(zero_copy_only=False)
                if not np.isfinite(numeric_values).all():
                    finite_values = False
    selected_metadata = metadata_fields or [name for name in names if name != vector_column]
    metadata = pq.read_table(path, columns=selected_metadata).to_pandas() if selected_metadata else pd.DataFrame()
    return {
        "rows": parquet.metadata.num_rows,
        "columns": names,
        "vector_column": vector_column,
        "vector_dimension": vector_dimension,
        "vector_nulls": vector_nulls,
        "vector_value_nulls": vector_value_nulls,
        "finite_vectors": finite_values,
        "metadata": metadata,
    }


def inspect_npz_without_unpickling(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.endswith(".npy"):
                continue
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError(f"Unsupported NPY header version {version} in {member}")
            entries.append(
                {
                    "member": member,
                    "shape": list(shape),
                    "dtype": str(dtype),
                    "contains_object_dtype": bool(dtype.hasobject),
                    "payload_loaded": False,
                }
            )
    return entries
