"""Generate isolated structural feature artifacts for classical benchmarks."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import MACCSkeys, Descriptors, rdFingerprintGenerator


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def calculate_structural_features(
    smiles: Sequence[str],
    molecule_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """Calculate ECFP4, all RDKit 2D descriptors, and MACCS without fitting."""
    if len(smiles) != len(molecule_ids):
        raise ValueError("SMILES and molecule-ID counts differ")
    molecules = [Chem.MolFromSmiles(value) for value in smiles]
    invalid = [
        molecule_ids[index]
        for index, molecule in enumerate(molecules)
        if molecule is None
    ]
    if invalid:
        raise ValueError(f"Invalid curated SMILES for molecule IDs: {invalid}")

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=2048,
        includeChirality=True,
    )
    fingerprints = np.zeros((len(molecules), 2048), dtype=np.uint8)
    maccs = np.zeros((len(molecules), 167), dtype=np.uint8)
    descriptor_functions = tuple(Descriptors.descList)
    descriptor_names = tuple(name for name, _ in descriptor_functions)
    descriptors = np.empty((len(molecules), len(descriptor_functions)), dtype=np.float32)

    for row_index, molecule in enumerate(molecules):
        if molecule is None:
            raise RuntimeError("Validated molecule list unexpectedly contains None")
        DataStructs.ConvertToNumpyArray(
            generator.GetFingerprint(molecule),
            fingerprints[row_index],
        )
        DataStructs.ConvertToNumpyArray(
            MACCSkeys.GenMACCSKeys(molecule),
            maccs[row_index],
        )
        descriptors[row_index] = [
            function(molecule) for _, function in descriptor_functions
        ]
    descriptors[~np.isfinite(descriptors)] = np.nan
    return fingerprints, descriptors, maccs, descriptor_names


def _verify_existing_output(output_dir: Path, input_sha256: str) -> dict[str, Any]:
    manifest_path = output_dir / "feature_manifest.json"
    arrays_path = output_dir / "feature_arrays.npz"
    metadata_path = output_dir / "molecule_metadata.csv"
    if not manifest_path.is_file() or not arrays_path.is_file() or not metadata_path.is_file():
        raise FileExistsError(
            f"Incomplete feature output already exists and will not be overwritten: {output_dir}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["input_sha256"]["processed_dataset"] != input_sha256:
        raise ValueError(f"Existing feature output has different source data: {output_dir}")
    if _sha256(arrays_path) != manifest["output_sha256"]["feature_arrays"]:
        raise ValueError(f"Existing feature array checksum mismatch: {arrays_path}")
    if _sha256(metadata_path) != manifest["output_sha256"]["molecule_metadata"]:
        raise ValueError(f"Existing metadata checksum mismatch: {metadata_path}")
    with np.load(arrays_path, allow_pickle=False) as archive:
        if archive["mol_ids"].astype(str).tolist() != manifest["mol_ids"]:
            raise ValueError(f"Existing feature IDs do not match manifest: {arrays_path}")
    return manifest


def generate_classical_features(
    root: Path,
    processed_file: Path | None = None,
    dataset_key: str = "herg_karim",
) -> dict[str, Any]:
    """Create new, versioned feature outputs without changing source datasets."""
    root = root.resolve()
    source_path = processed_file or root / "data" / "processed" / f"{dataset_key}.csv"
    if not source_path.is_absolute():
        source_path = root / source_path
    if not source_path.is_file():
        raise FileNotFoundError(f"Processed source dataset does not exist: {source_path}")
    input_sha = _sha256(source_path)
    source = pd.read_csv(
        source_path,
        usecols=["orig_id", "smiles", "scaffold"],
        dtype={"orig_id": str, "smiles": str, "scaffold": str},
    )
    if source["smiles"].isna().any():
        raise ValueError(f"{source_path}: curated SMILES contain missing values")
    molecule_ids = [f"{dataset_key}_{index:06d}" for index in range(len(source))]
    output_parent = (
        root / "results" / "paper_replication" / "classical" / "features" / dataset_key
    )
    output_parent.mkdir(parents=True, exist_ok=True)
    version_tag = rdBase.rdkitVersion.replace(".", "")
    output_dir = output_parent / f"rdkit_{version_tag}_{input_sha[:10]}"
    if output_dir.exists():
        try:
            manifest = _verify_existing_output(output_dir, input_sha)
            return {"output_dir": output_dir, "manifest": manifest, "reused": True}
        except FileExistsError:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            output_dir = output_parent / f"rdkit_{version_tag}_{input_sha[:10]}_{stamp}"
            if output_dir.exists():
                raise FileExistsError(f"Refusing to overwrite feature output: {output_dir}")

    molecules_smiles = source["smiles"].astype(str).tolist()
    started = time.perf_counter()
    fingerprints, descriptors, maccs, descriptor_names = calculate_structural_features(
        molecules_smiles,
        molecule_ids,
    )
    output_dir.mkdir(parents=False, exist_ok=False)
    arrays_path = output_dir / "feature_arrays.npz"
    metadata_path = output_dir / "molecule_metadata.csv"
    np.savez_compressed(
        arrays_path,
        mol_ids=np.asarray(molecule_ids, dtype=str),
        ecfp4_2048=fingerprints,
        rdkit_2d=descriptors,
        maccs_167=maccs,
    )
    metadata = pd.DataFrame(
        {
            "row_index": np.arange(len(source), dtype=np.int64),
            "mol_id": molecule_ids,
            "orig_id": source["orig_id"].astype(str).to_numpy(),
            "smiles": molecules_smiles,
            "scaffold": source["scaffold"].to_numpy(),
        }
    )
    metadata.to_csv(metadata_path, index=False)
    manifest: dict[str, Any] = {
        "dataset_key": dataset_key,
        "source_processed_file": source_path.relative_to(root).as_posix()
        if source_path.is_relative_to(root)
        else str(source_path),
        "input_sha256": {"processed_dataset": input_sha},
        "row_count": len(source),
        "mol_ids": molecule_ids,
        "representations": {
            "ecfp4_2048": {
                "type": "Morgan/ECFP4",
                "radius": 2,
                "bits": 2048,
                "use_chirality": True,
                "shape": list(fingerprints.shape),
                "dtype": str(fingerprints.dtype),
            },
            "rdkit_2d": {
                "descriptor_names": list(descriptor_names),
                "shape": list(descriptors.shape),
                "dtype": str(descriptors.dtype),
                "missing_values": int(np.isnan(descriptors).sum()),
            },
            "maccs_167": {
                "type": "RDKit MACCS keys",
                "bits": 167,
                "shape": list(maccs.shape),
                "dtype": str(maccs.dtype),
            },
            "combined_ecfp4_rdkit_2d": {
                "definition": "column-wise concatenation of ecfp4_2048 and rdkit_2d",
                "dimensions": int(fingerprints.shape[1] + descriptors.shape[1]),
            },
        },
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "rdkit": rdBase.rdkitVersion,
        },
        "generation_seconds": time.perf_counter() - started,
        "output_sha256": {
            "feature_arrays": _sha256(arrays_path),
            "molecule_metadata": _sha256(metadata_path),
        },
        "outputs": {
            "feature_arrays": arrays_path.name,
            "molecule_metadata": metadata_path.name,
        },
    }
    (output_dir / "feature_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"output_dir": output_dir, "manifest": manifest, "reused": False}
