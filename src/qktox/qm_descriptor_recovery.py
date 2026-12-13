"""Auditable ETKDG recovery and consolidation for failed xTB descriptors."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from qktox.qm_descriptors import (
    QMCalculationError,
    XTBRunSettings,
    _geometry_seed,
    calculate_xtb_descriptors_from_geometry,
)


QM_DESCRIPTOR_COLUMNS = (
    "total_energy_hartree",
    "total_energy_hartree_per_heavy_atom",
    "homo_ev",
    "lumo_ev",
    "homo_lumo_gap_ev",
    "molecular_dipole_debye",
    "molecular_polarizability_au",
)
RECOVERY_STRATEGY_VERSION = "etkdg-recovery-v6"
MAX_EMBED_ITERATIONS = 1200
RANDOM_COORDINATE_MAX_ITERATIONS = 300
SEEDS_PER_FALLBACK = 1
MAX_FORCE_FIELD_ITERATIONS = 1000
NONBONDED_VDW_OVERLAP_ANGSTROM = 0.8
XTB_START_OVERLAP_ALLOWANCE_ANGSTROM = 1.1
MIN_NONBONDED_GRAPH_DISTANCE = 4


class RecoveryAttemptsError(QMCalculationError):
    """All deterministic geometry or xTB recovery attempts failed."""

    def __init__(self, molecule_id: str, attempts: list[dict[str, Any]]) -> None:
        self.attempts = attempts
        super().__init__(
            f"{molecule_id}: all {len(attempts)} deterministic recovery attempts failed"
        )


def audit_failed_molecules(
    processed_path: Path,
    failure_path: Path,
    coverage_plan_path: Path,
) -> list[dict[str, Any]]:
    """Verify failed IDs, original structures, chemistry, and split membership."""
    processed = pd.read_csv(processed_path, dtype={"smiles": str})
    failures = pd.read_csv(
        failure_path,
        dtype={"mol_id": str, "smiles_sha256": str},
    )
    run_state = json.loads(coverage_plan_path.read_text(encoding="utf-8"))
    plan = run_state.get("coverage_plan")
    if not isinstance(plan, dict):
        raise ValueError("coverage plan has no coverage_plan mapping")
    memberships = plan.get("partition_memberships")
    if not isinstance(memberships, dict):
        raise ValueError("coverage plan has no partition membership mapping")
    plan_checksums = run_state.get("structure_checksums")
    if not isinstance(plan_checksums, dict):
        raise ValueError("coverage plan has no structure checksum mapping")
    required_failure_columns = {
        "mol_id",
        "row_index",
        "smiles_sha256",
        "error",
    }
    if not required_failure_columns.issubset(failures.columns):
        raise ValueError("failure log is missing required identity or error columns")
    if "smiles" not in processed.columns:
        raise ValueError("curated dataset is missing the smiles column")
    if failures["mol_id"].isna().any() or failures["mol_id"].duplicated().any():
        raise ValueError("failure log molecule IDs must be non-empty and unique")

    inventory = []
    for failure in failures.to_dict(orient="records"):
        molecule_id = str(failure["mol_id"])
        row_index = _row_index(molecule_id)
        if int(failure["row_index"]) != row_index:
            raise ValueError(f"{molecule_id}: failure row index disagrees with molecule ID")
        if row_index >= len(processed):
            raise ValueError(f"{molecule_id}: row index is outside the curated dataset")
        smiles = str(processed.iloc[row_index]["smiles"])
        expected_checksum = hashlib.sha256(smiles.encode("utf-8")).hexdigest()
        checksum_matches = expected_checksum == str(failure["smiles_sha256"]).lower()
        if not checksum_matches:
            raise ValueError(f"{molecule_id}: failure-log SMILES checksum mismatch")
        if expected_checksum != str(plan_checksums.get(molecule_id, "")).lower():
            raise ValueError(f"{molecule_id}: coverage-plan SMILES checksum mismatch")
        if molecule_id not in memberships:
            raise ValueError(f"{molecule_id}: molecule is not in the frozen coverage plan")

        molecule, sanitization, chemistry_problems = _parse_curated_molecule(smiles)
        if molecule is None:
            formal_charge = None
            stereocenters: list[tuple[int, str]] = []
            stereo_bonds: list[dict[str, Any]] = []
            mmff_supported = False
            valence_summary = "RDKit sanitization failed"
        else:
            formal_charge = int(Chem.GetFormalCharge(molecule))
            stereocenters = [
                (int(index), str(label))
                for index, label in Chem.FindMolChiralCenters(
                    molecule,
                    includeUnassigned=True,
                    includeCIP=True,
                )
            ]
            stereo_bonds = _stereo_bond_summary(molecule)
            hydrogenated = Chem.AddHs(Chem.Mol(molecule))
            mmff_supported = bool(AllChem.MMFFHasAllMoleculeParams(hydrogenated))
            valences = [
                f"{atom.GetIdx()}:{atom.GetSymbol()}={atom.GetTotalValence()}"
                for atom in molecule.GetAtoms()
            ]
            valence_summary = ";".join(valences)

        error = str(failure["error"])
        failure_stage = (
            "conformer_generation"
            if "conformer generation failed" in error.lower()
            else "original_calculation"
        )
        inventory.append(
            {
                "mol_id": molecule_id,
                "row_index": row_index,
                "original_smiles": smiles,
                "smiles_sha256": expected_checksum,
                "checksum_matches": checksum_matches,
                "coverage_memberships": json.dumps(memberships[molecule_id]),
                "original_failure_stage": failure_stage,
                "original_error": error,
                "rdkit_sanitized": sanitization == "SANITIZE_NONE",
                "sanitization_result": sanitization,
                "chemistry_problems": json.dumps(chemistry_problems),
                "formal_charge": formal_charge,
                "atom_valences": valence_summary,
                "stereocenters": json.dumps(stereocenters),
                "stereo_bonds": json.dumps(stereo_bonds),
                "mmff_atom_types_supported": mmff_supported,
            }
        )
    return inventory


def iter_recovery_conformers(
    molecule_id: str,
    smiles: str,
    seed: int,
) -> Iterator[tuple[Chem.Mol | None, dict[str, Any]]]:
    """Yield deterministic ETKDG candidates in the declared recovery order."""
    source, sanitization, problems = _parse_curated_molecule(smiles)
    if source is None or sanitization != "SANITIZE_NONE":
        raise QMCalculationError(
            f"{molecule_id}: curated SMILES is not RDKit-sanitizable: {problems}"
        )
    original_charge = int(Chem.GetFormalCharge(source))
    expected_smiles = Chem.MolToSmiles(
        source,
        canonical=True,
        isomericSmiles=True,
    )
    hydrogenated = Chem.AddHs(source)
    original_seed = _geometry_seed(seed, molecule_id, smiles)
    strategies = (
        ("etkdg_v3_original", "ETKDGv3", (original_seed,), False, 0, True, False, 2.0),
        (
            "etkdg_v3_more_iterations",
            "ETKDGv3",
            _stage_seeds(seed, molecule_id, smiles, "v3_more_iterations"),
            False,
            MAX_EMBED_ITERATIONS,
            True,
            False,
            2.0,
        ),
        (
            "etkdg_v3_random_coordinates",
            "ETKDGv3",
            _stage_seeds(seed, molecule_id, smiles, "v3_random_coordinates"),
            True,
            RANDOM_COORDINATE_MAX_ITERATIONS,
            False,
            True,
            5.0,
        ),
        (
            "etkdg_v2_alternative",
            "ETKDGv2",
            _stage_seeds(seed, molecule_id, smiles, "v2_alternative"),
            False,
            MAX_EMBED_ITERATIONS,
            True,
            False,
            2.0,
        ),
    )

    for (
        strategy,
        method,
        seeds,
        random_coordinates,
        max_iterations,
        enforce_chirality,
        ignore_smoothing_failures,
        box_size_mult,
    ) in strategies:
        for seed_index, geometry_seed in enumerate(seeds):
            parameters = (
                AllChem.ETKDGv3() if method == "ETKDGv3" else AllChem.ETKDGv2()
            )
            parameters.randomSeed = geometry_seed
            parameters.numThreads = 1
            parameters.enforceChirality = enforce_chirality
            parameters.ignoreSmoothingFailures = ignore_smoothing_failures
            parameters.boxSizeMult = box_size_mult
            if max_iterations:
                parameters.maxIterations = max_iterations
            if random_coordinates:
                parameters.useRandomCoords = True
            attempt = {
                "strategy": strategy,
                "embedding_method": method,
                "seed": geometry_seed,
                "seed_index": seed_index,
                "max_iterations": max_iterations,
                "random_coordinates": random_coordinates,
                "enforce_chirality_during_embedding": enforce_chirality,
                "ignore_smoothing_failures": ignore_smoothing_failures,
                "box_size_mult": box_size_mult,
                "status": "embedding_failed",
            }
            candidate = Chem.Mol(hydrogenated)
            try:
                conformer_id = AllChem.EmbedMolecule(candidate, parameters)
            except (RuntimeError, ValueError) as exc:
                attempt["error"] = f"{type(exc).__name__}: {exc}"
                yield None, attempt
                continue
            if conformer_id < 0:
                yield None, attempt
                continue
            candidate.SetProp("_recovery_input_smiles", expected_smiles)
            if int(Chem.GetFormalCharge(candidate)) != original_charge:
                attempt["status"] = "rejected_charge_changed"
                yield None, attempt
                continue
            if not _stereochemistry_matches(source, candidate):
                attempt["status"] = "rejected_stereochemistry_changed"
                yield None, attempt
                continue
            start_quality, start_reason = geometry_quality(
                candidate,
                overlap_allowance_angstrom=XTB_START_OVERLAP_ALLOWANCE_ANGSTROM,
            )
            if not start_quality:
                attempt["status"] = "rejected_unreasonable_geometry"
                attempt["geometry_error"] = start_reason
                yield None, attempt
                continue
            attempt["initial_geometry_quality"] = start_reason
            attempt["status"] = "embedded"
            yield candidate, attempt


def geometry_quality(
    molecule: Chem.Mol,
    *,
    overlap_allowance_angstrom: float = NONBONDED_VDW_OVERLAP_ANGSTROM,
) -> tuple[bool, str]:
    """Reject non-finite geometries and severe nonbonded heavy-atom overlaps."""
    if molecule.GetNumConformers() != 1:
        return False, "expected exactly one conformer"
    conformer = molecule.GetConformer()
    coordinates = np.asarray(conformer.GetPositions(), dtype=np.float64)
    if coordinates.shape != (molecule.GetNumAtoms(), 3) or not np.isfinite(
        coordinates
    ).all():
        return False, "coordinates are not finite or aligned with atoms"

    topology = Chem.GetDistanceMatrix(molecule)
    periodic_table = Chem.GetPeriodicTable()
    clashes = []
    heavy_atoms = [
        atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1
    ]
    for left_offset, left in enumerate(heavy_atoms):
        for right in heavy_atoms[left_offset + 1 :]:
            if topology[left.GetIdx(), right.GetIdx()] < MIN_NONBONDED_GRAPH_DISTANCE:
                continue
            left_radius = float(periodic_table.GetRvdw(left.GetAtomicNum()))
            right_radius = float(periodic_table.GetRvdw(right.GetAtomicNum()))
            if left_radius <= 0 or right_radius <= 0:
                continue
            distance = float(
                np.linalg.norm(coordinates[left.GetIdx()] - coordinates[right.GetIdx()])
            )
            minimum = max(
                0.5,
                left_radius + right_radius - overlap_allowance_angstrom,
            )
            if distance < minimum:
                clashes.append(
                    f"{left.GetIdx()}-{right.GetIdx()}:{distance:.3f}<{minimum:.3f}"
                )
    if clashes:
        return False, "nonbonded heavy-atom overlap: " + ",".join(clashes[:10])
    return True, "finite; no severe nonbonded heavy-atom overlaps"


def recover_molecule(
    molecule_id: str,
    smiles: str,
    settings: XTBRunSettings,
    seed: int,
) -> dict[str, Any]:
    """Try conformer recovery strategies until one passes xTB and identity checks."""
    source, sanitization, problems = _parse_curated_molecule(smiles)
    if source is None or sanitization != "SANITIZE_NONE":
        raise QMCalculationError(
            f"{molecule_id}: curated SMILES is not RDKit-sanitizable: {problems}"
        )
    expected_charge = int(Chem.GetFormalCharge(source))
    expected_smiles = Chem.MolToSmiles(source, canonical=True, isomericSmiles=True)
    expected_heavy_atoms = int(source.GetNumHeavyAtoms())
    expected_atom_count = int(Chem.AddHs(Chem.Mol(source)).GetNumAtoms())
    attempts: list[dict[str, Any]] = []

    for candidate, attempt in iter_recovery_conformers(molecule_id, smiles, seed):
        attempts.append(attempt)
        if candidate is None:
            continue
        before_force_field = Chem.Mol(candidate)
        force_field = _optimize_force_field(candidate)
        force_field["specified_stereochemistry_preserved"] = (
            _stereochemistry_matches(source, candidate)
        )
        if not force_field["specified_stereochemistry_preserved"]:
            candidate = before_force_field
            force_field["optimized_geometry_rejected"] = (
                "force-field optimization changed specified stereochemistry"
            )
        attempt["force_field"] = force_field
        reasonable, reason = geometry_quality(
            candidate,
            overlap_allowance_angstrom=XTB_START_OVERLAP_ALLOWANCE_ANGSTROM,
        )
        force_field["geometry_quality"] = reason
        force_field["can_proceed_to_xtb"] = reasonable
        if not reasonable:
            attempt["status"] = "rejected_after_force_field"
            continue

        geometry = Chem.MolToXYZBlock(candidate, confId=0)
        metadata = {
            "input_canonical_isomeric_smiles": expected_smiles,
            "formal_charge": expected_charge,
            "heavy_atom_count": expected_heavy_atoms,
            "atom_count_with_hydrogens": expected_atom_count,
            "geometry_method": attempt["strategy"],
            "geometry_seed": int(attempt["seed"]),
            "conformer_count": 1,
            "additional_protonation_or_tautomerization": False,
        }
        try:
            result = calculate_xtb_descriptors_from_geometry(
                molecule_id,
                geometry,
                metadata,
                settings,
            )
        except (QMCalculationError, OSError, ValueError) as exc:
            attempt["status"] = "xtb_failed"
            attempt["error"] = f"{type(exc).__name__}: {exc}"
            continue

        optimized = _molecule_with_xyz(candidate, result["optimized_geometry_xyz"])
        if optimized is None:
            attempt["status"] = "rejected_xtb_atom_order"
            _record_xtb_attempt(attempt, result)
            continue
        if int(Chem.GetFormalCharge(optimized)) != expected_charge:
            attempt["status"] = "rejected_xtb_charge_changed"
            _record_xtb_attempt(attempt, result)
            continue
        if not _stereochemistry_matches(source, optimized):
            attempt["status"] = "rejected_xtb_stereochemistry_changed"
            _record_xtb_attempt(attempt, result)
            continue
        final_reasonable, final_reason = geometry_quality(optimized)
        if not final_reasonable:
            attempt["status"] = "rejected_xtb_unreasonable_geometry"
            attempt["geometry_error"] = final_reason
            _record_xtb_attempt(attempt, result)
            continue
        if int(result["formal_charge"]) != expected_charge:
            raise QMCalculationError(
                f"{molecule_id}: xTB charge differs from the curated molecule"
            )
        if int(result["heavy_atom_count"]) != expected_heavy_atoms:
            raise QMCalculationError(
                f"{molecule_id}: xTB heavy-atom count differs from the curated molecule"
            )
        if int(result["atom_count_with_hydrogens"]) != expected_atom_count:
            raise QMCalculationError(
                f"{molecule_id}: xTB atom count differs from the curated molecule"
            )
        descriptors = result.get("descriptors")
        if not isinstance(descriptors, dict) or set(descriptors) != set(
            QM_DESCRIPTOR_COLUMNS
        ):
            raise QMCalculationError(
                f"{molecule_id}: xTB returned an unexpected descriptor schema"
            )
        if not all(math.isfinite(float(value)) for value in descriptors.values()):
            raise QMCalculationError(f"{molecule_id}: recovered descriptors are non-finite")
        attempt["status"] = "recovered"
        return {
            **result,
            "descriptors": {key: float(value) for key, value in descriptors.items()},
            "recovery_strategy": attempt["strategy"],
            "recovery_attempt_count": len(attempts),
            "recovery_attempts": attempts,
            "force_field": force_field,
            "input_smiles_sha256": hashlib.sha256(smiles.encode("utf-8")).hexdigest(),
            "optimized_stereochemistry_verified": True,
            "optimized_geometry_quality": final_reason,
        }
    raise RecoveryAttemptsError(molecule_id, attempts)


def recovery_cache_identity(
    molecule_id: str,
    smiles: str,
    settings: XTBRunSettings,
    seed: int,
) -> dict[str, Any]:
    """Return all identity-affecting inputs for one recovery cache entry."""
    return {
        "schema_version": RECOVERY_STRATEGY_VERSION,
        "molecule_id": molecule_id,
        "smiles_sha256": hashlib.sha256(smiles.encode("utf-8")).hexdigest(),
        "recovery_seed": seed,
        "rdkit_version": rdBase.rdkitVersion,
        "xtb_version": settings.xtb_version,
        "xtb_executable_sha256": settings.executable_sha256,
        "gfn2_parameters_sha256": settings.gfn2_parameters_sha256,
        "optimization_level": settings.optimization_level,
        "timeout_seconds": settings.timeout_seconds,
        "embedding_stages": [
            "ETKDGv3 original parameters",
            f"ETKDGv3 maxIterations={MAX_EMBED_ITERATIONS}",
            (
                "ETKDGv3 random coordinates, chirality checked after embedding, "
                f"maxIterations={RANDOM_COORDINATE_MAX_ITERATIONS}"
            ),
            f"ETKDGv2 maxIterations={MAX_EMBED_ITERATIONS}",
        ],
        "seeds_per_fallback": SEEDS_PER_FALLBACK,
        "force_field": "MMFF94s when parameterized; otherwise supported UFF",
        "max_force_field_iterations": MAX_FORCE_FIELD_ITERATIONS,
        "nonbonded_heavy_atom_overlap_allowance_angstrom": (
            NONBONDED_VDW_OVERLAP_ANGSTROM
        ),
        "xtb_start_overlap_allowance_angstrom": XTB_START_OVERLAP_ALLOWANCE_ANGSTROM,
        "minimum_nonbonded_graph_distance": MIN_NONBONDED_GRAPH_DISTANCE,
    }


def read_recovery_cache(
    cache_path: Path,
    expected_identity: dict[str, Any],
) -> dict[str, Any] | None:
    """Load a completed cache record only when identity and values validate."""
    if not cache_path.is_file():
        return None
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    if payload.get("cache_identity") != expected_identity:
        raise ValueError(f"recovery cache identity mismatch: {cache_path}")
    result = payload.get("result")
    _validate_recovery_result(result, expected_identity)
    return result


def write_recovery_cache(
    cache_path: Path,
    identity: dict[str, Any],
    result: dict[str, Any],
) -> None:
    """Persist one validated recovery result atomically for resumable execution."""
    _validate_recovery_result(result, identity)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(
            {"cache_identity": identity, "result": result},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(cache_path)


def consolidate_descriptors(
    original: pd.DataFrame,
    recovered: pd.DataFrame,
    processed: pd.DataFrame,
    coverage_plan: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate identities, merge unique records, and audit required coverage."""
    required_identity = {"mol_id", "row_index", "smiles_sha256", "formal_charge"}
    for description, frame in (("original", original), ("recovered", recovered)):
        if not required_identity.issubset(frame.columns):
            raise ValueError(f"{description} descriptors are missing identity columns")
        if frame["mol_id"].isna().any() or frame["mol_id"].duplicated().any():
            raise ValueError(f"{description} descriptor molecule IDs must be unique")
    overlap = set(original["mol_id"]) & set(recovered["mol_id"])
    if overlap:
        raise ValueError(
            "recovered IDs conflict with original successes: "
            + ", ".join(sorted(overlap))
        )
    descriptor_columns = set(QM_DESCRIPTOR_COLUMNS)
    if not descriptor_columns.issubset(original.columns) or not descriptor_columns.issubset(
        recovered.columns
    ):
        raise ValueError("descriptor records do not contain the expected numerical fields")

    source = processed.copy()
    source["row_index"] = np.arange(len(source), dtype=np.int64)
    source["mol_id"] = [
        f"herg_karim_{index:06d}" for index in range(len(source))
    ]
    source["source_smiles_sha256"] = source["smiles"].map(
        lambda value: hashlib.sha256(str(value).encode("utf-8")).hexdigest()
    )
    source_by_id = source.set_index("mol_id")
    combined = pd.concat([original, recovered], ignore_index=True, sort=False)
    if combined["mol_id"].duplicated().any():
        raise ValueError("consolidated candidate contains duplicate molecule IDs")
    for row in combined.itertuples(index=False):
        molecule_id = str(row.mol_id)
        if molecule_id not in source_by_id.index:
            raise ValueError(f"{molecule_id}: consolidated ID is not in curated data")
        source_row = source_by_id.loc[molecule_id]
        if int(row.row_index) != int(source_row["row_index"]):
            raise ValueError(f"{molecule_id}: consolidated row index is incorrect")
        if str(row.smiles_sha256).lower() != str(
            source_row["source_smiles_sha256"]
        ).lower():
            raise ValueError(f"{molecule_id}: consolidated structure checksum mismatch")
        molecule = Chem.MolFromSmiles(str(source_row["smiles"]))
        if molecule is None or int(row.formal_charge) != int(Chem.GetFormalCharge(molecule)):
            raise ValueError(f"{molecule_id}: consolidated formal charge mismatch")
    numeric = combined.loc[:, list(QM_DESCRIPTOR_COLUMNS)].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("consolidated descriptors contain non-finite values")
    combined = combined.sort_values("row_index", kind="stable").reset_index(drop=True)

    plan = coverage_plan.get("coverage_plan", coverage_plan)
    successes = set(combined["mol_id"].astype(str))
    coverage_rows = []
    for split_name, split in plan["splits"].items():
        for size in plan["training_sizes"]:
            ids = [
                f"herg_karim_{int(index):06d}"
                for index in split["train_samples"][str(size)]
            ]
            coverage_rows.append(
                _coverage_record(split_name, f"train_{size}", ids, successes)
            )
        for partition in ("val", "test"):
            ids = list(split[partition])
            coverage_rows.append(
                _coverage_record(split_name, partition, ids, successes)
            )
    return combined, pd.DataFrame(coverage_rows)


def recovery_cache_key(identity: dict[str, Any]) -> str:
    """Return a stable digest for a recovery cache identity."""
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _validate_recovery_result(
    result: Any,
    identity: dict[str, Any],
) -> None:
    if not isinstance(result, dict):
        raise ValueError("recovery cache result must be a mapping")
    if result.get("input_smiles_sha256") != identity["smiles_sha256"]:
        raise ValueError("recovery cache structure checksum mismatch")
    if result.get("formal_charge") is None or result.get("geometry_method") is None:
        raise ValueError("recovery cache identity metadata is incomplete")
    descriptors = result.get("descriptors")
    if not isinstance(descriptors, dict) or set(descriptors) != set(
        QM_DESCRIPTOR_COLUMNS
    ):
        raise ValueError("recovery cache descriptor schema mismatch")
    if not all(math.isfinite(float(value)) for value in descriptors.values()):
        raise ValueError("recovery cache contains non-finite descriptors")
    geometry = result.get("optimized_geometry_xyz")
    if not isinstance(geometry, str) or not geometry.strip():
        raise ValueError("recovery cache optimized geometry is missing")
    checksum = hashlib.sha256(geometry.encode("utf-8")).hexdigest()
    if result.get("optimized_geometry_sha256") != checksum:
        raise ValueError("recovery cache geometry checksum mismatch")
    if result.get("optimized_stereochemistry_verified") is not True:
        raise ValueError("recovery cache stereochemistry has not been verified")


def _coverage_record(
    split_name: str,
    partition: str,
    required_ids: list[str],
    successes: set[str],
) -> dict[str, Any]:
    missing = sorted(set(required_ids) - successes)
    return {
        "split": split_name,
        "partition": partition,
        "required_molecules": len(required_ids),
        "covered_molecules": len(required_ids) - len(missing),
        "missing_count": len(missing),
        "complete": not missing,
        "missing_mol_ids": json.dumps(missing),
    }


def _record_xtb_attempt(
    attempt: dict[str, Any],
    result: dict[str, Any],
) -> None:
    attempt["xtb_result_rejected"] = {
        "calculation_seconds": result["calculation_seconds"],
        "optimized_geometry_sha256": result["optimized_geometry_sha256"],
        "descriptors": result["descriptors"],
        "xtb_stdout": result["xtb_stdout"],
        "xtb_stderr": result["xtb_stderr"],
    }


def _parse_curated_molecule(
    smiles: str,
) -> tuple[Chem.Mol | None, str, list[str]]:
    molecule = Chem.MolFromSmiles(smiles, sanitize=False)
    if molecule is None:
        return None, "SANITIZE_FAILED_PARSE", ["RDKit could not parse SMILES"]
    result = Chem.SanitizeMol(molecule, catchErrors=True)
    problems = [
        str(problem)
        for problem in Chem.DetectChemistryProblems(molecule)
    ]
    return molecule, str(result), problems


def _stereo_bond_summary(molecule: Chem.Mol) -> list[dict[str, Any]]:
    result = []
    for bond in molecule.GetBonds():
        stereo = bond.GetStereo()
        if stereo != Chem.rdchem.BondStereo.STEREONONE:
            result.append(
                {
                    "bond_index": int(bond.GetIdx()),
                    "atoms": [int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())],
                    "stereo": str(stereo),
                }
            )
    return result


def _stereochemistry_matches(source: Chem.Mol, candidate: Chem.Mol) -> bool:
    source_centers = {
        int(index): str(label)
        for index, label in Chem.FindMolChiralCenters(
            source,
            includeUnassigned=True,
            includeCIP=True,
        )
        if label != "?"
    }
    geometry = Chem.Mol(candidate)
    try:
        Chem.AssignAtomChiralTagsFromStructure(
            geometry,
            confId=0,
            replaceExistingTags=True,
        )
        Chem.AssignStereochemistryFrom3D(
            geometry,
            confId=0,
            replaceExistingTags=True,
        )
    except (RuntimeError, ValueError):
        return False
    geometry_centers = {
        int(index): str(label)
        for index, label in Chem.FindMolChiralCenters(
            geometry,
            includeUnassigned=True,
            includeCIP=True,
        )
    }
    if any(geometry_centers.get(index) != label for index, label in source_centers.items()):
        return False
    source_bonds = {
        int(bond.GetIdx()): bond.GetStereo()
        for bond in source.GetBonds()
        if bond.GetStereo()
        in {Chem.rdchem.BondStereo.STEREOE, Chem.rdchem.BondStereo.STEREOZ}
    }
    return all(
        geometry.GetBondWithIdx(index).GetStereo() == stereo
        for index, stereo in source_bonds.items()
    )


def _optimize_force_field(molecule: Chem.Mol) -> dict[str, Any]:
    """Use only parameterized force fields; report failures without forcing types."""
    report: dict[str, Any] = {
        "mmff94s_supported": False,
        "mmff94s_status": "not_attempted",
        "uff_supported": False,
        "uff_status": "not_attempted",
        "selected_force_field": None,
        "converged": False,
    }
    if AllChem.MMFFHasAllMoleculeParams(molecule):
        report["mmff94s_supported"] = True
        try:
            status = int(
                AllChem.MMFFOptimizeMolecule(
                    molecule,
                    maxIters=MAX_FORCE_FIELD_ITERATIONS,
                    mmffVariant="MMFF94s",
                )
            )
            report["mmff94s_status"] = "converged" if status == 0 else f"status_{status}"
            if status == 0:
                report["selected_force_field"] = "MMFF94s"
                report["converged"] = True
                return report
        except (RuntimeError, ValueError) as exc:
            report["mmff94s_status"] = f"{type(exc).__name__}: {exc}"
    else:
        report["mmff94s_status"] = "unsupported_atom_types"

    report["uff_supported"] = bool(AllChem.UFFHasAllMoleculeParams(molecule))
    if not report["uff_supported"]:
        report["uff_status"] = "unsupported_atom_types"
        return report
    try:
        status = int(
            AllChem.UFFOptimizeMolecule(
                molecule,
                maxIters=MAX_FORCE_FIELD_ITERATIONS,
            )
        )
        report["uff_status"] = "converged" if status == 0 else f"status_{status}"
        if status == 0:
            report["selected_force_field"] = "UFF"
            report["converged"] = True
    except (RuntimeError, ValueError) as exc:
        report["uff_status"] = f"{type(exc).__name__}: {exc}"
    return report


def _molecule_with_xyz(molecule: Chem.Mol, xyz: str) -> Chem.Mol | None:
    lines = xyz.splitlines()
    try:
        atom_count = int(lines[0].strip())
    except (IndexError, ValueError):
        return None
    if atom_count != molecule.GetNumAtoms() or len(lines) < atom_count + 2:
        return None
    coordinates = []
    symbols = []
    try:
        for line in lines[2 : atom_count + 2]:
            fields = line.split()
            if len(fields) < 4:
                return None
            symbols.append(fields[0].capitalize())
            coordinates.append([float(value) for value in fields[1:4]])
    except ValueError:
        return None
    expected_symbols = [atom.GetSymbol() for atom in molecule.GetAtoms()]
    values = np.asarray(coordinates, dtype=np.float64)
    if symbols != expected_symbols or not np.isfinite(values).all():
        return None
    result = Chem.Mol(molecule)
    result.RemoveAllConformers()
    conformer = Chem.Conformer(result.GetNumAtoms())
    for index, point in enumerate(values):
        conformer.SetAtomPosition(index, point.tolist())
    result.AddConformer(conformer, assignId=True)
    return result


def _stage_seeds(
    seed: int,
    molecule_id: str,
    smiles: str,
    stage: str,
) -> tuple[int, ...]:
    seeds = []
    for attempt_index in range(SEEDS_PER_FALLBACK):
        digest = hashlib.sha256(
            f"{seed}:{molecule_id}:{smiles}:{stage}:{attempt_index}".encode("utf-8")
        ).digest()
        seeds.append(int.from_bytes(digest[:4], "big") & 0x7FFFFFFF or 1)
    return tuple(seeds)


def _row_index(molecule_id: str) -> int:
    prefix, row = molecule_id.rsplit("_", 1)
    if prefix != "herg_karim" or len(row) != 6 or not row.isdigit():
        raise ValueError(f"unexpected molecule ID: {molecule_id}")
    return int(row)
