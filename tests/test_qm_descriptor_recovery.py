import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from rdkit import Chem


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import qktox.qm_descriptor_recovery as recovery
from qktox.qm_descriptor_recovery import (
    QM_DESCRIPTOR_COLUMNS,
    RecoveryAttemptsError,
    audit_failed_molecules,
    consolidate_descriptors,
    iter_recovery_conformers,
    read_recovery_cache,
    recovery_cache_key,
    recover_molecule,
    write_recovery_cache,
)


def _checksum(smiles: str) -> str:
    return hashlib.sha256(smiles.encode("utf-8")).hexdigest()


def _descriptor_row(mol_id: str, row_index: int, smiles: str) -> dict[str, object]:
    return {
        "mol_id": mol_id,
        "row_index": row_index,
        "smiles_sha256": _checksum(smiles),
        "formal_charge": int(Chem.GetFormalCharge(Chem.MolFromSmiles(smiles))),
        **{name: float(index) for index, name in enumerate(QM_DESCRIPTOR_COLUMNS)},
    }


def test_recovery_conformers_are_deterministic_and_preserve_stereo_and_charge():
    smiles = "F/C=C/[C@H](O)C"
    molecule_id = "herg_karim_000123"
    first = next(
        candidate
        for candidate, _ in iter_recovery_conformers(molecule_id, smiles, seed=29)
        if candidate is not None
    )
    second = next(
        candidate
        for candidate, _ in iter_recovery_conformers(molecule_id, smiles, seed=29)
        if candidate is not None
    )

    assert Chem.MolToXYZBlock(first) == Chem.MolToXYZBlock(second)
    assert recovery._stereochemistry_matches(Chem.MolFromSmiles(smiles), first)
    assert Chem.GetFormalCharge(first) == Chem.GetFormalCharge(
        Chem.MolFromSmiles(smiles)
    )
    assert first.GetNumAtoms() == Chem.AddHs(Chem.MolFromSmiles(smiles)).GetNumAtoms()


def test_failure_audit_verifies_row_id_smiles_checksum_charge_and_plan_membership(
    tmp_path: Path,
):
    smiles = "C[NH3+]"
    checksum = _checksum(smiles)
    pd.DataFrame({"smiles": [smiles]}).to_csv(tmp_path / "processed.csv", index=False)
    pd.DataFrame(
        [
            {
                "mol_id": "herg_karim_000000",
                "row_index": 0,
                "smiles_sha256": checksum,
                "error": "herg_karim_000000: ETKDGv3 conformer generation failed",
            }
        ]
    ).to_csv(tmp_path / "failures.csv", index=False)
    (tmp_path / "plan.json").write_text(
        json.dumps(
            {
                "coverage_plan": {
                    "partition_memberships": {
                        "herg_karim_000000": ["scaffold_r0:val"]
                    }
                },
                "structure_checksums": {"herg_karim_000000": checksum},
            }
        ),
        encoding="utf-8",
    )

    rows = audit_failed_molecules(
        tmp_path / "processed.csv",
        tmp_path / "failures.csv",
        tmp_path / "plan.json",
    )

    assert len(rows) == 1
    assert rows[0]["checksum_matches"] is True
    assert rows[0]["rdkit_sanitized"] is True
    assert rows[0]["formal_charge"] == 1
    assert rows[0]["original_failure_stage"] == "conformer_generation"
    assert rows[0]["coverage_memberships"] == '["scaffold_r0:val"]'


def test_failure_audit_rejects_smiles_checksum_mismatch(tmp_path: Path):
    pd.DataFrame({"smiles": ["C"]}).to_csv(tmp_path / "processed.csv", index=False)
    pd.DataFrame(
        [
            {
                "mol_id": "herg_karim_000000",
                "row_index": 0,
                "smiles_sha256": "0" * 64,
                "error": "ETKDGv3 conformer generation failed",
            }
        ]
    ).to_csv(tmp_path / "failures.csv", index=False)
    (tmp_path / "plan.json").write_text(
        json.dumps(
            {
                "coverage_plan": {
                    "partition_memberships": {"herg_karim_000000": ["scaffold_r0:train"]}
                },
                "structure_checksums": {"herg_karim_000000": _checksum("C")},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="checksum mismatch"):
        audit_failed_molecules(
            tmp_path / "processed.csv",
            tmp_path / "failures.csv",
            tmp_path / "plan.json",
        )


def test_recovery_cache_reuses_only_checksum_bound_valid_records(tmp_path: Path):
    identity = {"molecule_id": "herg_karim_000000", "smiles_sha256": _checksum("C")}
    geometry = "1\nH\nH 0 0 0\n"
    result = {
        "input_smiles_sha256": identity["smiles_sha256"],
        "formal_charge": 0,
        "geometry_method": "etkdg_v3_more_iterations",
        "descriptors": {name: 0.5 for name in QM_DESCRIPTOR_COLUMNS},
        "optimized_geometry_xyz": geometry,
        "optimized_geometry_sha256": hashlib.sha256(geometry.encode()).hexdigest(),
        "optimized_stereochemistry_verified": True,
    }
    cache_path = tmp_path / f"{identity['molecule_id']}_{recovery_cache_key(identity)}.json"

    assert read_recovery_cache(cache_path, identity) is None
    write_recovery_cache(cache_path, identity, result)
    assert read_recovery_cache(cache_path, identity) == result
    with pytest.raises(ValueError, match="identity mismatch"):
        read_recovery_cache(cache_path, {**identity, "smiles_sha256": _checksum("N")})


def test_recovery_reports_exhausted_attempts_without_running_xtb(monkeypatch):
    def failed_candidates(*args, **kwargs):
        yield None, {"strategy": "etkdg_v3_original", "status": "embedding_failed"}

    monkeypatch.setattr(recovery, "iter_recovery_conformers", failed_candidates)
    settings = object()

    with pytest.raises(RecoveryAttemptsError, match="all 1 deterministic") as captured:
        recover_molecule(
            "herg_karim_000001",
            "C",
            settings,  # type: ignore[arg-type]
            seed=7,
        )

    assert captured.value.attempts[0]["status"] == "embedding_failed"


def test_consolidation_checks_identity_coverage_and_duplicate_ids():
    original = pd.DataFrame([_descriptor_row("herg_karim_000000", 0, "C")])
    recovered = pd.DataFrame([_descriptor_row("herg_karim_000001", 1, "N")])
    processed = pd.DataFrame({"smiles": ["C", "N"]})
    plan = {
        "coverage_plan": {
            "training_sizes": [1],
            "splits": {
                "scaffold_r0": {
                    "train_samples": {"1": [0]},
                    "val": ["herg_karim_000001"],
                    "test": ["herg_karim_000000"],
                }
            },
        }
    }

    candidate, coverage = consolidate_descriptors(
        original,
        recovered,
        processed,
        plan,
    )

    assert candidate["mol_id"].tolist() == ["herg_karim_000000", "herg_karim_000001"]
    assert coverage["complete"].all()

    with pytest.raises(ValueError, match="must be unique"):
        consolidate_descriptors(
            pd.concat([original, original], ignore_index=True),
            recovered,
            processed,
            plan,
        )
