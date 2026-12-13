import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "herg_ltn"))
from audit_utils import compare_metadata, map_published_labels, molecule_identity, morgan_fingerprints
from reconstruct_unigherg_dataset import reconstruct
from verify_molecule_identity import _pair_matches


def test_published_label_mapping_preserves_blocker_definition():
    labels = pd.Series(["blocks", "non-blocks", "blocks"])
    assert map_published_labels(labels).tolist() == [1, 0, 1]


def test_unknown_or_missing_published_label_fails_explicitly():
    with pytest.raises(ValueError, match="Unknown or missing"):
        map_published_labels(pd.Series(["blocks", "unknown"]))
    with pytest.raises(ValueError, match="Unknown or missing"):
        map_published_labels(pd.Series(["blocks", None]))


def test_molecule_identity_distinguishes_invalid_smiles():
    assert molecule_identity("CCO")["valid"] is True
    assert molecule_identity("not-a-smiles")["valid"] is False


def test_morgan_fingerprint_has_published_width_and_is_deterministic():
    first = morgan_fingerprints(["CCO", "c1ccccc1"])
    second = morgan_fingerprints(["CCO", "c1ccccc1"])
    assert first.shape == (2, 2048)
    assert (first == second).all()


def test_morgan_fingerprint_rejects_invalid_structure():
    with pytest.raises(ValueError, match="Invalid SMILES at row 1"):
        morgan_fingerprints(["CCO", "not-a-smiles"])


def test_metadata_alignment_detects_row_order_mismatch():
    actual = pd.DataFrame({"smiles": ["CCO", "CCC"]})
    expected = pd.DataFrame({"smiles": ["CCC", "CCO"]})
    result = compare_metadata(actual, expected, [("smiles", "smiles")])
    assert result["mismatch_rows"] == 2


def test_identity_pair_audit_records_label_disagreement_without_deduplicating():
    ethanol_key = molecule_identity("CCO")["inchikey"]
    unigherg = pd.DataFrame(
        [
            {
                "mol_id": "unigherg_000001",
                "source_id": "CHEMBL240",
                "split_value": 0,
                "label": 1,
                "inchikey": ethanol_key,
            }
        ]
    )
    local_source = pd.DataFrame(
        [
            {"mol_id": "local_000001", "label": 1, "inchikey": ethanol_key},
            {"mol_id": "local_000002", "label": 0, "inchikey": ethanol_key},
        ]
    )

    matches = _pair_matches(unigherg, local_source, "inchikey", "local_raw_source")

    assert len(matches) == 2
    assert [match["label_agrees"] for match in matches] == [True, False]
    assert {match["unigherg_source_id"] for match in matches} == {"CHEMBL240"}


def test_reconstruction_preserves_rows_and_marks_unavailable_source_attribution(tmp_path):
    source = tmp_path / "final-herg.csv"
    output = tmp_path / "reconstructed.csv"
    pd.DataFrame(
        {
            "id": ["CHEMBL240", None],
            "std_smiles": ["CCO", "CCC"],
            "classes": ["blocks", "non-blocks"],
        }
    ).to_csv(source, index=False)

    summary = reconstruct(source, output)
    result = pd.read_csv(output)
    assert result["mol_id"].tolist() == ["unigherg_000000", "unigherg_000001"]
    assert result["source_id"].tolist()[0] == "CHEMBL240"
    assert result["label"].tolist() == [1, 0]
    assert result["source_attribution"].eq("not_recorded_per_molecule").all()
    assert summary["molecular_standardization_applied"] is False
    assert summary["ic50_recomputed"] is False
