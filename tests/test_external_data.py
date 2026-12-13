import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.external_data import load_external_parent_records, prepare_unique_parent_records


def test_parent_deduplication_keeps_first_consistent_source_row():
    source = pd.DataFrame(
        {
            "smiles": ["CCO", "OCC", "CCN"],
            "name": ["first", "duplicate", "other"],
        }
    )

    records, audit = prepare_unique_parent_records(
        source,
        dataset_key="toy",
        smiles_column="smiles",
        labels=[0, 0, 1],
    )

    assert records["mol_id"].tolist() == ["toy_000000", "toy_000002"]
    assert records["source_row"].tolist() == [0, 2]
    assert records["source_record_count"].tolist() == [2, 1]
    assert audit["duplicate_parent_groups"] == 1
    assert audit["unique_consistent_parent_rows"] == 2


def test_parent_groups_with_conflicting_labels_are_excluded():
    source = pd.DataFrame({"smiles": ["CCO", "OCC", "CCN"]})

    records, audit = prepare_unique_parent_records(
        source,
        dataset_key="toy",
        smiles_column="smiles",
        labels=[0, 1, 1],
    )

    assert records["mol_id"].tolist() == ["toy_000002"]
    assert audit["conflicting_parent_groups_excluded"] == 1
    assert audit["unique_consistent_parent_rows"] == 1


def test_invalid_smiles_are_reported_and_not_scored():
    source = pd.DataFrame({"smiles": ["CCO", "not-a-smiles"]})

    records, audit = prepare_unique_parent_records(
        source,
        dataset_key="toy",
        smiles_column="smiles",
        labels=[0, 1],
    )

    assert records["mol_id"].tolist() == ["toy_000000"]
    assert audit["invalid_smiles_rows"] == 1
    assert audit["invalid_rows"][0]["mol_id"] == "toy_000001"


def test_herg70_label_rules_differ_only_at_the_threshold(tmp_path):
    source_path = (
        tmp_path
        / "experiments"
        / "herg_ltn_replication"
        / "data"
        / "external"
        / "eval_set_herg_70.csv"
    )
    source_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "SMILES": ["CCO", "CCN", "CCC"],
            "pIC50": [5.0, 5.2, 4.9],
        }
    ).to_csv(source_path, index=False)

    provided, provided_audit = load_external_parent_records(
        tmp_path,
        "herg70",
        "provided_ge_5",
    )
    strict, strict_audit = load_external_parent_records(
        tmp_path,
        "herg70",
        "strict_gt_5",
    )

    assert provided["y_true"].tolist() == [1, 1, 0]
    assert strict["y_true"].tolist() == [0, 1, 0]
    assert provided_audit["source_positive_rows"] == 2
    assert strict_audit["source_positive_rows"] == 1
