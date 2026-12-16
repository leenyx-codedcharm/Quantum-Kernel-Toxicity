"""Row, molecule-ID and partition alignment across the whole pipeline.

Every downstream number in this pipeline is indexed by a *position* in the
curated CSV. The frozen split file stores positions, the molecule ID is derived
from the position, and the cached embedding matrix is keyed on that ID. If any
stage re-sorted the table, or re-derived an ID from a different index, every
AUROC in the results would silently describe a different molecule than the one
it claims to.

The tests here re-derive the alignment from the files on disk rather than
trusting the artefacts' own claims, and they check the claims against the
re-derivation.
"""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))

_extract = import_module("03_extract_embeddings")

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
COHORT_512 = ROOT / "experiments/qere_herg/expanded_v1/data/cohort_512_scaffold_r0.npz"
OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
FEATURE_DIR = OUTPUT_DIR / "features"

pytest.importorskip("pandas")


def _frame() -> pd.DataFrame:
    if not CURATED.is_file():
        pytest.skip("the curated dataset is not present in this checkout")
    return pd.read_csv(CURATED)


def _split_r0() -> dict:
    if not SPLITS.is_file():
        pytest.skip("the frozen split file is not present in this checkout")
    return json.loads(SPLITS.read_text(encoding="utf-8"))["scaffold_r0"]


def _rows(frame: pd.DataFrame, mol_ids) -> set[int]:
    return {
        int(str(value).split("_")[-1]) for value in np.asarray(mol_ids, dtype=str)
    }


def test_molecule_id_is_derived_from_the_curated_row_position():
    cohort = _extract.load_cohort("pilot")
    for partition in ("train", "validation"):
        expected = np.asarray(
            [f"herg_karim_{int(row):06d}" for row in cohort[partition]["row_indices"]],
            dtype=str,
        )
        assert np.array_equal(cohort[partition]["mol_ids"], expected)


def test_cohort_smiles_and_labels_are_the_curated_ones_at_those_rows():
    frame = _frame()
    cohort = _extract.load_cohort("pilot")
    for partition in ("train", "validation"):
        rows = cohort[partition]["row_indices"].astype(np.int64)
        assert np.array_equal(
            cohort[partition]["smiles"], frame["smiles"].to_numpy()[rows].astype(str)
        )
        assert np.array_equal(
            cohort[partition]["labels"], frame["label"].to_numpy()[rows].astype(np.int8)
        )
        assert np.array_equal(
            cohort[partition]["scaffolds"],
            frame["scaffold"].fillna("").astype(str).to_numpy()[rows],
        )


def test_the_curated_row_order_is_the_frozen_one():
    """The splits are positional, so a re-sorted CSV would invalidate them.

    ``qktox.curate`` ends with ``groupby('parent_key')``, which is why the
    order is alphabetical. The check is the order itself plus the recorded
    SHA-256: a re-sort would change one and the other would then disagree.
    """
    frame = _frame()
    assert frame["parent_key"].is_monotonic_increasing

    audit_path = OUTPUT_DIR / "SMILES_BERT_DATA_AUDIT.json"
    if not audit_path.is_file():
        pytest.skip("the data audit has not been generated")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(CURATED.read_bytes()).hexdigest()
    assert audit["dataset"]["sha256"] == digest
    assert audit["dataset"]["sha256_matches_frozen"] is True
    assert audit["dataset"]["row_count"] == len(frame)


def test_the_frozen_partition_covers_every_row_exactly_once():
    frame = _frame()
    split = _split_r0()
    train = {int(value) for value in split["train"]}
    validation = {int(value) for value in split["val"]}
    test = {int(value) for value in split["test"]}
    assert len(train) == 7790
    assert len(validation) == 869
    assert len(test) == 2165
    assert not (train & validation)
    assert not (train & test)
    assert not (validation & test)
    assert train | validation | test == set(range(len(frame)))


def test_the_pilot_cohort_sits_inside_the_frozen_partition():
    if not COHORT_512.is_file():
        pytest.skip("the pilot cohort archive is not present")
    split = _split_r0()
    with np.load(COHORT_512, allow_pickle=False) as archive:
        train_rows = archive["train_row_index"].astype(np.int64)
        validation_rows = archive["validation_row_index"].astype(np.int64)
    assert set(train_rows.tolist()) <= {int(v) for v in split["train"]}
    assert set(validation_rows.tolist()) == {int(v) for v in split["val"]}
    assert not (set(train_rows.tolist()) & set(validation_rows.tolist()))


def test_no_scaffold_is_shared_between_pilot_training_and_validation():
    frame = _frame()
    if not COHORT_512.is_file():
        pytest.skip("the pilot cohort archive is not present")
    with np.load(COHORT_512, allow_pickle=False) as archive:
        train_rows = archive["train_row_index"].astype(np.int64)
        validation_rows = archive["validation_row_index"].astype(np.int64)
    scaffold = frame["scaffold"].fillna("").astype(str).to_numpy()
    # Acyclic molecules share the empty scaffold string; ``scaffold_group_ids``
    # gives each of them its own group, so the empty string is not a shared
    # scaffold and must not be counted as one.
    shared = (set(scaffold[train_rows]) & set(scaffold[validation_rows])) - {""}
    assert shared == set()


def test_reduced_feature_matrices_are_ordered_like_the_cohort():
    cohort = _extract.load_cohort("pilot")
    names = ("pca_4d", "pca_8d", "anova_4d", "anova_8d", "pca_16d")
    for name in names:
        path = FEATURE_DIR / f"pilot_{name}.npz"
        if not path.is_file():
            pytest.skip(f"{name} has not been generated")
        with np.load(path, allow_pickle=False) as archive:
            assert np.array_equal(
                archive["train_mol_id"].astype(str), cohort["train"]["mol_ids"]
            )
            assert np.array_equal(
                archive["validation_mol_id"].astype(str),
                cohort["validation"]["mol_ids"],
            )
            assert np.array_equal(archive["train_y"], cohort["train"]["labels"])
            assert np.array_equal(
                archive["validation_y"], cohort["validation"]["labels"]
            )


@pytest.mark.parametrize(
    "name",
    [
        "classical_validation_predictions.csv",
        "quantum_validation_predictions.csv",
        "quantum_validation_predictions_sigmoid.csv",
    ],
)
def test_validation_predictions_hold_exactly_the_validation_partition(name: str):
    path = PREDICTION_DIR / name
    if not path.is_file():
        pytest.skip(f"{name} has not been generated")
    split = _split_r0()
    validation = {int(value) for value in split["val"]}
    test = {int(value) for value in split["test"]}
    train = {int(value) for value in split["train"]}

    frame = pd.read_csv(path)
    rows = _rows(None, frame["mol_id"])
    assert len(rows) == 869
    assert rows == validation
    assert not (rows & test)
    assert not (rows & train)


@pytest.mark.parametrize(
    "name",
    ["classical_oof_predictions.csv", "quantum_oof_predictions.csv"],
)
def test_out_of_fold_predictions_hold_only_training_molecules(name: str):
    path = PREDICTION_DIR / name
    if not path.is_file():
        pytest.skip(f"{name} has not been generated")
    split = _split_r0()
    train = {int(value) for value in split["train"]}
    validation = {int(value) for value in split["val"]}
    test = {int(value) for value in split["test"]}

    frame = pd.read_csv(path)
    rows = _rows(None, frame["mol_id"])
    assert len(rows) == 512
    assert rows <= train
    assert not (rows & validation)
    assert not (rows & test)
    # One out-of-fold prediction per training molecule per run, not one per row.
    counts = frame.groupby(["representation", "model", "seed"])["mol_id"].nunique()
    assert (counts == 512).all()


def test_the_embedding_manifest_aligns_both_partitions():
    path = OUTPUT_DIR / "SMILES_BERT_EMBEDDING_MANIFEST.json"
    if not path.is_file():
        pytest.skip("the embedding manifest has not been generated")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    cohort = _extract.load_cohort("pilot")
    assert manifest["train"]["n_molecules"] == 512
    assert manifest["validation"]["n_molecules"] == 869
    assert manifest["train"]["alignment"]["aligned"] is True
    assert manifest["validation"]["alignment"]["aligned"] is True
    assert manifest["train"]["alignment"]["n_problems"] == 0
    assert manifest["validation"]["alignment"]["n_problems"] == 0
    assert manifest["train"]["alignment"]["n_checked"] == len(cohort["train"]["mol_ids"])
    assert manifest["validation"]["alignment"]["n_checked"] == len(
        cohort["validation"]["mol_ids"]
    )
    assert manifest["train_validation_id_overlap"] == 0


def test_the_two_embedding_partitions_hold_different_molecules():
    path = OUTPUT_DIR / "SMILES_BERT_EMBEDDING_MANIFEST.json"
    if not path.is_file():
        pytest.skip("the embedding manifest has not been generated")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    # The two caches must not be the same cache: a cohort digest collision would
    # make the validation matrix a copy of the training matrix.
    assert (
        manifest["train"]["cohort_smiles_digest"]
        != manifest["validation"]["cohort_smiles_digest"]
    )
    assert manifest["train"]["cache_digest"] != manifest["validation"]["cache_digest"]
    assert (
        manifest["train"]["embedding_checksum"]
        != manifest["validation"]["embedding_checksum"]
    )


def test_the_data_audit_reports_every_check_passing():
    path = OUTPUT_DIR / "SMILES_BERT_DATA_AUDIT.json"
    if not path.is_file():
        pytest.skip("the data audit has not been generated")
    audit = json.loads(path.read_text(encoding="utf-8"))
    checks = audit["checks"]
    assert isinstance(checks, dict)
    assert checks, "the audit recorded no checks at all"
    assert all(checks.values()), [name for name, value in checks.items() if not value]
    assert audit["all_checks_passed"] is True
    # The audit must have checked the whole dataset, not a sample of it.
    assert audit["structures"]["n_checked"] == audit["dataset"]["row_count"]
    assert audit["structures"]["n_invalid"] == 0


def test_the_audit_records_the_unverifiable_label_rule():
    """The IC50 < 10 uM rule is documented but not checkable from the files.

    A pipeline that quietly asserted the rule had been verified would be
    claiming evidence it does not have.
    """
    path = OUTPUT_DIR / "SMILES_BERT_DATA_AUDIT.json"
    if not path.is_file():
        pytest.skip("the data audit has not been generated")
    audit = json.loads(path.read_text(encoding="utf-8"))
    note = audit["dataset"]["label_provenance_note"]
    assert "IC50" in note
    assert "cannot be verified" in note
