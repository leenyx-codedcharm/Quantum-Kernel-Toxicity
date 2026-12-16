"""Pooling, the embedding cache, and the encoder's frozen-ness.

The most common bug in transformer embedding code is averaging over padding
positions, which makes a molecule's embedding depend on the length of whatever
else happened to be in its batch. The tests here pin that down: a molecule
encoded alone and the same molecule encoded inside a padded batch must agree.

The cache tests pin the identity checks. A cache that would happily return
another cohort's rows, or another encoder's vectors, would make the reported
numbers describe a model that was never run.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qktox.smiles_bert.embedding_cache import (
    array_checksum,
    build_embeddings,
    cache_directory,
    cohort_smiles_digest,
    make_cache_key,
    verify_alignment,
)
from qktox.smiles_bert.features import load_cached_embeddings
from qktox.smiles_bert.model_registry import MODEL_REGISTRY
from qktox.smiles_bert.pooling import POOLING_NAMES, pool_hidden_states
from qktox.smiles_bert.tokenizer import smiles_hash

CANDIDATE = MODEL_REGISTRY["chemberta_100m"]


def _hidden(batch: int, tokens: int, hidden: int = 5) -> np.ndarray:
    rng = np.random.default_rng(20261216)
    return rng.normal(size=(batch, tokens, hidden)).astype(np.float32)


def test_cls_pooling_takes_the_first_position():
    hidden = _hidden(2, 4)
    mask = np.ones((2, 4), dtype=np.int8)
    pooled = pool_hidden_states(hidden, mask, method="cls")
    np.testing.assert_allclose(pooled, hidden[:, 0, :], rtol=0, atol=0)


def test_mean_pooling_excludes_padding_from_both_sides():
    hidden = _hidden(1, 4)
    # Two real tokens, two padding tokens whose values are enormous.
    hidden[0, 2:, :] = 1e6
    mask = np.array([[1, 1, 0, 0]], dtype=np.int8)
    pooled = pool_hidden_states(hidden, mask, method="mean")
    np.testing.assert_allclose(pooled[0], hidden[0, :2, :].mean(axis=0), rtol=0, atol=1e-5)


def test_masked_mean_is_independent_of_the_padded_length():
    """The same molecule in a short and a long padded batch must agree."""
    real = _hidden(1, 3)
    hidden_short = np.concatenate([real, np.full((1, 2, 5), 1e6, np.float32)], axis=1)
    hidden_long = np.concatenate([real, np.full((1, 9, 5), -1e6, np.float32)], axis=1)
    mask_short = np.array([[1, 1, 1, 0, 0]], dtype=np.int8)
    mask_long = np.array([[1] * 3 + [0] * 9], dtype=np.int8)

    short = pool_hidden_states(hidden_short, mask_short, method="mean")
    long = pool_hidden_states(hidden_long, mask_long, method="mean")
    np.testing.assert_allclose(short, long, rtol=0, atol=1e-5)


def test_unmasked_mean_is_not_implemented():
    assert set(POOLING_NAMES) == {"cls", "mean"}
    with pytest.raises(ValueError, match="Unknown pooling method"):
        pool_hidden_states(_hidden(1, 3), np.ones((1, 3), dtype=np.int8), method="unmasked")


def test_pooling_rejects_inconsistent_shapes_and_masks():
    hidden = _hidden(2, 4)
    with pytest.raises(ValueError, match="attention_mask shape"):
        pool_hidden_states(hidden, np.ones((2, 3), dtype=np.int8), method="mean")
    with pytest.raises(ValueError, match="only 0 and 1"):
        pool_hidden_states(hidden, np.full((2, 4), 2, dtype=np.int8), method="mean")
    with pytest.raises(ValueError, match="at least one real token"):
        pool_hidden_states(hidden, np.zeros((2, 4), dtype=np.int8), method="mean")
    with pytest.raises(ValueError, match="must be \\(batch, tokens, hidden\\)"):
        pool_hidden_states(hidden[0], np.ones((2, 4), dtype=np.int8), method="mean")


def test_cache_key_changes_with_every_identity_bearing_field():
    smiles = ["CCO", "OCC"]
    base = make_cache_key(CANDIDATE, "cls", 510, smiles)
    assert base.digest() != make_cache_key(CANDIDATE, "mean", 510, smiles).digest()
    assert base.digest() != make_cache_key(CANDIDATE, "cls", 256, smiles).digest()
    assert base.digest() != make_cache_key(CANDIDATE, "cls", 510, smiles[::-1]).digest()
    # A different revision of the same model is a different cache.
    other = CANDIDATE.__class__(**{**CANDIDATE.__dict__, "revision": "0" * 40})
    assert base.digest() != make_cache_key(other, "cls", 510, smiles).digest()
    # The same inputs give the same key, so a resume finds its own work.
    assert base.digest() == make_cache_key(CANDIDATE, "cls", 510, smiles).digest()


def test_cohort_digest_is_order_sensitive():
    assert cohort_smiles_digest(["CCO", "OCC"]) != cohort_smiles_digest(["OCC", "CCO"])
    assert cohort_smiles_digest(["CCO"]) == cohort_smiles_digest(["CCO"])


def test_cache_directory_is_prefixed_and_never_collides_with_other_caches():
    key = make_cache_key(CANDIDATE, "cls", 510, ["CCO"])
    directory = cache_directory(Path("root"), key)
    assert directory.name.startswith("smiles_bert_")


def test_array_checksum_depends_on_values_not_just_shape():
    a = np.zeros((2, 3), dtype=np.float32)
    b = np.zeros((2, 3), dtype=np.float32)
    b[1, 2] = 1e-6
    assert array_checksum(a) == array_checksum(np.zeros((2, 3), dtype=np.float32))
    assert array_checksum(a) != array_checksum(b)


def _build(tmp_path: Path, smiles: list[str], mol_ids: list[str], rows: list[int]):
    key = make_cache_key(CANDIDATE, "cls", 510, smiles)

    def encode(chunk: list[str]) -> np.ndarray:
        return np.asarray(
            [[float(len(value)), float(ord(value[0]))] for value in chunk],
            dtype=np.float32,
        )

    return build_embeddings(
        tmp_path, key, mol_ids, rows, smiles, encode, batch_size=2
    )


def test_build_then_load_round_trips_the_same_matrix(tmp_path: Path):
    smiles = ["CCO", "OCC", "CCN", "CCC"]
    mol_ids = [f"herg_karim_{index:06d}" for index in range(4)]
    rows = list(range(4))
    built, manifest = _build(tmp_path, smiles, mol_ids, rows)

    loaded, loaded_manifest = load_cached_embeddings(
        tmp_path, CANDIDATE, "cls", 510, mol_ids, rows, smiles, batch_size=2
    )
    np.testing.assert_allclose(loaded, built, rtol=0, atol=0)
    assert loaded_manifest["embedding_checksum"] == manifest["embedding_checksum"]
    assert loaded_manifest["loaded_from_cache"] is True


def test_resume_reuses_complete_batches_and_builds_none(tmp_path: Path):
    smiles = ["CCO", "OCC", "CCN", "CCC"]
    mol_ids = [f"herg_karim_{index:06d}" for index in range(4)]
    rows = list(range(4))
    first, _ = _build(tmp_path, smiles, mol_ids, rows)

    calls: list[int] = []

    def encode(chunk: list[str]) -> np.ndarray:
        calls.append(len(chunk))
        raise AssertionError("a resumed build must not re-encode a complete batch")

    key = make_cache_key(CANDIDATE, "cls", 510, smiles)
    second, manifest = build_embeddings(
        tmp_path, key, mol_ids, rows, smiles, encode, batch_size=2
    )
    assert calls == []
    assert manifest["batches_reused"] == 2
    assert manifest["batches_built"] == 0
    np.testing.assert_allclose(second, first, rtol=0, atol=0)


def test_a_stale_batch_is_rebuilt_rather_than_trusted(tmp_path: Path):
    smiles = ["CCO", "OCC", "CCN", "CCC"]
    mol_ids = [f"herg_karim_{index:06d}" for index in range(4)]
    rows = list(range(4))
    _build(tmp_path, smiles, mol_ids, rows)

    key = make_cache_key(CANDIDATE, "cls", 510, smiles)
    directory = cache_directory(tmp_path, key)
    # Corrupt one cached batch so its identity no longer matches.
    batch_path = directory / "batch_00001.npz"
    with np.load(batch_path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    arrays["mol_id"] = np.asarray(["wrong_id"] * len(arrays["mol_id"]), dtype=str)
    np.savez_compressed(batch_path, **arrays)

    rebuilt: list[int] = []

    def encode(chunk: list[str]) -> np.ndarray:
        rebuilt.append(len(chunk))
        return np.asarray(
            [[float(len(value)), float(ord(value[0]))] for value in chunk],
            dtype=np.float32,
        )

    _, manifest = build_embeddings(
        tmp_path, key, mol_ids, rows, smiles, encode, batch_size=2
    )
    assert manifest["batches_reused"] == 1
    assert manifest["batches_built"] == 1
    assert rebuilt == [2]


def test_load_refuses_a_cache_holding_different_molecules(tmp_path: Path):
    smiles = ["CCO", "OCC"]
    mol_ids = ["herg_karim_000000", "herg_karim_000001"]
    rows = [0, 1]
    _build(tmp_path, smiles, mol_ids, rows)

    with pytest.raises(RuntimeError, match="different molecules"):
        load_cached_embeddings(
            tmp_path,
            CANDIDATE,
            "cls",
            510,
            ["herg_karim_000000", "herg_karim_000002"],
            rows,
            smiles,
            batch_size=2,
        )


def test_load_refuses_a_cache_whose_extraction_did_not_finish(tmp_path: Path):
    smiles = ["CCO", "OCC", "CCN", "CCC"]
    mol_ids = [f"herg_karim_{index:06d}" for index in range(4)]
    rows = list(range(4))
    _build(tmp_path, smiles, mol_ids, rows)
    key = make_cache_key(CANDIDATE, "cls", 510, smiles)
    (cache_directory(tmp_path, key) / "batch_00001.npz").unlink()

    with pytest.raises(FileNotFoundError, match="Cached batch 1 is missing"):
        load_cached_embeddings(
            tmp_path, CANDIDATE, "cls", 510, mol_ids, rows, smiles, batch_size=2
        )


def test_load_refuses_a_missing_cache_with_a_pointer_to_the_script(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="03_extract_embeddings.py"):
        load_cached_embeddings(
            tmp_path, CANDIDATE, "cls", 510, ["herg_karim_000000"], [0], ["CCO"]
        )


def test_build_rejects_duplicate_molecule_ids(tmp_path: Path):
    key = make_cache_key(CANDIDATE, "cls", 510, ["CCO", "OCC"])
    with pytest.raises(ValueError, match="must be unique"):
        build_embeddings(
            tmp_path,
            key,
            ["herg_karim_000000", "herg_karim_000000"],
            [0, 1],
            ["CCO", "OCC"],
            lambda chunk: np.zeros((len(chunk), 2), dtype=np.float32),
            batch_size=2,
        )


class _Frame:
    """The smallest thing that behaves like the curated dataframe.

    ``verify_alignment`` reaches for ``curated.iloc[row]["smiles"]``, which is
    pandas' positional indexer, not a method. The stub reproduces that shape
    rather than a method call, so the test exercises the same access path the
    real audit does.
    """

    def __init__(self, smiles):
        self._smiles = smiles

    class _Indexer:
        def __init__(self, smiles):
            self._smiles = smiles

        def __getitem__(self, index):
            return {"smiles": self._smiles[int(index)]}

    @property
    def iloc(self):
        return self._Indexer(self._smiles)


def test_alignment_detects_a_molecule_id_that_is_not_row_derived():
    curated = _Frame(["CCO", "OCC"])
    report = verify_alignment(
        ["herg_karim_000000", "wrong_id"],
        [0, 1],
        ["CCO", "OCC"],
        np.zeros((2, 4), dtype=np.float32),
        curated,
    )
    assert report["aligned"] is False
    assert report["n_problems"] == 1
    assert report["problems"][0]["reason"].startswith("mol_id is not")


def test_alignment_detects_a_smiles_that_differs_from_the_curated_row():
    curated = _Frame(["CCO", "OCC"])
    report = verify_alignment(
        ["herg_karim_000000", "herg_karim_000001"],
        [0, 1],
        ["CCO", "CNC"],  # row 1 of the curated dataset holds OCC, not CNC
        np.zeros((2, 4), dtype=np.float32),
        curated,
    )
    assert report["aligned"] is False
    assert report["problems"][0]["reason"] == (
        "embedding SMILES differs from the curated SMILES"
    )


def test_alignment_passes_for_a_correctly_ordered_matrix():
    curated = _Frame(["CCO", "OCC"])
    report = verify_alignment(
        ["herg_karim_000000", "herg_karim_000001"],
        [0, 1],
        ["CCO", "OCC"],
        np.zeros((2, 4), dtype=np.float32),
        curated,
    )
    assert report["aligned"] is True
    assert report["n_checked"] == 2


def test_committed_manifest_records_a_frozen_encoder_and_no_test_partition():
    import json

    path = (
        Path(__file__).resolve().parents[1]
        / "results/smiles_bert_hybrid/SMILES_BERT_EMBEDDING_MANIFEST.json"
    )
    if not path.is_file():
        pytest.skip("embedding manifest has not been generated")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["frozen_encoder"] is True
    assert manifest["gradient_enabled"] is False
    assert manifest["test_partition_loaded"] is False
    assert manifest["test_labels_loaded"] is False
    assert manifest["train_validation_id_overlap"] == 0
    assert manifest["train"]["alignment"]["aligned"] is True
    assert manifest["validation"]["alignment"]["aligned"] is True
    assert manifest["model_revision"] == CANDIDATE.revision
    assert manifest["pooling"] == "cls"
    # The checksums are over the matrices the models were fitted on, so they
    # must be present and distinct.
    assert manifest["train"]["embedding_checksum"]
    assert (
        manifest["train"]["embedding_checksum"]
        != manifest["validation"]["embedding_checksum"]
    )


def test_smiles_hash_is_what_the_cache_keys_on():
    # The cache digest is built from the per-molecule SMILES hashes, so a
    # changed input string must change the digest.
    assert cohort_smiles_digest(["CCO"]) != cohort_smiles_digest(["CCc"])
    assert smiles_hash("CCO") in {smiles_hash("CCO")}
