"""Tokenisation and RDKit verification of the SMILES-BERT input.

The tokenizer is a byte-level BPE trained on SMILES, so the tests here check
the properties that distinguish it from the two wrong alternatives: it is not
a character split, and it is not English word tokenisation.

The canonicalisation tests pin the policy that the curated string is the model
input. A pipeline that silently re-canonicalised the dataset would change the
embedding of every molecule whose curated form differs from RDKit's, and the
cached embeddings would no longer describe the frozen dataset.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qktox.smiles_bert.model_registry import MODEL_REGISTRY, REJECTED_CANDIDATES
from qktox.smiles_bert.tokenizer import (
    smiles_hash,
    tokenise_smiles,
    verify_and_canonicalise,
)

pytest.importorskip("rdkit")


class _StubTokenizer:
    """A minimal tokenizer that reproduces the interface the pipeline uses.

    A stub rather than the real tokenizer keeps this test runnable in the
    scientific environment, which has no ``transformers``. The properties that
    are specific to the real ChemBERTa vocabulary are asserted against the
    committed tokenisation artefact instead, where the real tokenizer's output
    is recorded.
    """

    def __init__(self, pieces: dict[str, list[str]] | None = None) -> None:
        self.pieces = pieces or {}
        self.calls: list[dict] = []
        self._by_id: dict[int, str] = {}

    def __call__(self, text, **kwargs):
        self.calls.append({"text": text, **kwargs})
        tokens = self.pieces.get(text, list(text))
        if kwargs.get("truncation") and kwargs.get("max_length"):
            truncated = tokens[: int(kwargs["max_length"])]
        else:
            truncated = tokens
        ids = [self._id(token) for token in truncated]
        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
        }

    def _id(self, token: str) -> int:
        value = sum(ord(character) for character in token)
        self._by_id[value] = token
        return value

    def convert_ids_to_tokens(self, ids):
        # A real tokenizer round-trips an ID back to the piece it came from,
        # and so does this one; the test asserts on the pieces, not on labels
        # the stub invented.
        return [self._by_id[int(value)] for value in ids]


def test_canonical_form_equal_to_curated_is_unchanged():
    canonical, input_smiles, status, reason = verify_and_canonicalise(
        "CCO", 0, "herg_karim_000000"
    )
    assert canonical == "CCO"
    assert input_smiles == "CCO"
    assert status == "unchanged"
    assert reason == ""


def test_reordered_molecule_keeps_the_curated_string_as_the_model_input():
    canonical, input_smiles, status, reason = verify_and_canonicalise(
        "OCC", 1, "herg_karim_000001"
    )
    assert canonical == "CCO"
    # The curated string is what the tokenizer receives, not the RDKit form.
    assert input_smiles == "OCC"
    assert status == "reordered"
    assert reason == "rdkit_canonical_form_differs"


def test_unparseable_and_empty_strings_are_invalid_and_never_tokenised():
    for value, expected_reason in (
        ("not_a_smiles_string", "parse_fail"),
        ("", "empty_smiles"),
        ("   ", "empty_smiles"),
    ):
        canonical, input_smiles, status, reason = verify_and_canonicalise(
            value, 2, "herg_karim_000002"
        )
        assert canonical == ""
        assert status == "invalid"
        assert reason == expected_reason
        # An invalid molecule yields no canonical form, so nothing downstream
        # can silently use one.
        assert input_smiles in ("", value)


def test_smiles_hash_is_stable_and_order_sensitive():
    assert smiles_hash("CCO") == smiles_hash("CCO")
    assert smiles_hash("CCO") != smiles_hash("OCC")
    assert len(smiles_hash("CCO")) == 64


def test_tokenisation_reports_tokens_ids_mask_and_truncation():
    tokenizer = _StubTokenizer({"CCO": ["<s>", "CC", "O", "</s>"]})
    tokens, ids, mask, truncated = tokenise_smiles("CCO", tokenizer, 510)
    assert list(tokens) == ["<s>", "CC", "O", "</s>"]
    assert len(ids) == len(tokens) == len(mask) == 4
    assert list(mask) == [1, 1, 1, 1]
    assert truncated is False
    # The tokenizer was asked to truncate to the recorded maximum length.
    assert tokenizer.calls[0]["max_length"] == 510
    assert tokenizer.calls[0]["truncation"] is True


def test_truncation_is_detected_by_re_tokenising_without_a_limit():
    tokenizer = _StubTokenizer({"CCO": ["<s>", "CC", "O", "</s>"]})
    tokens, ids, mask, truncated = tokenise_smiles("CCO", tokenizer, 2)
    assert len(tokens) == len(ids) == len(mask) == 2
    assert truncated is True
    # The second call is the untruncated one that establishes the flag.
    assert tokenizer.calls[1]["truncation"] is False


def test_attention_mask_matches_the_token_count():
    tokenizer = _StubTokenizer()
    _, ids, mask, _ = tokenise_smiles("CC(=O)O", tokenizer, 510)
    assert len(ids) == len(mask)
    assert set(mask) == {1}


def test_committed_tokenisation_example_records_a_real_bpe_split():
    """The artefact must show fragments that are neither characters nor words."""
    import json

    path = (
        Path(__file__).resolve().parents[1]
        / "results/smiles_bert_hybrid/SMILES_BERT_TOKENIZATION_EXAMPLE.json"
    )
    if not path.is_file():
        pytest.skip("tokenisation example artefact has not been generated")
    record = json.loads(path.read_text(encoding="utf-8"))

    tokens = record["tokens"]
    assert len(tokens) == record["n_tokens"] == len(record["token_ids"])
    assert len(record["attention_mask"]) == record["n_tokens"]
    assert record["truncated"] is False

    # Not a character split: at least one token spans several characters.
    assert any(len(token.strip("<>")) > 1 for token in tokens)
    # Not an English word split: SMILES punctuation survives as its own token.
    assert any(token in {"(", ")", "="} for token in tokens)
    # The special tokens bracket the sequence.
    assert tokens[0] == "<s>"
    assert tokens[-1] == "</s>"
    assert record["input_smiles_sha256"] == smiles_hash(record["input_smiles"])
    assert record["model_revision"] == MODEL_REGISTRY["chemberta_100m"].revision


def test_selected_candidate_is_the_licensed_one():
    selected = MODEL_REGISTRY["chemberta_100m"]
    assert selected.license_verified is True
    assert selected.license == "MIT"
    assert selected.trust_remote_code_required is False
    # The ineligible candidate must stay ineligible.
    assert MODEL_REGISTRY["chemberta_77m"].license_verified is False


def test_rejected_candidates_all_carry_a_reason():
    assert REJECTED_CANDIDATES
    for model_id, reason in REJECTED_CANDIDATES.items():
        assert isinstance(reason, str)
        assert len(reason) > 40, f"{model_id} has no usable rejection reason"
