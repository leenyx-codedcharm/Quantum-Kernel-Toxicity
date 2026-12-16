"""SMILES canonicalisation and tokenisation for the pretrained transformer.

Two separate things happen here and they must not be confused:

**Canonicalisation (RDKit).** The curated dataset stores SMILES that were
already standardised by ``qktox.curate.standardise`` (normalise, keep the
largest fragment, uncharge, sanitise, ``MolToSmiles``). Re-running that
pipeline on an already-standardised molecule is not guaranteed to be a no-op
in every RDKit version, so this module does **not** silently re-clean the
dataset. It *verifies* each molecule and records what it finds:

* ``parse_fail``    - RDKit cannot parse the string.
* ``unchanged``     - the RDKit canonical form equals the curated string.
* ``reordered``     - RDKit parses it but writes a different (equivalent)
  canonical string. The curated string is kept as the model input so that the
  cached embeddings stay tied to the frozen dataset, and the difference is
  logged rather than acted on.

The molecule identity therefore never changes: no salt stripping, no
neutralisation and no re-ordering of the dataset happens in this module.

**Tokenisation (Hugging Face).** The pretrained byte-level BPE tokenizer
splits the SMILES string into sub-word pieces. This is emphatically not
English word tokenisation and not a character split either: the ChemBERTa-100M
vocabulary contains merged fragments such as ``CCNC``, ``ccc`` and ``Cl``.
The token sequence, the token IDs and the attention mask are all returned so
that the trace can show them.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from .model_registry import ModelCandidate


@dataclass(frozen=True)
class TokenizedMolecule:
    """Everything the transformer needs for one molecule, plus provenance."""

    row_index: int
    mol_id: str
    curated_smiles: str
    canonical_smiles: str
    input_smiles: str
    status: str
    reason: str
    tokens: tuple[str, ...]
    token_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    truncated: bool
    n_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def smiles_hash(smiles: str) -> str:
    """Stable SHA-256 of the exact string that is fed to the tokenizer."""
    return hashlib.sha256(smiles.encode("utf-8")).hexdigest()


def verify_and_canonicalise(
    smiles: str,
    row_index: int,
    mol_id: str,
) -> tuple[str, str, str, str]:
    """Validate one SMILES string without changing the molecule.

    Returns ``(canonical_smiles, input_smiles, status, reason)``. The
    ``input_smiles`` is what is handed to the tokenizer and is always the
    curated string, so the embedding cache stays tied to the frozen dataset.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles.strip():
        return "", "", "invalid", "empty_smiles"
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return "", smiles, "invalid", "parse_fail"
    try:
        canonical = Chem.MolToSmiles(molecule)
    except Exception as error:  # pragma: no cover - RDKit failure path
        return "", smiles, "invalid", f"canonicalise_fail:{type(error).__name__}"
    if canonical == smiles:
        return canonical, smiles, "unchanged", ""
    return canonical, smiles, "reordered", "rdkit_canonical_form_differs"


def tokenise_smiles(
    smiles: str,
    tokenizer: Any,
    max_length: int,
) -> tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...], bool]:
    """Tokenise one SMILES string with the pretrained tokenizer.

    Returns ``(tokens, token_ids, attention_mask, truncated)``. The sequence is
    truncated to ``max_length`` rather than rejected, and the ``truncated``
    flag records it so that the audit can count how many molecules lost tail
    tokens.
    """
    encoded = tokenizer(
        smiles,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=True,
    )
    token_ids = tuple(int(value) for value in encoded["input_ids"])
    attention_mask = tuple(int(value) for value in encoded["attention_mask"])
    tokens = tuple(tokenizer.convert_ids_to_tokens(list(token_ids)))
    # The tokenizer is asked to truncate, so a full-length sequence may have
    # lost tokens. Re-tokenising without truncation is the only reliable way
    # to know, and it is cheap because it is one string.
    untruncated = tokenizer(smiles, truncation=False, padding=False)
    truncated = len(untruncated["input_ids"]) > max_length
    return tokens, token_ids, attention_mask, truncated


def tokenise_batch(
    tokenizer: Any,
    smiles: Sequence[str],
    max_length: int,
) -> dict[str, Any]:
    """Tokenise a batch with padding so the transformer can run it at once."""
    return tokenizer(
        list(smiles),
        truncation=True,
        max_length=max_length,
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    )


def tokenization_example(
    candidate: ModelCandidate,
    smiles: str,
    mol_id: str,
    row_index: int,
    max_length: int,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """A fully transparent record of one molecule's tokenisation."""
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            candidate.model_id, revision=candidate.revision
        )
    canonical, input_smiles, status, reason = verify_and_canonicalise(
        smiles, row_index, mol_id
    )
    tokens, token_ids, attention_mask, truncated = tokenise_smiles(
        input_smiles, tokenizer, max_length
    )
    return {
        "mol_id": mol_id,
        "row_index": int(row_index),
        "model_id": candidate.model_id,
        "model_revision": candidate.revision,
        "tokenizer_class": type(tokenizer).__name__,
        "curated_smiles": smiles,
        "canonical_smiles": canonical,
        "input_smiles": input_smiles,
        "canonicalisation_status": status,
        "canonicalisation_reason": reason,
        "input_smiles_sha256": smiles_hash(input_smiles),
        "max_length": int(max_length),
        "n_tokens": len(token_ids),
        "truncated": bool(truncated),
        "tokens": list(tokens),
        "token_ids": list(token_ids),
        "attention_mask": list(attention_mask),
        "special_tokens": list(candidate.special_tokens),
        "note": (
            "The tokenizer is a byte-level BPE trained on SMILES. Multi-character "
            "chemical fragments are single tokens, so the token sequence is "
            "neither a character split nor an English word split."
        ),
    }
