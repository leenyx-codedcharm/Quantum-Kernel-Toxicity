"""Resumable, checksummed, molecule-ID-verified embedding cache.

Design constraints that this module exists to satisfy:

* **Resume after a restart.** Embeddings are written one batch at a time with
  an atomic rename, so a killed process leaves complete batches behind and
  loses at most the batch in flight.
* **Molecule identity.** Every cached row carries its ``mol_id`` and its row
  index in the curated dataset, and a resume refuses to reuse a batch whose
  IDs do not match the requested molecules.
* **Cache key completeness.** The cache directory name is derived from the
  model ID, the model revision, the tokenizer revision, the pooling method,
  the maximum sequence length and the SMILES-hash of the cohort, so a changed
  encoder can never silently reuse another encoder's vectors.
* **Isolation.** The cache lives under its own directory tree and only ever
  writes files whose names start with ``smiles_bert_``. It cannot overwrite an
  ECFP4, RDKit-descriptor or VQC feature cache.

Nothing in this directory is committed to Git: the full embedding matrices are
large and are regenerated deterministically from the frozen inputs.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .model_registry import ModelCandidate
from .pooling import PoolingName
from .tokenizer import smiles_hash

CACHE_PREFIX = "smiles_bert_"


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def array_checksum(values: np.ndarray) -> str:
    """SHA-256 over the raw float32 bytes, in C order."""
    contiguous = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


@dataclass(frozen=True)
class CacheKey:
    """Everything that determines whether a cached embedding is still valid."""

    model_id: str
    model_revision: str
    tokenizer_revision: str
    pooling: str
    max_length: int
    cohort_smiles_digest: str

    def digest(self) -> str:
        payload = json.dumps(
            {
                "model_id": self.model_id,
                "model_revision": self.model_revision,
                "tokenizer_revision": self.tokenizer_revision,
                "pooling": self.pooling,
                "max_length": self.max_length,
                "cohort_smiles_digest": self.cohort_smiles_digest,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "pooling": self.pooling,
            "max_length": self.max_length,
            "cohort_smiles_digest": self.cohort_smiles_digest,
            "cache_digest": self.digest(),
        }


def cohort_smiles_digest(smiles: Sequence[str]) -> str:
    """Digest over the exact SMILES strings, in order."""
    digest = hashlib.sha256()
    for value in smiles:
        digest.update(smiles_hash(str(value)).encode("ascii"))
    return digest.hexdigest()


def make_cache_key(
    candidate: ModelCandidate,
    pooling: PoolingName,
    max_length: int,
    smiles: Sequence[str],
) -> CacheKey:
    return CacheKey(
        model_id=candidate.model_id,
        model_revision=candidate.revision,
        # The tokenizer ships in the same repository at the same commit, so
        # its revision is the model revision. It is recorded separately so that
        # a future split of the two is visible in the manifest.
        tokenizer_revision=candidate.revision,
        pooling=str(pooling),
        max_length=int(max_length),
        cohort_smiles_digest=cohort_smiles_digest(smiles),
    )


def cache_directory(root: Path, key: CacheKey) -> Path:
    """A cache directory that is unique to one encoder + pooling + cohort."""
    return root / f"{CACHE_PREFIX}{key.digest()}"


def build_embeddings(
    root: Path,
    key: CacheKey,
    mol_ids: Sequence[str],
    row_indices: Sequence[int],
    smiles: Sequence[str],
    encode_batch: Any,
    *,
    batch_size: int = 64,
    progress: Any = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build or resume an embedding matrix for one cohort.

    ``encode_batch`` is called as ``encode_batch(list_of_smiles)`` and must
    return an ``(n, hidden)`` float array whose row order matches its input.

    Returns ``(embeddings, manifest)``.
    """
    mol_ids = [str(value) for value in mol_ids]
    row_indices = [int(value) for value in row_indices]
    smiles = [str(value) for value in smiles]
    if not (len(mol_ids) == len(row_indices) == len(smiles)):
        raise ValueError("mol_ids, row_indices and smiles must be the same length")
    if len(set(mol_ids)) != len(mol_ids):
        raise ValueError("mol_ids must be unique inside one cohort")

    directory = cache_directory(root, key)
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        directory / "cache_key.json",
        {
            **key.to_dict(),
            "n_molecules": len(mol_ids),
            "batch_size": int(batch_size),
        },
    )

    n_batches = int(np.ceil(len(smiles) / batch_size))
    embedding_rows: list[np.ndarray | None] = [None] * len(smiles)
    reused_batches = 0
    built_batches = 0

    for batch_number in range(n_batches):
        start = batch_number * batch_size
        stop = min(start + batch_size, len(smiles))
        path = directory / f"batch_{batch_number:05d}.npz"
        expected_ids = np.asarray(mol_ids[start:stop], dtype=str)
        expected_rows = np.asarray(row_indices[start:stop], dtype=np.int64)
        expected_hashes = np.asarray(
            [smiles_hash(value) for value in smiles[start:stop]], dtype=str
        )

        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                if (
                    "mol_id" in saved.files
                    and np.array_equal(saved["mol_id"].astype(str), expected_ids)
                    and np.array_equal(
                        saved["row_index"].astype(np.int64), expected_rows
                    )
                    and np.array_equal(
                        saved["smiles_sha256"].astype(str), expected_hashes
                    )
                ):
                    values = saved["embeddings"].astype(np.float32)
                    if values.shape[0] == stop - start:
                        embedding_rows[start:stop] = list(values)
                        reused_batches += 1
                        if progress is not None:
                            progress(stop, len(smiles), "reused")
                        continue
                # A stale or mismatched batch is rebuilt, never trusted.

        values = np.asarray(encode_batch(smiles[start:stop]), dtype=np.float32)
        if values.ndim != 2 or values.shape[0] != stop - start:
            raise RuntimeError(
                f"Batch {batch_number} returned shape {values.shape}, "
                f"expected ({stop - start}, hidden)"
            )
        _atomic_save_npz(
            path,
            embeddings=values,
            mol_id=expected_ids,
            row_index=expected_rows,
            smiles_sha256=expected_hashes,
            checksum=np.asarray([array_checksum(values)]),
        )
        embedding_rows[start:stop] = list(values)
        built_batches += 1
        if progress is not None:
            progress(stop, len(smiles), "built")

    if any(row is None for row in embedding_rows):
        missing = [index for index, row in enumerate(embedding_rows) if row is None]
        raise RuntimeError(f"Embedding rows missing after build: {missing[:10]}")

    matrix = np.concatenate([np.atleast_2d(row) for row in embedding_rows], axis=0)
    if matrix.shape[0] != len(smiles):
        raise RuntimeError("Assembled embedding matrix has the wrong row count")

    manifest = {
        **key.to_dict(),
        "n_molecules": int(matrix.shape[0]),
        "hidden_size": int(matrix.shape[1]),
        "batch_size": int(batch_size),
        "n_batches": n_batches,
        "batches_reused": int(reused_batches),
        "batches_built": int(built_batches),
        "embedding_checksum": array_checksum(matrix),
        "cache_directory": str(directory),
        "mol_id_first": mol_ids[0],
        "mol_id_last": mol_ids[-1],
        "mol_id_unique": True,
        "row_index_first": row_indices[0],
        "row_index_last": row_indices[-1],
    }
    _atomic_write_json(directory / "manifest.json", manifest)
    return matrix, manifest


def verify_alignment(
    mol_ids: Sequence[str],
    row_indices: Sequence[int],
    smiles: Sequence[str],
    embeddings: np.ndarray,
    curated: Any,
) -> dict[str, Any]:
    """Check that an embedding matrix is aligned with the curated dataset.

    ``curated`` is the curated hERG-Karim dataframe. Every embedding row must
    belong to the molecule whose ``mol_id`` and row index it claims, and the
    SMILES string used for the embedding must equal the curated SMILES at that
    row.
    """
    if embeddings.shape[0] != len(mol_ids):
        raise ValueError("Embedding rows and mol_ids differ in length")
    problems: list[dict[str, Any]] = []
    for position, (mol_id, row_index, value) in enumerate(
        zip(mol_ids, row_indices, smiles)
    ):
        expected_id = f"herg_karim_{int(row_index):06d}"
        if str(mol_id) != expected_id:
            problems.append(
                {
                    "position": position,
                    "mol_id": str(mol_id),
                    "row_index": int(row_index),
                    "reason": "mol_id is not the row-index-derived identifier",
                }
            )
            continue
        curated_smiles = curated.iloc[int(row_index)]["smiles"]
        if str(value) != str(curated_smiles):
            problems.append(
                {
                    "position": position,
                    "mol_id": str(mol_id),
                    "row_index": int(row_index),
                    "reason": "embedding SMILES differs from the curated SMILES",
                }
            )
    return {
        "n_checked": int(len(mol_ids)),
        "n_problems": len(problems),
        "problems": problems[:50],
        "aligned": not problems,
    }
