"""Load an already-built embedding matrix without importing torch.

The embedding extraction runs in the transformer environment, which has torch
and transformers. The classical and quantum arms run in the scientific
environment, which has PennyLane and must not have torch. This module is the
boundary between the two: it reads the batch files that
``qktox.smiles_bert.embedding_cache`` wrote, verifies that the cached molecule
IDs are the ones being asked for, and reassembles the matrix.

No encoder is loaded and no import of torch or transformers happens here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .embedding_cache import CacheKey, cache_directory, make_cache_key
from .model_registry import ModelCandidate


def cached_embedding_path(
    root: Path,
    candidate: ModelCandidate,
    pooling: str,
    max_length: int,
    smiles: Sequence[str],
) -> Path:
    key = make_cache_key(candidate, pooling, max_length, smiles)
    return cache_directory(root, key)


def load_cached_embeddings(
    root: Path,
    candidate: ModelCandidate,
    pooling: str,
    max_length: int,
    mol_ids: Sequence[str],
    row_indices: Sequence[int],
    smiles: Sequence[str],
    *,
    batch_size: int = 32,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reassemble a cached embedding matrix and verify its identity.

    Raises if the cache is missing, incomplete, or holds different molecules.
    """
    key: CacheKey = make_cache_key(candidate, pooling, max_length, smiles)
    directory = cache_directory(root, key)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"No cached embeddings at {directory}. Run "
            "scripts/smiles_bert/03_extract_embeddings.py in the transformer "
            "environment first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected_ids = np.asarray([str(value) for value in mol_ids], dtype=str)
    expected_rows = np.asarray([int(value) for value in row_indices], dtype=np.int64)
    n_batches = int(np.ceil(len(expected_ids) / batch_size))

    pieces: list[np.ndarray] = []
    for batch_number in range(n_batches):
        path = directory / f"batch_{batch_number:05d}.npz"
        if not path.is_file():
            raise FileNotFoundError(
                f"Cached batch {batch_number} is missing from {directory}; "
                "the extraction did not finish."
            )
        start = batch_number * batch_size
        stop = min(start + batch_size, len(expected_ids))
        with np.load(path, allow_pickle=False) as archive:
            if not np.array_equal(archive["mol_id"].astype(str), expected_ids[start:stop]):
                raise RuntimeError(
                    f"Cached batch {batch_number} holds different molecules"
                )
            if not np.array_equal(
                archive["row_index"].astype(np.int64), expected_rows[start:stop]
            ):
                raise RuntimeError(
                    f"Cached batch {batch_number} holds different row indices"
                )
            pieces.append(archive["embeddings"].astype(np.float32))

    matrix = np.concatenate(pieces, axis=0)
    if matrix.shape[0] != len(expected_ids):
        raise RuntimeError(
            f"Reassembled {matrix.shape[0]} rows for {len(expected_ids)} molecules"
        )
    manifest["loaded_from_cache"] = True
    manifest["cache_directory"] = str(directory)
    return matrix, manifest
