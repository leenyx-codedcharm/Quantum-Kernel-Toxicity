"""Frozen transformer inference for molecular embeddings.

The encoder is *frozen*: the pretrained weights are never updated, the model
runs in ``eval()`` mode under ``torch.inference_mode()``, and no gradient is
ever requested. That is what makes the embedding a deterministic function of
the SMILES string and the model revision, which in turn is what lets the
classical and the quantum branch share exactly the same features.

Two implementation details matter for reproducibility:

* ``add_pooling_layer=False``. ``AutoModel.from_pretrained`` on a RoBERTa
  checkpoint adds a pooler whose weights are *not* in the checkpoint, so
  Hugging Face randomly initialises it and warns. The pooler is never used by
  either pooling strategy here, but a randomly initialised tensor in the model
  makes the loaded object non-deterministic, so it is switched off.
* ``max_length`` is capped at the model's ``max_position_embeddings``. A
  longer sequence would silently index outside the position embedding table.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .model_registry import ModelCandidate
from .pooling import PoolingName, pool_hidden_states
from .tokenizer import tokenise_batch


@dataclass
class LoadedEncoder:
    """A loaded frozen encoder plus the tokenizer that belongs to it."""

    candidate: ModelCandidate
    tokenizer: Any
    model: Any
    device: str
    max_length: int

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)


def _resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return requested


def load_encoder(
    candidate: ModelCandidate,
    *,
    device: str = "auto",
    max_length: int | None = None,
) -> LoadedEncoder:
    """Load the frozen tokenizer and transformer at the pinned revision."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    resolved_device = _resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(
        candidate.model_id, revision=candidate.revision
    )
    model = AutoModel.from_pretrained(
        candidate.model_id,
        revision=candidate.revision,
        add_pooling_layer=False,
    )
    model.eval()
    model.to(resolved_device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    position_limit = int(model.config.max_position_embeddings)
    # RoBERTa reserves two positions for the offset, so the usable length is
    # two below the table size.
    safe_limit = position_limit - 2 if position_limit > 2 else position_limit
    if max_length is None:
        effective = min(512, safe_limit)
    else:
        effective = int(min(max_length, safe_limit))
    if effective < 8:
        raise ValueError(f"Unusable max_length {effective}")
    del torch
    return LoadedEncoder(
        candidate=candidate,
        tokenizer=tokenizer,
        model=model,
        device=resolved_device,
        max_length=effective,
    )


def encode_smiles(
    encoder: LoadedEncoder,
    smiles: Sequence[str],
    *,
    pooling: PoolingName = "mean",
    batch_size: int = 32,
    progress: Any = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode SMILES strings into one embedding vector per molecule.

    Returns ``(embeddings, diagnostics)``. ``embeddings`` has shape
    ``(n_molecules, hidden_size)`` and row ``i`` belongs to ``smiles[i]``.
    ``diagnostics`` records the batch sizes, the per-batch sequence lengths and
    the wall-clock time, so that a throughput estimate can be quoted honestly.
    """
    import torch

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    smiles = list(smiles)
    if not smiles:
        raise ValueError("No SMILES to encode")

    embeddings: list[np.ndarray] = []
    started = time.perf_counter()
    batch_lengths: list[int] = []
    truncated_flags: list[bool] = []

    for start in range(0, len(smiles), batch_size):
        chunk = smiles[start : start + batch_size]
        encoded = tokenise_batch(encoder.tokenizer, chunk, encoder.max_length)
        batch_lengths.append(int(encoded["input_ids"].shape[1]))
        # Record truncation before the tensors move to the device.
        lengths = encoded["attention_mask"].sum(dim=1).tolist()
        truncated_flags.extend(
            [int(length) >= encoder.max_length for length in lengths]
        )
        encoded = {key: value.to(encoder.device) for key, value in encoded.items()}
        with torch.inference_mode():
            outputs = encoder.model(**encoded)
        hidden = outputs.last_hidden_state.detach().to("cpu").numpy()
        mask = encoded["attention_mask"].detach().to("cpu").numpy()
        embeddings.append(pool_hidden_states(hidden, mask, method=pooling))
        if progress is not None:
            progress(min(start + batch_size, len(smiles)), len(smiles))

    matrix = np.concatenate(embeddings, axis=0).astype(np.float32)
    if matrix.shape[0] != len(smiles):
        raise RuntimeError(
            f"Embedding count {matrix.shape[0]} does not match {len(smiles)} molecules"
        )
    elapsed = time.perf_counter() - started
    diagnostics = {
        "n_molecules": len(smiles),
        "hidden_size": int(matrix.shape[1]),
        "pooling": pooling,
        "batch_size": int(batch_size),
        "n_batches": len(batch_lengths),
        "max_batch_tokens": int(max(batch_lengths)) if batch_lengths else 0,
        "n_at_max_length": int(sum(truncated_flags)),
        "device": encoder.device,
        "max_length": int(encoder.max_length),
        "elapsed_seconds": float(elapsed),
        "molecules_per_second": float(len(smiles) / elapsed) if elapsed > 0 else 0.0,
        "torch_version": torch.__version__,
    }
    return matrix, diagnostics


def encode_single(
    encoder: LoadedEncoder,
    smiles: str,
    *,
    pooling: PoolingName = "mean",
) -> dict[str, Any]:
    """Encode one molecule and return the intermediate tensors for the trace."""
    import torch

    encoded = tokenise_batch(encoder.tokenizer, [smiles], encoder.max_length)
    with torch.inference_mode():
        outputs = encoder.model(**encoded)
    hidden = outputs.last_hidden_state.detach().to("cpu").numpy()
    mask = encoded["attention_mask"].detach().to("cpu").numpy()
    embedding = pool_hidden_states(hidden, mask, method=pooling)
    return {
        "tokens": encoder.tokenizer.convert_ids_to_tokens(
            encoded["input_ids"][0].tolist()
        ),
        "token_ids": encoded["input_ids"][0].tolist(),
        "attention_mask": mask[0].tolist(),
        "hidden_state_shape": list(hidden.shape),
        "embedding": embedding[0].astype(np.float64),
    }
