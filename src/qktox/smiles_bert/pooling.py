"""Pooling strategies that turn contextual token states into one molecule vector.

The transformer returns a hidden state for *every* token, including the padding
tokens that were added so that a batch has a rectangular shape. A pooling
strategy reduces ``(batch, tokens, hidden)`` to ``(batch, hidden)``.

Two strategies are implemented:

``cls``
    Take the hidden state of the first token (``<s>`` for RoBERTa, ``[CLS]``
    for BERT). This is always a real token, never padding.

``mean``
    Average the hidden states of the real tokens only, weighted by the
    attention mask. Padding positions are excluded from both the numerator and
    the denominator, so a short molecule padded to a long batch length gets the
    same embedding it would get on its own. This is verified in
    ``tests/test_smiles_bert_embeddings.py``: the embedding of a molecule
    tokenised alone and the embedding of the same molecule inside a padded
    batch agree to floating-point tolerance.

An unmasked mean (averaging over padding too) is deliberately **not**
implemented, because it is silently wrong and is the most common bug in
transformer embedding code.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

PoolingName = Literal["cls", "mean"]

POOLING_NAMES: tuple[str, ...] = ("cls", "mean")


def pool_hidden_states(
    hidden_states: "np.ndarray",
    attention_mask: "np.ndarray",
    method: PoolingName = "mean",
) -> np.ndarray:
    """Reduce ``(batch, tokens, hidden)`` to ``(batch, hidden)``.

    Parameters
    ----------
    hidden_states:
        Float array of shape ``(batch, tokens, hidden)``.
    attention_mask:
        Integer array of shape ``(batch, tokens)`` with ``1`` for real tokens
        and ``0`` for padding.
    method:
        ``"cls"`` or ``"mean"``.
    """
    hidden = np.asarray(hidden_states, dtype=np.float32)
    mask = np.asarray(attention_mask)
    if hidden.ndim != 3:
        raise ValueError(
            f"hidden_states must be (batch, tokens, hidden); got {hidden.shape}"
        )
    if mask.ndim != 2:
        raise ValueError(
            f"attention_mask must be (batch, tokens); got {mask.shape}"
        )
    if mask.shape[0] != hidden.shape[0] or mask.shape[1] != hidden.shape[1]:
        raise ValueError(
            "attention_mask shape "
            f"{mask.shape} does not match hidden_states {hidden.shape}"
        )
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("attention_mask must contain only 0 and 1")
    if (mask.sum(axis=1) == 0).any():
        raise ValueError("Every sequence must contain at least one real token")

    if method == "cls":
        return hidden[:, 0, :].astype(np.float32)
    if method == "mean":
        weights = mask.astype(np.float32)[:, :, None]
        numerator = (hidden * weights).sum(axis=1)
        denominator = weights.sum(axis=1)
        return (numerator / np.maximum(denominator, 1e-9)).astype(np.float32)
    raise ValueError(
        f"Unknown pooling method '{method}'. Known: {', '.join(POOLING_NAMES)}"
    )
