"""Transparent SMILES-BERT molecular embedding pipeline.

The package implements the input-to-embedding half of a matched
classical/quantum experiment:

``SMILES -> RDKit validation -> pretrained tokenizer -> frozen transformer
-> pooling -> training-only projection -> {classical model | VQC}``

Both branches consume the *same* embedding matrix, the *same* pooling, the
*same* training-fitted scaler and the *same* dimension reduction, so the only
difference between the two arms is the classifier that consumes the reduced
features.

Sub-modules
-----------
``model_registry``  Verified Hugging Face model identifiers and revisions.
``tokenizer``       Canonicalisation and tokenisation of SMILES strings.
``encoder``         Frozen transformer inference and pooling.
``pooling``         CLS and attention-mask-aware mean pooling.
``embedding_cache`` Resumable, checksummed, molecule-ID-verified cache.
``projection``      Training-fold-only scaler and dimension reduction.
``classical``       Classical classifiers over full and reduced embeddings.
``quantum``         PennyLane VQC over the identical reduced embeddings.
``evaluation``      Metrics, thresholds and the training-side OOF protocol.
``visualization``   t-SNE / UMAP feature-space inspection.
``trace``           Per-molecule white-box processing trace.
"""

from .model_registry import MODEL_REGISTRY, ModelCandidate, resolve_candidate

__all__ = ["MODEL_REGISTRY", "ModelCandidate", "resolve_candidate"]
