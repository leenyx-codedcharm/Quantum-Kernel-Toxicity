"""Verified Hugging Face model identifiers for the SMILES transformer arm.

Every entry records what was actually checked against the Hugging Face Hub on
2026-12-16: the model ID, the commit SHA that is frozen for reproducibility,
the architecture, the hidden dimension, the maximum sequence length the
position embeddings support, the declared licence, the tokenizer class and the
paper the pretraining is attributed to.

The *original* SMILES-BERT of Wang et al. (2019) is deliberately **not** in
this registry. Its official repository (``uta-smile/SMILES-BERT``) still
states "Our pre-trained model will be uploaded soon and the link will be
updated here", so no pretrained weights exist to download. The repository
models that carry the name ``SMILES_BERT`` on the Hub are third-party
re-implementations without a licence, a paper or a stated pretraining corpus,
so they cannot be used for a reproducible result. See
``docs/smiles_bert_hybrid_pipeline.md`` for the full selection record.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelCandidate:
    """One verified pretrained molecular transformer."""

    key: str
    model_id: str
    revision: str
    architecture: str
    hidden_size: int
    num_layers: int
    num_heads: int
    max_position_embeddings: int
    vocab_size: int
    tokenizer_class: str
    special_tokens: tuple[str, ...]
    license: str
    license_verified: bool
    pretraining_corpus: str
    paper: str
    supports_auto_tokenizer: bool
    supports_auto_model: bool
    trust_remote_code_required: bool
    notes: str = ""
    package_versions: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_REGISTRY: dict[str, ModelCandidate] = {
    "chemberta_100m": ModelCandidate(
        key="chemberta_100m",
        model_id="DeepChem/ChemBERTa-100M-MLM",
        revision="f5c45f44d3061f0346888f5c09db17ec1146d29d",
        architecture="RobertaForMaskedLM (RoBERTa encoder, 12 layers)",
        hidden_size=768,
        num_layers=12,
        num_heads=12,
        max_position_embeddings=512,
        vocab_size=7924,
        tokenizer_class="RobertaTokenizerFast (byte-level BPE)",
        special_tokens=("<s>", "</s>", "<pad>", "<mask>", "<unk>"),
        license="MIT",
        license_verified=True,
        pretraining_corpus=(
            "Subset of 100M molecules from ZINC20, masked language modelling "
            "(stated in the model card on the frozen revision)"
        ),
        paper=(
            "Chithrananda, S., Grand, G., & Ramsundar, B. (2020). ChemBERTa: "
            "Large-Scale Self-Supervised Pretraining for Molecular Property "
            "Prediction. arXiv:2010.09885"
        ),
        supports_auto_tokenizer=True,
        supports_auto_model=True,
        trust_remote_code_required=False,
        notes=(
            "RoBERTa architecture, not BERT. The byte-level BPE tokenizer "
            "merges common SMILES fragments such as 'ccc' and 'CCNC' into "
            "single tokens, so tokenisation is NOT character-level and is "
            "definitely not English word tokenisation. The repository ships "
            "model.safetensors, so no pickle loading is required."
        ),
        package_versions={
            "torch": "2.5.1",
            "transformers": "4.46.3",
            "tokenizers": "0.20.3",
        },
    ),
    "chemberta_77m": ModelCandidate(
        key="chemberta_77m",
        model_id="DeepChem/ChemBERTa-77M-MLM",
        revision="ed8a5374f2024ec8da53760af91a33fb8f6a15ff",
        architecture="RobertaForMaskedLM (RoBERTa encoder, 3 layers)",
        hidden_size=384,
        num_layers=3,
        num_heads=12,
        max_position_embeddings=515,
        vocab_size=600,
        tokenizer_class="RobertaTokenizerFast (byte-level BPE)",
        special_tokens=("[CLS]", "[SEP]", "[PAD]", "[MASK]", "[UNK]"),
        license="undeclared",
        license_verified=False,
        pretraining_corpus=(
            "Not documented. The repository has no model card, so the "
            "pretraining corpus, its size and the objective cannot be "
            "verified from the artefact."
        ),
        paper=(
            "The 77M release is commonly attributed to the ChemBERTa work "
            "(arXiv:2010.09885), which describes pretraining on 77M unique "
            "PubChem SMILES, but the model repository itself does not state "
            "this, so the attribution is unverified for this checkpoint."
        ),
        supports_auto_tokenizer=True,
        supports_auto_model=True,
        trust_remote_code_required=False,
        notes=(
            "Only 3 transformer layers and a 600-token vocabulary, and the "
            "weights are stored as pytorch_model.bin (a pickle). Kept as a "
            "comparison candidate, not as the frozen encoder."
        ),
        package_versions={
            "torch": "2.5.1",
            "transformers": "4.46.3",
            "tokenizers": "0.20.3",
        },
    ),
}

#: Candidate keys that are not usable for a reproducible result, with reasons.
REJECTED_CANDIDATES: dict[str, str] = {
    "uta-smile/SMILES-BERT": (
        "The original SMILES-BERT (Wang et al. 2019). The official GitHub "
        "README states the pretrained model 'will be uploaded soon'; no "
        "weights have ever been released, so there is nothing to load."
    ),
    "JuIm/SMILES_BERT": (
        "Third-party re-implementation trained on 50k BindingDB SMILES. No "
        "licence, no paper, and a 52,000-token vocabulary that implies an "
        "English-derived tokenizer rather than a molecular one."
    ),
    "unikei/bert-base-smiles": (
        "Genuine SMILES-pretrained BERT (MLM plus molecular-formula validity, "
        "ChEMBL corpus, cited by Jouary et al. 2025), but licensed under "
        "BigScience OpenRAIL-M, which is a use-restricted licence rather than "
        "a permissive one, and it is a 438 MB download with a "
        "bert-base-uncased-derived vocabulary."
    ),
    "nepp1d0/Bert-pretrained-smilesBindingDB": (
        "No model card, no licence and no stated pretraining corpus; the "
        "repository ships only pytorch_model.bin with a minimal config."
    ),
    "Shoriful025/chemical_structure_smiles_bert": (
        "Apache-2.0, but the repository contains no weights at all - only a "
        "config.json and a README that describes a 'custom regex-based "
        "tokenizer' which is not shipped, so the model cannot be loaded."
    ),
}


def resolve_candidate(key: str) -> ModelCandidate:
    """Return one verified candidate by registry key."""
    if key not in MODEL_REGISTRY:
        known = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Unknown model candidate '{key}'. Known: {known}")
    return MODEL_REGISTRY[key]
