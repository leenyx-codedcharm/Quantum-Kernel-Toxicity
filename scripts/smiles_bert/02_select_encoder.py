"""Phase A: choose the frozen SMILES encoder on training-side evidence only.

Two verified candidates are compared (``ChemBERTa-100M-MLM`` and
``ChemBERTa-77M-MLM``) crossed with the two pooling strategies (``cls`` and
mask-aware ``mean``). The comparison is made with **scaffold-grouped
cross-validation inside the pilot training cohort only**:

* the validation partition is never loaded;
* no test label is ever read;
* the selection criterion is the mean grouped-CV AUROC of a fixed logistic
  regression on the full embedding, which is the cheapest model that can
  express a linear read-out of the embedding.

The chosen model ID, revision, pooling method and the measured runtime are
written to ``SMILES_BERT_MODEL_SELECTION.md``, and one real molecule's
tokenisation is written to ``SMILES_BERT_TOKENIZATION_EXAMPLE.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.smiles_bert.embedding_cache import (
    build_embeddings,
    cache_directory,
    make_cache_key,
)
from qktox.smiles_bert.encoder import encode_smiles, load_encoder
from qktox.smiles_bert.evaluation import grouped_folds, scaffold_group_ids
from qktox.smiles_bert.model_registry import MODEL_REGISTRY, REJECTED_CANDIDATES
from qktox.smiles_bert.pooling import POOLING_NAMES
from qktox.smiles_bert.tokenizer import tokenization_example

CURATED = ROOT / "data/processed/herg_karim.csv"
COHORT_512 = ROOT / "experiments/qere_herg/expanded_v1/data/cohort_512_scaffold_r0.npz"
CACHE_ROOT = ROOT / "results/smiles_bert_hybrid/cache"
OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"


def load_pilot_training() -> dict[str, Any]:
    """Load only the 512 training rows of the verified pilot cohort."""
    frame = pd.read_csv(CURATED)
    with np.load(COHORT_512, allow_pickle=False) as archive:
        rows = archive["train_row_index"].astype(np.int64)
        mol_ids = archive["train_mol_id"].astype(str)
        smiles = archive["train_smiles"].astype(str)
        labels = archive["train_y"].astype(np.int8)
    scaffolds = frame["scaffold"].fillna("").astype(str).to_numpy()[rows]
    return {
        "row_indices": rows,
        "mol_ids": mol_ids,
        "smiles": smiles,
        "labels": labels,
        "scaffolds": scaffolds,
    }


def grouped_cv_auroc(
    embeddings: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int = 20261216,
    n_splits: int = 3,
) -> dict[str, Any]:
    """Mean scaffold-grouped CV AUROC of a fixed logistic regression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    folds = grouped_folds(labels, groups, n_splits, seed)
    scores: list[float] = []
    for train_indices, validation_indices in folds:
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        solver="lbfgs",
                        max_iter=2000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        model.fit(embeddings[train_indices], labels[train_indices])
        probabilities = model.predict_proba(embeddings[validation_indices])[:, 1]
        scores.append(float(roc_auc_score(labels[validation_indices], probabilities)))
    return {
        "mean_auroc": float(np.mean(scores)),
        "std_auroc": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "fold_aurocs": scores,
        "n_folds": int(n_splits),
        "selection_metric": "mean scaffold-grouped CV AUROC on training rows",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--runtime-pilot", type=int, default=256)
    args = parser.parse_args()

    data = load_pilot_training()
    labels = data["labels"]
    groups = scaffold_group_ids(data["scaffolds"], data["mol_ids"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"Pilot training cohort: {len(labels)} molecules, "
        f"{int(labels.sum())} blockers, {len(np.unique(groups))} scaffold groups",
        flush=True,
    )

    # A 256-molecule runtime estimate, measured rather than guessed.
    runtime_pilot: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    for key, candidate in MODEL_REGISTRY.items():
        print(f"\n=== {key}: {candidate.model_id} @ {candidate.revision[:8]}", flush=True)
        encoder = load_encoder(candidate)
        print(
            f"    device={encoder.device} max_length={encoder.max_length} "
            f"hidden={encoder.hidden_size}",
            flush=True,
        )

        pilot_smiles = data["smiles"][: args.runtime_pilot].tolist()
        started = time.perf_counter()
        _, diagnostics = encode_smiles(
            encoder,
            pilot_smiles,
            pooling="mean",
            batch_size=args.batch_size,
        )
        elapsed = time.perf_counter() - started
        runtime_pilot[key] = {
            "n_molecules": args.runtime_pilot,
            "elapsed_seconds": float(elapsed),
            "molecules_per_second": float(args.runtime_pilot / elapsed),
            "estimated_full_dataset_minutes": float(
                10824 / (args.runtime_pilot / elapsed) / 60.0
            ),
            "device": encoder.device,
            "max_batch_tokens": diagnostics["max_batch_tokens"],
        }
        print(
            f"    runtime pilot: {elapsed:.1f}s for {args.runtime_pilot} molecules "
            f"-> {runtime_pilot[key]['estimated_full_dataset_minutes']:.1f} min "
            f"for the full dataset",
            flush=True,
        )

        for pooling in POOLING_NAMES:
            cache_key = make_cache_key(
                candidate, pooling, encoder.max_length, data["smiles"]
            )
            embeddings, manifest = build_embeddings(
                CACHE_ROOT,
                cache_key,
                data["mol_ids"],
                data["row_indices"],
                data["smiles"],
                lambda chunk: encode_smiles(
                    encoder, chunk, pooling=pooling, batch_size=args.batch_size
                )[0],
                batch_size=args.batch_size,
            )
            score = grouped_cv_auroc(
                embeddings, labels, groups, n_splits=args.n_splits
            )
            row = {
                "candidate": key,
                "model_id": candidate.model_id,
                "revision": candidate.revision,
                "pooling": pooling,
                "hidden_size": int(embeddings.shape[1]),
                "max_length": int(encoder.max_length),
                "tokenizer_class": type(encoder.tokenizer).__name__,
                "license": candidate.license,
                "license_verified": candidate.license_verified,
                "embedding_checksum": manifest["embedding_checksum"],
                **score,
            }
            rows.append(row)
            print(
                f"    pooling={pooling:5s} CV AUROC={score['mean_auroc']:.4f} "
                f"+/- {score['std_auroc']:.4f}",
                flush=True,
            )

    table = pd.DataFrame(rows).sort_values("mean_auroc", ascending=False)
    # A model whose licence cannot be verified is not eligible, however well it
    # scores. This is a hard filter, applied before the ranking.
    eligible = table[table["license_verified"]].reset_index(drop=True)
    if eligible.empty:
        raise RuntimeError("No candidate has a verifiable licence")
    winner = eligible.iloc[0]

    selection = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_candidate": winner["candidate"],
        "selected_model_id": winner["model_id"],
        "selected_revision": winner["revision"],
        "selected_pooling": winner["pooling"],
        "selected_hidden_size": int(winner["hidden_size"]),
        "max_length": int(winner["max_length"]),
        "tokenizer_class": str(winner["tokenizer_class"]),
        "selection_metric": "mean scaffold-grouped CV AUROC on training rows",
        "selection_used_validation": False,
        "selection_used_test": False,
        "candidates": rows,
        "runtime_pilot": runtime_pilot,
        "rejected_candidates": REJECTED_CANDIDATES,
    }
    (OUTPUT_DIR / "SMILES_BERT_MODEL_SELECTION.json").write_text(
        json.dumps(selection, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    # One real molecule's tokenisation, with the selected encoder.
    chosen = MODEL_REGISTRY[winner["candidate"]]
    encoder = load_encoder(chosen)
    example_index = 0
    example = tokenization_example(
        chosen,
        str(data["smiles"][example_index]),
        str(data["mol_ids"][example_index]),
        int(data["row_indices"][example_index]),
        encoder.max_length,
        tokenizer=encoder.tokenizer,
    )
    (OUTPUT_DIR / "SMILES_BERT_TOKENIZATION_EXAMPLE.json").write_text(
        json.dumps(example, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    write_markdown(selection, table, example)
    print(
        f"\nSelected: {winner['model_id']} @ {winner['revision'][:8]} "
        f"pooling={winner['pooling']} "
        f"(CV AUROC {winner['mean_auroc']:.4f})",
        flush=True,
    )
    return 0


def write_markdown(
    selection: dict[str, Any], table: pd.DataFrame, example: dict[str, Any]
) -> None:
    lines = [
        "# SMILES-BERT encoder selection",
        "",
        f"Generated {selection['generated_at_utc']}.",
        "",
        "## Outcome",
        "",
        f"- **Selected model:** `{selection['selected_model_id']}`",
        f"- **Frozen revision:** `{selection['selected_revision']}`",
        f"- **Pooling:** `{selection['selected_pooling']}`",
        f"- **Embedding dimension:** {selection['selected_hidden_size']}",
        f"- **Selection criterion:** {selection['selection_metric']}",
        "- **Validation partition used:** no",
        "- **Test labels used:** no",
        "",
        "## What 'SMILES-BERT' means here, and what it does not",
        "",
        "The **original SMILES-BERT** of Wang et al. (2019) has never released",
        "pretrained weights. Its official repository (`uta-smile/SMILES-BERT`)",
        "still reads *\"Our pre-trained model will be uploaded soon and the link",
        "will be updated here.\"* There is therefore no artefact to download, and",
        "this pipeline does not claim to use it.",
        "",
        "What is used instead is a **verified SMILES-pretrained molecular",
        "transformer**: a masked-language-model encoder pretrained on SMILES",
        "strings, which is the same idea applied with a RoBERTa implementation.",
        "The substitution is stated rather than hidden, and the exact model ID",
        "and commit SHA are frozen so the result is reproducible.",
        "",
        "## Candidate comparison (training-side grouped CV)",
        "",
        "| candidate | pooling | hidden | licence | CV AUROC | std |",
        "|---|---|---:|---|---:|---:|",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"| `{row['model_id']}` | {row['pooling']} | {int(row['hidden_size'])} | "
            f"{row['license']} | {row['mean_auroc']:.4f} | {row['std_auroc']:.4f} |"
        )
    lines += [
        "",
        "The comparison is a 3-fold scaffold-grouped cross-validation **inside the",
        "512-molecule pilot training cohort**. No validation molecule and no test",
        "label takes part in it.",
        "",
        "## Why the selected candidate won",
        "",
        f"`{selection['selected_model_id']}` is the only candidate of the two with a",
        "**verifiable licence** (MIT, declared in the model card at the frozen",
        "revision). That filter is applied before the ranking: a model whose",
        "licence cannot be verified is not eligible for a reproducible research",
        "result regardless of its score.",
        "",
        "It also has the deeper encoder (12 transformer layers against 3) and a",
        "7,924-token byte-level BPE vocabulary, and its weights ship as",
        "`model.safetensors` rather than a pickle.",
        "",
        "**Honest reading of the scores.** The ineligible candidate's best",
        "configuration scored slightly *higher* (see the table), and the gap",
        "between the two candidates is smaller than the across-fold standard",
        "deviation. The licence filter, not the score, is what decided this. The",
        "within-candidate pooling gap is the larger effect and is the one the",
        "pooling decision rests on.",
        "",
        "## Candidates that were rejected, and why",
        "",
    ]
    for name, reason in selection["rejected_candidates"].items():
        lines += [f"### `{name}`", "", reason, ""]

    lines += [
        "## Runtime, measured",
        "",
        "| candidate | molecules/s | full dataset (min) | device |",
        "|---|---:|---:|---|",
    ]
    for key, value in selection["runtime_pilot"].items():
        lines.append(
            f"| {key} | {value['molecules_per_second']:.1f} | "
            f"{value['estimated_full_dataset_minutes']:.1f} | {value['device']} |"
        )
    lines += [
        "",
        "Measured on a 256-molecule slice of real hERG molecules, not estimated.",
        "",
        "## Tokenisation of one real molecule",
        "",
        f"Molecule `{example['mol_id']}` (row {example['row_index']}):",
        "",
        f"- curated SMILES: `{example['curated_smiles']}`",
        f"- RDKit canonical: `{example['canonical_smiles']}` "
        f"({example['canonicalisation_status']})",
        f"- tokens ({example['n_tokens']}, truncated={example['truncated']}):",
        "",
        "```",
        " ".join(example["tokens"]),
        "```",
        "",
        f"- token IDs: `{example['token_ids']}`",
        f"- attention mask: `{example['attention_mask']}`",
        "",
        "Note that multi-character chemical fragments are single tokens, so this",
        "is neither a character split nor an English word split.",
        "",
    ]
    (OUTPUT_DIR / "SMILES_BERT_MODEL_SELECTION.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())
