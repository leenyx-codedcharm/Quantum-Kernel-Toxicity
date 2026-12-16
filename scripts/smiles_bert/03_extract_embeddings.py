"""Phase B: extract the frozen SMILES-BERT embeddings for a cohort.

The extraction is deterministic, resumable and verified:

* the encoder runs in ``eval()`` mode under ``torch.inference_mode()`` with all
  parameters frozen;
* every batch is written atomically, so a killed process resumes from the last
  complete batch;
* each cached batch carries its ``mol_id``s, its row indices and the SHA-256 of
  each input SMILES, and a resume refuses a batch whose identity does not match;
* the assembled matrix is checksummed and aligned against the curated dataset
  before it is used.

The selected encoder and pooling are read from the selection artefact written
by ``02_select_encoder.py``; this script never chooses them itself.

Cohorts
-------
``pilot``   the verified 512 training + 869 validation molecules.
``full``    the whole ``scaffold_r0`` training partition (7,790) + its 869
            validation molecules.

The test partition is never loaded.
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
    make_cache_key,
    verify_alignment,
)
from qktox.smiles_bert.encoder import encode_smiles, load_encoder
from qktox.smiles_bert.model_registry import MODEL_REGISTRY

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
COHORT_512 = ROOT / "experiments/qere_herg/expanded_v1/data/cohort_512_scaffold_r0.npz"
CACHE_ROOT = ROOT / "results/smiles_bert_hybrid/cache"
OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
SELECTION = OUTPUT_DIR / "SMILES_BERT_MODEL_SELECTION.json"


def load_selection() -> dict[str, Any]:
    if not SELECTION.is_file():
        raise FileNotFoundError(
            "Run scripts/smiles_bert/02_select_encoder.py first; the encoder and "
            "pooling must be chosen on training-side evidence, not here."
        )
    return json.loads(SELECTION.read_text(encoding="utf-8"))


def load_cohort(name: str) -> dict[str, Any]:
    """Return the training and validation rows for one named cohort."""
    frame = pd.read_csv(CURATED)
    payload = json.loads(SPLITS.read_text(encoding="utf-8"))["scaffold_r0"]
    if name == "pilot":
        with np.load(COHORT_512, allow_pickle=False) as archive:
            train_rows = archive["train_row_index"].astype(np.int64)
            validation_rows = archive["validation_row_index"].astype(np.int64)
    elif name == "full":
        train_rows = np.asarray(payload["train"], dtype=np.int64)
        validation_rows = np.asarray(payload["val"], dtype=np.int64)
    else:
        raise ValueError(f"Unknown cohort '{name}'")

    def build(rows: np.ndarray) -> dict[str, Any]:
        return {
            "row_indices": rows,
            "mol_ids": np.asarray(
                [f"herg_karim_{int(row):06d}" for row in rows], dtype=str
            ),
            "smiles": frame["smiles"].to_numpy()[rows].astype(str),
            "labels": frame["label"].to_numpy()[rows].astype(np.int8),
            "scaffolds": frame["scaffold"].fillna("").astype(str).to_numpy()[rows],
        }

    return {
        "name": name,
        "frame": frame,
        "train": build(train_rows),
        "validation": build(validation_rows),
    }


def extract_partition(
    encoder: Any,
    partition: dict[str, Any],
    *,
    pooling: str,
    batch_size: int,
    label: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    key = make_cache_key(
        encoder.candidate,
        pooling,
        encoder.max_length,
        partition["smiles"],
    )
    started = time.perf_counter()

    def progress(done: int, total: int, action: str) -> None:
        if done == total or done % (batch_size * 8) == 0:
            print(
                f"    [{label}] {action} {done}/{total} "
                f"({time.perf_counter() - started:.0f}s)",
                flush=True,
            )

    embeddings, manifest = build_embeddings(
        CACHE_ROOT,
        key,
        partition["mol_ids"],
        partition["row_indices"],
        partition["smiles"],
        lambda chunk: encode_smiles(
            encoder, chunk, pooling=pooling, batch_size=batch_size
        )[0],
        batch_size=batch_size,
        progress=progress,
    )
    manifest["elapsed_seconds"] = float(time.perf_counter() - started)
    return embeddings, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Defaults to SMILES_BERT_EMBEDDING_MANIFEST.json for the cohort.",
    )
    args = parser.parse_args()

    selection = load_selection()
    candidate = MODEL_REGISTRY[selection["selected_candidate"]]
    pooling = selection["selected_pooling"]
    print(
        f"Encoder: {candidate.model_id} @ {candidate.revision[:8]} pooling={pooling}",
        flush=True,
    )

    cohort = load_cohort(args.cohort)
    encoder = load_encoder(candidate)
    print(
        f"device={encoder.device} max_length={encoder.max_length} "
        f"hidden={encoder.hidden_size}",
        flush=True,
    )

    train_embeddings, train_manifest = extract_partition(
        encoder,
        cohort["train"],
        pooling=pooling,
        batch_size=args.batch_size,
        label="train",
    )
    validation_embeddings, validation_manifest = extract_partition(
        encoder,
        cohort["validation"],
        pooling=pooling,
        batch_size=args.batch_size,
        label="validation",
    )

    train_alignment = verify_alignment(
        cohort["train"]["mol_ids"],
        cohort["train"]["row_indices"],
        cohort["train"]["smiles"],
        train_embeddings,
        cohort["frame"],
    )
    validation_alignment = verify_alignment(
        cohort["validation"]["mol_ids"],
        cohort["validation"]["row_indices"],
        cohort["validation"]["smiles"],
        validation_embeddings,
        cohort["frame"],
    )
    if not train_alignment["aligned"] or not validation_alignment["aligned"]:
        raise RuntimeError("Embedding matrix is not aligned with the curated dataset")

    overlap = len(
        set(cohort["train"]["mol_ids"].tolist())
        & set(cohort["validation"]["mol_ids"].tolist())
    )
    if overlap:
        raise RuntimeError(f"Training and validation IDs overlap ({overlap})")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": args.cohort,
        "model_id": candidate.model_id,
        "model_revision": candidate.revision,
        "tokenizer_revision": candidate.revision,
        "pooling": pooling,
        "max_length": int(encoder.max_length),
        "device": encoder.device,
        "hidden_size": int(train_embeddings.shape[1]),
        "frozen_encoder": True,
        "gradient_enabled": False,
        "train": {
            **train_manifest,
            "alignment": train_alignment,
            "n_positive": int(cohort["train"]["labels"].sum()),
            "n_negative": int(
                len(cohort["train"]["labels"]) - cohort["train"]["labels"].sum()
            ),
        },
        "validation": {
            **validation_manifest,
            "alignment": validation_alignment,
            "n_positive": int(cohort["validation"]["labels"].sum()),
            "n_negative": int(
                len(cohort["validation"]["labels"])
                - cohort["validation"]["labels"].sum()
            ),
        },
        "train_validation_id_overlap": overlap,
        "test_partition_loaded": False,
        "test_labels_loaded": False,
        "cache_root": str(CACHE_ROOT.relative_to(ROOT)),
        "note": (
            "The embedding matrices themselves are not committed. They are "
            "regenerated deterministically from the frozen SMILES, the frozen "
            "model revision and the recorded pooling method."
        ),
    }

    output = args.output or (
        OUTPUT_DIR
        / (
            "SMILES_BERT_EMBEDDING_MANIFEST.json"
            if args.cohort == "pilot"
            else f"SMILES_BERT_EMBEDDING_MANIFEST_{args.cohort}.json"
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print(
        f"\nTrain {train_embeddings.shape} checksum "
        f"{train_manifest['embedding_checksum'][:16]}",
        flush=True,
    )
    print(
        f"Validation {validation_embeddings.shape} checksum "
        f"{validation_manifest['embedding_checksum'][:16]}",
        flush=True,
    )
    print(f"Wrote {output.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
