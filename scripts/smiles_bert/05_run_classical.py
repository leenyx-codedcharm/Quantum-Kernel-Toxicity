"""Phase D: the classical version.

Two regimes are run and are always reported as separate rows:

``full``
    the unreduced 768-dimensional SMILES-BERT embedding. This is the SMILES-BERT
    classical baseline and the number to compare against the existing
    ECFP4 + RDKit reference.

``reduced``
    the **identical** 4-D / 8-D matrix that the quantum circuit receives. This
    is the matched comparison: the classical model gets no feature the circuit
    does not get.

Every run also produces training-side scaffold-grouped out-of-fold
predictions, from which a secondary F1 threshold is selected and then applied
unchanged to validation. The primary threshold stays fixed at 0.50.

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
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))
from importlib import import_module

from qktox.smiles_bert.classical import (
    CLASSICAL_MODELS,
    evaluate_run,
    fit_classical,
    oof_probabilities,
)
from qktox.smiles_bert.evaluation import (
    grouped_folds,
    scaffold_group_ids,
    summarise_across_seeds,
)
from qktox.smiles_bert.features import load_cached_embeddings
from qktox.smiles_bert.model_registry import MODEL_REGISTRY

_extract = import_module("03_extract_embeddings")

CACHE_ROOT = ROOT / "results/smiles_bert_hybrid/cache"
OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
FEATURE_DIR = OUTPUT_DIR / "features"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints/classical"
SEED = 20261216

REDUCED_REPRESENTATIONS = ("pca_4d", "pca_8d", "anova_4d", "anova_8d", "pca_16d")


def load_full_embeddings(cohort_name: str, batch_size: int) -> dict[str, Any]:
    """Load the already-extracted full embeddings for the cohort.

    The extraction runs in the transformer environment. This script runs in the
    scientific environment, which has no torch, so it reads the verified batch
    files instead of re-encoding.
    """
    selection = _extract.load_selection()
    candidate = MODEL_REGISTRY[selection["selected_candidate"]]
    pooling = selection["selected_pooling"]
    max_length = int(selection.get("max_length", 510))
    cohort = _extract.load_cohort(cohort_name)
    out: dict[str, Any] = {
        "cohort": cohort,
        "candidate": candidate,
        "pooling": pooling,
        "max_length": max_length,
    }
    for partition in ("train", "validation"):
        values, manifest = load_cached_embeddings(
            CACHE_ROOT,
            candidate,
            pooling,
            max_length,
            cohort[partition]["mol_ids"],
            cohort[partition]["row_indices"],
            cohort[partition]["smiles"],
            batch_size=batch_size,
        )
        out[partition] = values
        out[f"{partition}_manifest"] = manifest
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--oof-folds", type=int, default=3)
    parser.add_argument(
        "--models",
        nargs="*",
        default=list(CLASSICAL_MODELS),
        help="Subset of classifiers to run.",
    )
    parser.add_argument(
        "--representations",
        nargs="*",
        default=list(REDUCED_REPRESENTATIONS),
        help="Reduced representations to run alongside the full embedding.",
    )
    args = parser.parse_args()

    data = load_full_embeddings(args.cohort, args.batch_size)
    cohort = data["cohort"]
    train = cohort["train"]
    validation = cohort["validation"]
    labels = train["labels"]
    groups = scaffold_group_ids(train["scaffolds"], train["mol_ids"])
    folds = grouped_folds(labels, groups, args.oof_folds, SEED)

    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"Cohort={args.cohort} train={len(labels)} validation="
        f"{len(validation['labels'])} folds={args.oof_folds}",
        flush=True,
    )

    # Build the input matrix for every regime from one source of truth.
    inputs: list[dict[str, Any]] = [
        {
            "feature_regime": "full",
            "representation": "smiles_bert_cls_768d",
            "x_train": data["train"],
            "x_validation": data["validation"],
        }
    ]
    for name in args.representations:
        path = FEATURE_DIR / f"{args.cohort}_{name}.npz"
        if not path.is_file():
            print(f"  skipping {name}: run 04_analyze_embeddings.py first", flush=True)
            continue
        with np.load(path, allow_pickle=False) as archive:
            train_ids = archive["train_mol_id"].astype(str)
            validation_ids = archive["validation_mol_id"].astype(str)
            if not np.array_equal(train_ids, train["mol_ids"]):
                raise RuntimeError(f"{name}: training molecule IDs do not match")
            if not np.array_equal(validation_ids, validation["mol_ids"]):
                raise RuntimeError(f"{name}: validation molecule IDs do not match")
            inputs.append(
                {
                    "feature_regime": "reduced",
                    "representation": f"smiles_bert_{name}",
                    "x_train": np.asarray(archive["train"], dtype=np.float64),
                    "x_validation": np.asarray(
                        archive["validation"], dtype=np.float64
                    ),
                }
            )

    metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []

    for entry in inputs:
        representation = entry["representation"]
        x_train = np.asarray(entry["x_train"], dtype=np.float64)
        x_validation = np.asarray(entry["x_validation"], dtype=np.float64)
        print(
            f"\n=== {entry['feature_regime']:8s} {representation} "
            f"({x_train.shape[1]} features)",
            flush=True,
        )

        for model_name in args.models:
            checkpoint = (
                CHECKPOINT_DIR / f"{args.cohort}__{representation}__{model_name}.npz"
            )
            if checkpoint.is_file():
                with np.load(checkpoint, allow_pickle=False) as saved:
                    probabilities = saved["probabilities"].astype(np.float64)
                    oof = saved["oof"].astype(np.float64)
                    fit_seconds = float(saved["fit_seconds"][0])
                print(f"  {model_name}: reused checkpoint", flush=True)
            else:
                started = time.perf_counter()
                run = fit_classical(
                    model_name,
                    x_train,
                    labels,
                    feature_regime=entry["feature_regime"],
                    representation=representation,
                    seed=SEED,
                )
                probabilities = run.predict_proba(x_validation)
                oof = oof_probabilities(model_name, x_train, labels, folds, seed=SEED)
                fit_seconds = run.fit_seconds
                temporary = checkpoint.with_suffix(".npz.tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        probabilities=probabilities,
                        oof=oof,
                        fit_seconds=np.asarray([fit_seconds]),
                    )
                temporary.replace(checkpoint)
                print(
                    f"  {model_name}: fit {fit_seconds:.1f}s "
                    f"({time.perf_counter() - started:.1f}s with OOF)",
                    flush=True,
                )

            run = fit_classical(
                model_name,
                x_train,
                labels,
                feature_regime=entry["feature_regime"],
                representation=representation,
                seed=SEED,
            )
            run.fit_seconds = fit_seconds
            row = evaluate_run(
                run,
                x_validation,
                validation["labels"],
                oof_labels=labels,
                oof_probabilities=oof,
            )
            row["cohort"] = args.cohort
            row["status"] = "completed"
            metric_rows.append(row)
            run_rows.append(
                {
                    "model": model_name,
                    "feature_regime": entry["feature_regime"],
                    "representation": representation,
                    "fit_seconds": fit_seconds,
                    "n_features": int(x_train.shape[1]),
                    "n_train": int(len(labels)),
                    "parameters": json.dumps(run.parameters, sort_keys=True),
                }
            )
            print(
                f"      AUROC={row['auroc']:.4f} F1={row['positive_f1']:.4f} "
                f"MCC={row['mcc']:.4f} "
                f"| OOF-threshold F1={row.get('oof_positive_f1', float('nan')):.4f}",
                flush=True,
            )

            for mol_id, smiles, y_true, probability in zip(
                validation["mol_ids"],
                validation["smiles"],
                validation["labels"],
                probabilities,
            ):
                prediction_rows.append(
                    {
                        "cohort": args.cohort,
                        "model": model_name,
                        "feature_regime": entry["feature_regime"],
                        "representation": representation,
                        "seed": SEED,
                        "mol_id": str(mol_id),
                        "smiles": str(smiles),
                        "y_true": int(y_true),
                        "p_pred": float(probability),
                    }
                )
            for mol_id, y_true, probability in zip(
                train["mol_ids"], labels, oof
            ):
                oof_rows.append(
                    {
                        "cohort": args.cohort,
                        "model": model_name,
                        "feature_regime": entry["feature_regime"],
                        "representation": representation,
                        "seed": SEED,
                        "mol_id": str(mol_id),
                        "y_true": int(y_true),
                        "p_pred": float(probability),
                        "source": "training-side scaffold-grouped out-of-fold",
                    }
                )

    metrics = pd.DataFrame(metric_rows)
    suffix = "" if args.cohort == "pilot" else f"_{args.cohort}"
    metrics.to_csv(OUTPUT_DIR / f"SMILES_BERT_CLASSICAL_RESULTS{suffix}.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        PREDICTION_DIR / f"classical_validation_predictions{suffix}.csv", index=False
    )
    pd.DataFrame(oof_rows).to_csv(
        PREDICTION_DIR / f"classical_oof_predictions{suffix}.csv", index=False
    )
    pd.DataFrame(run_rows).to_csv(
        OUTPUT_DIR / f"SMILES_BERT_CLASSICAL_RUNS{suffix}.csv", index=False
    )

    summary = (
        metrics.groupby(["feature_regime", "representation", "model"], as_index=False)
        .apply(
            lambda group: pd.Series(
                summarise_across_seeds(group.to_dict("records"))
            ),
            include_groups=False,
        )
        if not metrics.empty
        else pd.DataFrame()
    )
    if not summary.empty:
        summary.to_csv(
            OUTPUT_DIR / f"SMILES_BERT_CLASSICAL_SUMMARY{suffix}.csv", index=False
        )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": args.cohort,
        "n_train": int(len(labels)),
        "n_validation": int(len(validation["labels"])),
        "oof_folds": int(args.oof_folds),
        "oof_split": "scaffold-grouped StratifiedGroupKFold",
        "seed": SEED,
        "fixed_threshold": 0.50,
        "oof_threshold_metric": "positive_f1",
        "models": list(args.models),
        "representations": [entry["representation"] for entry in inputs],
        "test_partition_loaded": False,
        "test_labels_loaded": False,
        "validation_used_for_fitting": False,
        "validation_used_for_threshold": False,
        "n_metric_rows": int(len(metrics)),
    }
    (OUTPUT_DIR / f"SMILES_BERT_CLASSICAL_MANIFEST{suffix}.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\nWrote {len(metrics)} rows to SMILES_BERT_CLASSICAL_RESULTS{suffix}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
