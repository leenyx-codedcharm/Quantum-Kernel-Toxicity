"""Phase C: feature-space analysis and training-only dimension reduction.

This script produces three things:

1. **A pooling comparison on training-side evidence only.** The chosen pooling
   is re-checked here against the alternative with the same grouped-CV protocol
   the encoder selection used, and the result is recorded so the choice is
   auditable rather than asserted.

2. **Training-fold-only projections.** For every (method, dimension) pair a
   :class:`TrainOnlyProjection` is fitted on the training rows and then applied
   to validation. The fitted parameters, the PCA explained variance, the ANOVA
   selected indices and the training fold identity are all saved.

3. **Feature-space pictures.** t-SNE and, when ``umap-learn`` is installed,
   UMAP, both fitted on training rows only. These are inspection tools. They
   are not evidence of predictive performance, they never touch test data, and
   they are not used to choose a model.

The reduced matrices that this script writes are the *exact* matrices both the
classical and the quantum arm consume.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.smiles_bert.embedding_cache import build_embeddings, make_cache_key
from qktox.smiles_bert.encoder import encode_smiles, load_encoder
from qktox.smiles_bert.evaluation import grouped_folds, scaffold_group_ids
from qktox.smiles_bert.model_registry import MODEL_REGISTRY
from qktox.smiles_bert.projection import TrainOnlyProjection
from qktox.smiles_bert.visualization import (
    plot_feature_space,
    separability_summary,
    tsne_embedding,
    umap_embedding,
)

sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))
from importlib import import_module

_extract = import_module("03_extract_embeddings")

CURATED = ROOT / "data/processed/herg_karim.csv"
CACHE_ROOT = ROOT / "results/smiles_bert_hybrid/cache"
OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
FEATURE_DIR = OUTPUT_DIR / "features"

ANGLE_SCALE = float(np.pi / 2.0)
RANDOM_STATE = 20261216


def grouped_cv_auroc(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int = 3,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Grouped-CV AUROC of a fixed logistic regression, training rows only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    folds = grouped_folds(labels, groups, n_splits, seed)
    scores = []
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
        model.fit(features[train_indices], labels[train_indices])
        probabilities = model.predict_proba(features[validation_indices])[:, 1]
        scores.append(float(roc_auc_score(labels[validation_indices], probabilities)))
    return {
        "mean_auroc": float(np.mean(scores)),
        "std_auroc": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "fold_aurocs": scores,
        "n_folds": int(n_splits),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--oof-folds", type=int, default=3)
    parser.add_argument("--skip-pooling-check", action="store_true")
    args = parser.parse_args()

    # The figure filenames are fixed by the deliverables list, so a non-pilot
    # cohort must write its pictures elsewhere rather than overwrite the
    # pilot's. The JSON report below is already suffixed; the figures were not,
    # which would have silently replaced the pilot evidence with a picture of a
    # different cohort.
    figure_suffix = "" if args.cohort == "pilot" else f"_{args.cohort}"

    selection = _extract.load_selection()
    candidate = MODEL_REGISTRY[selection["selected_candidate"]]
    pooling = selection["selected_pooling"]
    cohort = _extract.load_cohort(args.cohort)
    train = cohort["train"]
    validation = cohort["validation"]
    labels = train["labels"]
    groups = scaffold_group_ids(train["scaffolds"], train["mol_ids"])

    encoder = load_encoder(candidate)
    print(
        f"Encoder {candidate.model_id} pooling={pooling} cohort={args.cohort}",
        flush=True,
    )

    train_key = make_cache_key(candidate, pooling, encoder.max_length, train["smiles"])
    validation_key = make_cache_key(
        candidate, pooling, encoder.max_length, validation["smiles"]
    )
    train_embeddings, _ = build_embeddings(
        CACHE_ROOT,
        train_key,
        train["mol_ids"],
        train["row_indices"],
        train["smiles"],
        lambda chunk: encode_smiles(
            encoder, chunk, pooling=pooling, batch_size=args.batch_size
        )[0],
        batch_size=args.batch_size,
    )
    validation_embeddings, _ = build_embeddings(
        CACHE_ROOT,
        validation_key,
        validation["mol_ids"],
        validation["row_indices"],
        validation["smiles"],
        lambda chunk: encode_smiles(
            encoder, chunk, pooling=pooling, batch_size=args.batch_size
        )[0],
        batch_size=args.batch_size,
    )
    print(
        f"Embeddings: train {train_embeddings.shape} "
        f"validation {validation_embeddings.shape}",
        flush=True,
    )

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": args.cohort,
        "model_id": candidate.model_id,
        "model_revision": candidate.revision,
        "pooling": pooling,
        "embedding_dimension": int(train_embeddings.shape[1]),
        "n_train": int(len(labels)),
        "n_validation": int(len(validation["labels"])),
        "selection_used_validation": False,
        "selection_used_test": False,
    }

    # ---- 1. pooling comparison, training side only ----------------------
    if not args.skip_pooling_check:
        pooling_rows: list[dict[str, Any]] = []
        for method in ("cls", "mean"):
            key = make_cache_key(candidate, method, encoder.max_length, train["smiles"])
            values, _ = build_embeddings(
                CACHE_ROOT,
                key,
                train["mol_ids"],
                train["row_indices"],
                train["smiles"],
                lambda chunk: encode_smiles(
                    encoder, chunk, pooling=method, batch_size=args.batch_size
                )[0],
                batch_size=args.batch_size,
            )
            score = grouped_cv_auroc(values, labels, groups, n_splits=args.oof_folds)
            pooling_rows.append(
                {
                    "pooling": method,
                    "hidden_size": int(values.shape[1]),
                    **score,
                    "selected": method == pooling,
                }
            )
            print(
                f"  pooling={method:5s} grouped-CV AUROC={score['mean_auroc']:.4f} "
                f"+/- {score['std_auroc']:.4f}",
                flush=True,
            )
        report["pooling_comparison"] = {
            "rows": pooling_rows,
            "selected_pooling": pooling,
            "protocol": (
                f"{args.oof_folds}-fold scaffold-grouped CV inside the training "
                "cohort; no validation molecule and no test label participates"
            ),
        }

    # ---- 2. training-only projections -----------------------------------
    projections: list[dict[str, Any]] = []
    for method in ("pca", "anova"):
        for dimension in (4, 8):
            projection = TrainOnlyProjection(
                method=method,
                n_components=dimension,
                scale=True,
                angle_scale=ANGLE_SCALE,
                random_state=RANDOM_STATE,
            )
            if method == "anova":
                projection.fit_anova(
                    train_embeddings, labels, fold_name=f"{args.cohort}_train"
                )
            else:
                projection.fit(train_embeddings, fold_name=f"{args.cohort}_train")

            reduced_train = projection.transform(train_embeddings)
            reduced_validation = projection.transform(validation_embeddings)
            angles_train = projection.to_angles(reduced_train)

            name = f"{method}_{dimension}d"
            np.savez_compressed(
                FEATURE_DIR / f"{args.cohort}_{name}.npz",
                train=reduced_train,
                validation=reduced_validation,
                train_angles=angles_train,
                validation_angles=projection.to_angles(reduced_validation),
                train_mol_id=train["mol_ids"],
                validation_mol_id=validation["mol_ids"],
                train_y=labels,
                validation_y=validation["labels"],
            )
            projection.save(FEATURE_DIR / f"{args.cohort}_{name}_projection.json")

            score = grouped_cv_auroc(
                reduced_train, labels, groups, n_splits=args.oof_folds
            )
            row = {
                "name": name,
                "method": method,
                "reduced_dimension": dimension,
                "original_dimension": int(train_embeddings.shape[1]),
                "training_fold": projection.training_fold,
                "n_train": projection.n_train,
                "reduced_train_mean_auroc": score["mean_auroc"],
                "reduced_train_std_auroc": score["std_auroc"],
                "explained_variance_ratio": (
                    projection.explained_variance_ratio_.tolist()
                    if projection.explained_variance_ratio_ is not None
                    else None
                ),
                "explained_variance_total": (
                    float(projection.explained_variance_ratio_.sum())
                    if projection.explained_variance_ratio_ is not None
                    else None
                ),
                "selected_indices": (
                    projection.selected_indices_.tolist()
                    if projection.selected_indices_ is not None
                    else None
                ),
                "angles": projection.angle_report(
                    reduced_train, reduced_validation
                ),
                "fitted_on": "training rows only",
            }
            projections.append(row)
            print(
                f"  projection {name:10s} grouped-CV AUROC="
                f"{score['mean_auroc']:.4f} "
                + (
                    f"explained variance={row['explained_variance_total']:.3f}"
                    if row["explained_variance_total"] is not None
                    else f"selected {dimension} features"
                ),
                flush=True,
            )

    # The 16-dimensional classical comparison point.
    projection16 = TrainOnlyProjection(
        method="pca",
        n_components=16,
        scale=True,
        angle_scale=None,
        random_state=RANDOM_STATE,
    ).fit(train_embeddings, fold_name=f"{args.cohort}_train")
    reduced16_train = projection16.transform(train_embeddings)
    reduced16_validation = projection16.transform(validation_embeddings)
    np.savez_compressed(
        FEATURE_DIR / f"{args.cohort}_pca_16d.npz",
        train=reduced16_train,
        validation=reduced16_validation,
        train_mol_id=train["mol_ids"],
        validation_mol_id=validation["mol_ids"],
        train_y=labels,
        validation_y=validation["labels"],
    )
    projection16.save(FEATURE_DIR / f"{args.cohort}_pca_16d_projection.json")
    score16 = grouped_cv_auroc(reduced16_train, labels, groups, n_splits=args.oof_folds)
    projections.append(
        {
            "name": "pca_16d",
            "method": "pca",
            "reduced_dimension": 16,
            "original_dimension": int(train_embeddings.shape[1]),
            "training_fold": projection16.training_fold,
            "n_train": projection16.n_train,
            "reduced_train_mean_auroc": score16["mean_auroc"],
            "reduced_train_std_auroc": score16["std_auroc"],
            "explained_variance_ratio": projection16.explained_variance_ratio_.tolist(),
            "explained_variance_total": float(
                projection16.explained_variance_ratio_.sum()
            ),
            "selected_indices": None,
            "angles": None,
            "fitted_on": "training rows only",
            "purpose": "classical comparison point only; not fed to the circuit",
        }
    )
    report["projections"] = projections

    # ---- 3. feature-space pictures, training rows only -------------------
    figures: dict[str, Any] = {}
    coordinates, tsne_info = tsne_embedding(
        train_embeddings, random_state=RANDOM_STATE
    )
    figures["tsne"] = {
        **tsne_info,
        **plot_feature_space(
            coordinates,
            labels,
            groups=train["scaffolds"],
            title=(
                f"SMILES-BERT embeddings ({candidate.model_id.split('/')[-1]}, "
                f"{pooling} pooling) - t-SNE of training molecules"
            ),
            subtitle=(
                "Fitted on training rows only. A 2-D picture is an inspection "
                "tool, not evidence of predictive performance."
            ),
            path=OUTPUT_DIR / f"SMILES_BERT_FEATURE_SPACE_TSNE{figure_suffix}.png",
        ),
        "separability": separability_summary(coordinates, labels),
    }
    print("  wrote t-SNE figure", flush=True)

    umap_result = umap_embedding(
        train_embeddings,
        validation_embeddings,
        random_state=RANDOM_STATE,
    )
    if umap_result is None:
        figures["umap"] = {
            "available": False,
            "reason": "umap-learn is not installed in this environment",
        }
        print("  UMAP unavailable (umap-learn not installed)", flush=True)
    else:
        train_coordinates, validation_coordinates, umap_info = umap_result
        figures["umap"] = {
            "available": True,
            **umap_info,
            **plot_feature_space(
                train_coordinates,
                labels,
                groups=train["scaffolds"],
                title=(
                    f"SMILES-BERT embeddings ({candidate.model_id.split('/')[-1]}, "
                    f"{pooling} pooling) - UMAP fitted on training molecules"
                ),
                subtitle=(
                    "Open circles are validation molecules projected into the "
                    "training-fitted manifold. A 2-D picture is an inspection "
                    "tool, not evidence of predictive performance."
                ),
                path=OUTPUT_DIR / f"SMILES_BERT_FEATURE_SPACE_UMAP{figure_suffix}.png",
                other_coordinates=validation_coordinates,
                other_labels=validation["labels"],
            ),
            "separability": separability_summary(train_coordinates, labels),
        }
        print("  wrote UMAP figure", flush=True)

    report["figures"] = figures

    # The classical and the quantum arm consume the same reduced matrix, so a
    # picture of that matrix is the one that matters for the comparison.
    for name in ("pca_4d", "pca_8d"):
        with np.load(FEATURE_DIR / f"{args.cohort}_{name}.npz", allow_pickle=False) as archive:
            reduced = archive["train"]
        coordinates, info = tsne_embedding(reduced, random_state=RANDOM_STATE)
        figures[f"tsne_{name}"] = {
            **info,
            **plot_feature_space(
                coordinates,
                labels,
                title=f"Reduced input to both arms - {name} (t-SNE, training rows)",
                subtitle=(
                    "This is the matrix the classical and the quantum model "
                    "both receive. It is an inspection tool only."
                ),
                path=(
                    OUTPUT_DIR
                    / f"SMILES_BERT_REDUCED_{name.upper()}_TSNE{figure_suffix}.png"
                ),
            ),
            "separability": separability_summary(coordinates, labels),
        }

    report["caveat"] = (
        "t-SNE and UMAP are visualisation tools. A picture that looks "
        "separated does not show that a model generalises, and a picture that "
        "looks mixed does not show that it cannot. No model, pooling method or "
        "projection was selected on the basis of these plots, and no test data "
        "was used to make them."
    )

    output = OUTPUT_DIR / (
        "SMILES_BERT_FEATURE_ANALYSIS.json"
        if args.cohort == "pilot"
        else f"SMILES_BERT_FEATURE_ANALYSIS_{args.cohort}.json"
    )
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {output.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
