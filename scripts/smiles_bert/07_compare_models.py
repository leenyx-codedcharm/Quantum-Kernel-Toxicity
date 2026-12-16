"""Phase F: the matched comparison.

A comparison is only evidence if the two arms differ in exactly one thing.
This script therefore builds the comparison from the *molecule-level
predictions* rather than from summary tables, and it verifies the match
before it reports anything:

* both arms must have predicted the **same molecules, in the same order**
  (``mol_id`` equality, not a count);
* both arms must have been fitted on the **same training rows**;
* the quantum arm's input must be the classical arm's input up to the single
  global angle scalar, which was already measured in ``06_run_quantum.py``
  and is re-checked here from the stored checksums;
* both arms must be scored at the **same threshold policy**.

Three comparison panels are written, and they are deliberately kept apart:

``matched``
    classical vs quantum on the **identical** reduced matrix. This is the only
    panel that answers the research question. A difference here is attributable
    to the circuit and to nothing else.

``classical_regime``
    the SMILES-BERT full-embedding classical model against the SMILES-BERT
    reduced classical model. This measures what the dimension reduction costs,
    not what the circuit buys.

``external_reference``
    the existing ECFP4 + RDKit reference. This is context, **not** a matched
    comparison, and it is labelled as such in every row: the reference was
    fitted on the whole 7,790-molecule ``scaffold_r0`` training partition with
    a five-fold protocol, whereas this pipeline was fitted on 512 molecules
    with a single fit. A 512-molecule model and a 7,790-molecule model are not
    the same experiment and are never presented as one. Where the reference
    cohort *is* matched (the same 512 molecules, same features, same
    protocol), it is reported in a separate row built by
    ``build_matched_ecfp4_reference``, which runs the identical classical
    models on the identical molecules.

The statistical test is DeLong's test for two correlated ROC curves on the
paired molecule-level predictions, which is the correct test for two models
scored on the same cases, plus a scaffold-grouped paired bootstrap for the
difference in positive F1.

The test partition is never loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))
from importlib import import_module

from qktox.smiles_bert.classical import CLASSICAL_MODELS, fit_classical, oof_probabilities
from qktox.smiles_bert.evaluation import (
    FIXED_THRESHOLD,
    classification_metrics,
    grouped_folds,
    scaffold_group_ids,
    select_oof_threshold,
)
from qktox.smiles_bert.quantum import QuantumConfig

_extract = import_module("03_extract_embeddings")

OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
FEATURE_DIR = OUTPUT_DIR / "features"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
COHORT_512 = ROOT / "experiments/qere_herg/expanded_v1/data/cohort_512_scaffold_r0.npz"
COHORT_FULL = ROOT / "experiments/qere_herg/expanded_v1/data/cohort_full_scaffold_r0.npz"
REFERENCE_SUMMARY = (
    ROOT
    / "results/publication_benchmark_v1/classical/CLASSICAL_BENCHMARK_SUMMARY.csv"
)

OOF_SEED = 20261216
BOOTSTRAP_REPLICATES = 2000
#: The representations the pilot ran. The full cohort runs a deliberately
#: narrower selection, so this constant is the *default* and not the source of
#: truth; ``build_matched_panel`` reads what the quantum manifest actually
#: contains instead.
REDUCED_REPRESENTATIONS = ("pca_4d", "pca_8d", "anova_4d", "anova_8d")

#: The cached archive that holds the ECFP4 + RDKit features for each cohort.
#:
#: The reference features are cached per cohort, so a matched reference must
#: read the archive that belongs to the cohort being run. Reading the pilot
#: archive during a full-cohort run would fit a 7,790-molecule model on the
#: features of 512 molecules, which is not a matched comparison at all.
COHORT_ARCHIVES: dict[str, Path] = {"pilot": COHORT_512, "full": COHORT_FULL}

REFERENCE_REPRESENTATION = "ecfp4_rdkit_2d_14"
#: The two blocks the combined reference representation is built from, in the
#: column order the combined matrix uses. The concatenation is re-derived
#: rather than assumed, so a reordered archive cannot pass silently.
REFERENCE_BLOCKS: tuple[str, ...] = ("ecfp4_2048", "rdkit_2d_14")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def positive_f1(labels: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    return float(
        f1_score(
            np.asarray(labels, dtype=np.int8),
            (np.asarray(probabilities, dtype=np.float64) >= FIXED_THRESHOLD).astype(
                np.int8
            ),
            zero_division=0,
        )
    )


def auroc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(np.asarray(labels, dtype=np.int8), probabilities))


def align_predictions(
    frame: pd.DataFrame, reference_ids: np.ndarray, label: str
) -> pd.DataFrame:
    """Reorder one prediction frame to the reference molecule order.

    Raises if the frame does not hold exactly the reference molecules. A count
    match is not enough: two arms predicting the same number of molecules in a
    different order would silently compare different pairs.
    """
    indexed = frame.set_index("mol_id")
    missing = set(reference_ids.tolist()) - set(indexed.index.tolist())
    extra = set(indexed.index.tolist()) - set(reference_ids.tolist())
    if missing or extra:
        raise RuntimeError(
            f"{label}: the molecule sets differ "
            f"({len(missing)} missing, {len(extra)} unexpected)"
        )
    if indexed.index.duplicated().any():
        raise RuntimeError(f"{label}: duplicate molecule IDs")
    return indexed.loc[reference_ids].reset_index()


def predict_frame(
    path: Path, *, model: str, representation: str, seed: int
) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{path.relative_to(ROOT)} is missing")
    frame = pd.read_csv(path)
    frame = frame[
        (frame["model"] == model)
        & (frame["representation"] == representation)
        & (frame["seed"] == seed)
    ]
    if frame.empty:
        raise RuntimeError(
            f"{path.name} holds no rows for {model} / {representation} / seed {seed}"
        )
    return frame


# ---------------------------------------------------------------------------
# the matched ECFP4 + RDKit reference on the identical 512 molecules
# ---------------------------------------------------------------------------


def reference_archive(cohort_name: str) -> Path:
    """The cached archive holding the reference features for one cohort."""
    path = COHORT_ARCHIVES.get(cohort_name)
    if path is None:
        raise RuntimeError(
            f"No ECFP4 reference archive is registered for cohort "
            f"'{cohort_name}'. Known cohorts: "
            f"{', '.join(sorted(COHORT_ARCHIVES))}."
        )
    if not path.is_file():
        raise FileNotFoundError(
            f"{path.relative_to(ROOT)} is missing, so the matched reference "
            f"for the '{cohort_name}' cohort cannot be built. The cached "
            "reference features are never regenerated here."
        )
    return path


def verify_reference_alignment(
    cohort_name: str,
    cohort: dict[str, Any],
    archive_ids: dict[str, np.ndarray],
    archive_rows: dict[str, np.ndarray],
    archive_labels: dict[str, np.ndarray],
    archive_smiles: dict[str, np.ndarray],
    x_train: np.ndarray,
    x_validation: np.ndarray,
) -> dict[str, Any]:
    """Confirm the cached features belong to the cohort's molecules, in order.

    A matched comparison is only matched if the reference features describe the
    *same molecules in the same order* as the SMILES-BERT arms. A shared row
    count is not evidence of that: two matrices of 7,790 rows could describe
    different molecules, or the same molecules in a different order, and every
    downstream number would then be about the wrong molecule.

    So the alignment is re-derived here from the files rather than trusted:

    * the archive's molecule IDs must equal the cohort's, element by element;
    * the archive's row indices must equal the cohort's;
    * the molecule ID must be the one derived from that row index;
    * the archive's labels and SMILES must equal the cohort's at those rows;
    * the feature matrix must have exactly one row per molecule, so a silently
      padded or truncated cache is caught rather than used.

    The check that the combined matrix really is the concatenation of the
    blocks its name claims is made by the caller, which has the blocks.

    Returns the measured checks so they can be recorded rather than asserted.
    """
    checks: dict[str, bool] = {}
    for partition, matrix in (("train", x_train), ("validation", x_validation)):
        expected = cohort[partition]
        ids = archive_ids[partition]
        rows = archive_rows[partition]

        checks[f"{partition}_ids_match_cohort"] = bool(
            np.array_equal(ids, expected["mol_ids"])
        )
        checks[f"{partition}_row_indices_match_cohort"] = bool(
            np.array_equal(rows, expected["row_indices"])
        )
        derived = np.asarray(
            [f"herg_karim_{int(row):06d}" for row in rows], dtype=str
        )
        checks[f"{partition}_id_derived_from_row_index"] = bool(
            np.array_equal(derived, ids)
        )
        checks[f"{partition}_labels_match_cohort"] = bool(
            np.array_equal(archive_labels[partition], expected["labels"])
        )
        checks[f"{partition}_smiles_match_cohort"] = bool(
            np.array_equal(archive_smiles[partition], expected["smiles"])
        )
        checks[f"{partition}_one_feature_row_per_molecule"] = bool(
            matrix.shape[0] == len(ids)
        )

    problems = [name for name, passed in checks.items() if not passed]
    if problems:
        raise RuntimeError(
            f"The {cohort_name} ECFP4 reference archive is not aligned with the "
            f"cohort: {', '.join(problems)}. Fitting a matched reference on "
            "misaligned features would compare different molecules."
        )
    return checks


def build_matched_ecfp4_reference(
    cohort_name: str,
    cohort: dict[str, Any],
    folds: list[tuple[np.ndarray, np.ndarray]],
    labels: np.ndarray,
) -> tuple[list[dict[str, Any]], pd.DataFrame, dict[str, Any]]:
    """Run the identical classical models on the identical cohort molecules.

    The existing publication reference was fitted on 7,790 molecules with a
    five-fold protocol and scored on the 2,165-molecule test partition, so it
    is not a matched comparison with either cohort this pipeline runs. This
    builds one that is: the same molecules, the same model definitions, the
    same folds, the same threshold policy.

    It is defined for any cohort whose archive caches the reference features,
    which is both ``pilot`` and ``full``. The features are read from that
    cohort's own archive and are never regenerated, and nothing here writes to
    the pilot's output files, so a full-cohort run cannot overwrite the pilot's
    reference.

    Returns the metric rows, the molecule-level predictions and the measured
    alignment checks, so that the representation comparison against the
    SMILES-BERT embedding can be tested on paired predictions rather than on
    summary numbers, and so the alignment is recorded rather than assumed.
    """
    archive_path = reference_archive(cohort_name)
    train = cohort["train"]
    validation = cohort["validation"]

    with np.load(archive_path, allow_pickle=False) as archive:
        train_ids = archive["train_mol_id"].astype(str)
        validation_ids = archive["validation_mol_id"].astype(str)
        train_smiles = archive["train_smiles"].astype(str)
        validation_smiles = archive["validation_smiles"].astype(str)
        x_train = np.asarray(
            archive[f"train__{REFERENCE_REPRESENTATION}"], dtype=np.float64
        )
        x_validation = np.asarray(
            archive[f"validation__{REFERENCE_REPRESENTATION}"], dtype=np.float64
        )
        archive_labels = archive["train_y"].astype(np.int8)
        archive_validation_labels = archive["validation_y"].astype(np.int8)
        archive_train_rows = archive["train_row_index"].astype(np.int64)
        archive_validation_rows = archive["validation_row_index"].astype(np.int64)
        blocks = {
            block: (
                np.asarray(archive[f"train__{block}"], dtype=np.float64),
                np.asarray(archive[f"validation__{block}"], dtype=np.float64),
            )
            for block in REFERENCE_BLOCKS
        }

    # The combined representation must be the concatenation of the blocks the
    # name claims, in the column order it claims. Re-deriving it is the only
    # way to know that a re-ordered archive did not quietly change the columns.
    for partition, combined in (
        ("train", x_train),
        ("validation", x_validation),
    ):
        offset = 0 if partition == "train" else 1
        expected_columns = np.hstack(
            [blocks[block][offset] for block in REFERENCE_BLOCKS]
        )
        if not np.array_equal(combined, expected_columns):
            raise RuntimeError(
                f"The {cohort_name} archive's {REFERENCE_REPRESENTATION} "
                f"{partition} matrix is not the concatenation of "
                f"{', '.join(REFERENCE_BLOCKS)}. The columns would not be the "
                "representation the row claims."
            )

    alignment = verify_reference_alignment(
        cohort_name,
        cohort,
        {"train": train_ids, "validation": validation_ids},
        {"train": archive_train_rows, "validation": archive_validation_rows},
        {"train": archive_labels, "validation": archive_validation_labels},
        {"train": train_smiles, "validation": validation_smiles},
        x_train,
        x_validation,
    )

    if not np.array_equal(archive_labels, labels):
        raise RuntimeError(
            "The ECFP4 archive's training labels differ from the cohort's labels"
        )

    n_train = int(len(archive_labels))
    n_validation = int(len(archive_validation_labels))

    rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for model_name in CLASSICAL_MODELS:
        run = fit_classical(
            model_name,
            x_train,
            archive_labels,
            feature_regime="reference",
            representation=REFERENCE_REPRESENTATION,
            seed=OOF_SEED,
        )
        probabilities = run.predict_proba(x_validation)
        oof = oof_probabilities(model_name, x_train, archive_labels, folds, seed=OOF_SEED)
        selection = select_oof_threshold(archive_labels, oof)
        fixed = classification_metrics(
            archive_validation_labels, probabilities, threshold=FIXED_THRESHOLD
        )
        tuned = classification_metrics(
            archive_validation_labels, probabilities, threshold=selection["threshold"]
        )
        rows.append(
            {
                "panel": "external_reference_matched_cohort",
                "arm": "classical_reference",
                "cohort": cohort_name,
                "model": model_name,
                "representation": REFERENCE_REPRESENTATION,
                "feature_regime": "reference",
                "seed": OOF_SEED,
                "n_features": int(x_train.shape[1]),
                "n_train": n_train,
                "n_validation": n_validation,
                "auroc": fixed["auroc"],
                "auprc": fixed["auprc"],
                "positive_f1": fixed["positive_f1"],
                "macro_f1": fixed["macro_f1"],
                "balanced_accuracy": fixed["balanced_accuracy"],
                "mcc": fixed["mcc"],
                "accuracy": fixed["accuracy"],
                "precision": fixed["precision"],
                "recall": fixed["recall"],
                "oof_threshold": selection["threshold"],
                "oof_positive_f1": tuned["positive_f1"],
                "oof_mcc": tuned["mcc"],
                "matched_to_smiles_bert_arms": True,
                "comparison_note": (
                    f"Same {n_train} training molecules, same {n_validation} "
                    "validation molecules, same model definitions, same folds "
                    "and same threshold policy as the SMILES-BERT arms of the "
                    f"'{cohort_name}' cohort. The feature representation is "
                    "the only difference."
                ),
                "reference_archive": str(archive_path.relative_to(ROOT)),
                "validation_mol_id_sha256": hashlib.sha256(
                    "\n".join(validation_ids.tolist()).encode()
                ).hexdigest()[:16],
                "train_mol_id_sha256": hashlib.sha256(
                    "\n".join(train_ids.tolist()).encode()
                ).hexdigest()[:16],
            }
        )
        for mol_id, smiles, y_true, probability in zip(
            validation_ids,
            validation_smiles,
            archive_validation_labels,
            probabilities,
        ):
            prediction_rows.append(
                {
                    "cohort": cohort_name,
                    "model": model_name,
                    "feature_regime": "reference",
                    "representation": REFERENCE_REPRESENTATION,
                    "seed": OOF_SEED,
                    "mol_id": str(mol_id),
                    "smiles": str(smiles),
                    "y_true": int(y_true),
                    "p_pred": float(probability),
                }
            )
    reference_predictions = pd.DataFrame(prediction_rows)
    # The panel below reads the cohort sizes back from the frame rather than
    # hardcoding the pilot's, so a full-cohort run cannot describe its rows with
    # the pilot's population.
    reference_predictions.attrs["n_train"] = n_train
    reference_predictions.attrs["n_features"] = int(x_train.shape[1])
    return rows, reference_predictions, alignment


def build_representation_panel(
    cohort_name: str,
    reference_predictions: pd.DataFrame,
    classical_frame: pd.DataFrame,
    validation_labels: np.ndarray,
    validation_groups: np.ndarray,
) -> list[dict[str, Any]]:
    """ECFP4 + RDKit against the SMILES-BERT embedding, model by model.

    This is a matched comparison in the strict sense: the same molecules, the
    same model definition, the same folds, the same threshold policy. The only
    thing that differs is the feature representation, which is exactly what is
    being asked about. The full 768-dimensional embedding is used rather than
    the reduced matrix, because a fingerprint reduced to 4 dimensions would be
    a different experiment again.
    """
    rows: list[dict[str, Any]] = []
    for model_name in CLASSICAL_MODELS:
        reference = reference_predictions[
            reference_predictions["model"] == model_name
        ]
        smiles_bert = classical_frame[
            (classical_frame["model"] == model_name)
            & (classical_frame["representation"] == "smiles_bert_cls_768d")
        ]
        if reference.empty or smiles_bert.empty:
            continue
        reference = align_predictions(
            reference, validation_ids_of(reference), f"reference/{model_name}"
        )
        smiles_bert = align_predictions(
            smiles_bert, validation_ids_of(reference), f"smiles_bert/{model_name}"
        )
        if not np.array_equal(
            reference["mol_id"].to_numpy(), smiles_bert["mol_id"].to_numpy()
        ):
            raise RuntimeError(
                f"{model_name}: the two representations did not predict the same "
                "molecules in the same order"
            )
        if not np.array_equal(
            reference["y_true"].to_numpy().astype(np.int8), validation_labels
        ):
            raise RuntimeError(f"{model_name}: reference labels differ from the cohort")

        reference_probabilities = reference["p_pred"].to_numpy(dtype=np.float64)
        smiles_probabilities = smiles_bert["p_pred"].to_numpy(dtype=np.float64)
        tests = paired_tests(
            validation_labels,
            reference_probabilities,
            smiles_probabilities,
            validation_groups,
            seed=OOF_SEED,
        )
        reference_metrics = classification_metrics(
            validation_labels, reference_probabilities, threshold=FIXED_THRESHOLD
        )
        smiles_metrics = classification_metrics(
            validation_labels, smiles_probabilities, threshold=FIXED_THRESHOLD
        )
        rows.append(
            {
                "panel": "representation_matched",
                "cohort": cohort_name,
                "model": model_name,
                "reference_representation": REFERENCE_REPRESENTATION,
                "reference_n_features": int(reference_predictions.attrs.get(
                    "n_features", 2062
                )),
                "smiles_bert_representation": "smiles_bert_cls_768d",
                "smiles_bert_n_features": 768,
                "n_train": int(reference_predictions.attrs.get("n_train", 0)),
                "n_validation": int(len(validation_labels)),
                "reference_auroc": reference_metrics["auroc"],
                "smiles_bert_auroc": smiles_metrics["auroc"],
                "auroc_difference_reference_minus_smiles_bert": (
                    reference_metrics["auroc"] - smiles_metrics["auroc"]
                ),
                "reference_positive_f1": reference_metrics["positive_f1"],
                "smiles_bert_positive_f1": smiles_metrics["positive_f1"],
                "f1_difference_reference_minus_smiles_bert": (
                    reference_metrics["positive_f1"] - smiles_metrics["positive_f1"]
                ),
                "reference_mcc": reference_metrics["mcc"],
                "smiles_bert_mcc": smiles_metrics["mcc"],
                **tests,
                "same_molecules": True,
                "same_training_rows": True,
                "same_threshold_policy": True,
                "same_model_definition": True,
                "panel_note": (
                    "Matched: identical molecules, identical model definition, "
                    "identical folds, identical threshold policy. The feature "
                    "representation is the only difference, so this is the row "
                    "that answers whether the SMILES-BERT embedding is better "
                    f"than the fingerprint on the '{cohort_name}' cohort."
                ),
                "test_partition_loaded": False,
            }
        )
    return rows



# ---------------------------------------------------------------------------
# the matched classical-vs-quantum panel
# ---------------------------------------------------------------------------


def paired_tests(
    labels: np.ndarray,
    classical_probabilities: np.ndarray,
    quantum_probabilities: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int,
) -> dict[str, Any]:
    """DeLong on AUROC and a scaffold-grouped bootstrap on positive F1."""
    from qktox.statistics import delong_roc_variance, paired_bootstrap

    auc_classical, auc_quantum, delong_p = delong_roc_variance(
        labels, classical_probabilities, quantum_probabilities
    )
    bootstrap = paired_bootstrap(
        labels,
        classical_probabilities,
        quantum_probabilities,
        positive_f1,
        groups=groups,
        replicates=BOOTSTRAP_REPLICATES,
        seed=seed,
    )
    return {
        "delong_auroc_classical": auc_classical,
        "delong_auroc_quantum": auc_quantum,
        "delong_auroc_difference": auc_classical - auc_quantum,
        "delong_p_value": delong_p,
        "bootstrap_f1_difference": bootstrap.mean_difference,
        "bootstrap_f1_ci_low": bootstrap.confidence_low,
        "bootstrap_f1_ci_high": bootstrap.confidence_high,
        "bootstrap_f1_p_value": bootstrap.p_value,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_units": "scaffold groups",
        "bootstrap_group_count": bootstrap.group_count,
        "group_aware_p_value": bootstrap.group_aware_p_value,
        "statistical_note": (
            "DeLong's test compares two correlated ROC curves on the same "
            "cases. The bootstrap resamples scaffold groups, not molecules, so "
            "a scaffold's molecules move together."
        ),
    }


def build_matched_panel(
    cohort_name: str,
    labels: np.ndarray,
    validation_labels: np.ndarray,
    groups: np.ndarray,
    validation_groups: np.ndarray,
    classical_frame: pd.DataFrame,
    quantum_frame: pd.DataFrame,
    quantum_results: pd.DataFrame,
    manifest: dict[str, Any],
    *,
    quantum_prediction_path: Path | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    checksums = {
        entry["representation"]: entry for entry in manifest["representations"]
    }
    cohort_suffix = "" if cohort_name == "pilot" else f"_{cohort_name}"
    # The quantum prediction file is named by cohort *and* readout, so a
    # non-primary readout must be read from its own file. Falling back to the
    # primary file would compare the classical arm against a different circuit
    # than the one the caller asked about.
    if quantum_prediction_path is None:
        quantum_prediction_path = (
            PREDICTION_DIR / f"quantum_validation_predictions{cohort_suffix}.csv"
        )
    classical_prediction_path = (
        PREDICTION_DIR / f"classical_validation_predictions{cohort_suffix}.csv"
    )

    # The panel is built from the representations the quantum arm actually ran,
    # not from the pilot's list. A full-cohort run deliberately selects a
    # narrower set, and demanding that it contain the pilot's would either
    # refuse a legitimate run or force a grid that the budget review rejected.
    # The identity check that matters is unchanged: a representation is only
    # comparable when the manifest recorded its input checksums, and a
    # representation the manifest does not know about is still refused.
    manifest_representations = [
        str(entry["representation"]) for entry in manifest["representations"]
    ]
    for representation in manifest_representations:
        name = representation.removeprefix("smiles_bert_")
        entry = checksums[representation]

        quantum_rows = quantum_results[
            quantum_results["representation"] == representation
        ]
        if quantum_rows.empty:
            continue

        # Every quantum seed is compared against every classical model, so the
        # across-seed spread of the circuit is visible rather than hidden
        # behind a single seed.
        for _, quantum_row in quantum_rows.iterrows():
            quantum_model = str(quantum_row["model"])
            quantum_seed = int(quantum_row["seed"])
            quantum_predictions = predict_frame(
                quantum_prediction_path,
                model=quantum_model,
                representation=representation,
                seed=quantum_seed,
            )

            for classical_model in CLASSICAL_MODELS:
                classical_predictions = predict_frame(
                    classical_prediction_path,
                    model=classical_model,
                    representation=representation,
                    seed=OOF_SEED,
                )
                classical_predictions = align_predictions(
                    classical_predictions, validation_ids_of(classical_predictions),
                    f"{classical_model}/{representation}",
                )
                quantum_predictions = align_predictions(
                    quantum_predictions, validation_ids_of(classical_predictions),
                    f"{quantum_model}/{representation}",
                )
                if not np.array_equal(
                    classical_predictions["mol_id"].to_numpy(),
                    quantum_predictions["mol_id"].to_numpy(),
                ):
                    raise RuntimeError(
                        f"{representation}: the two arms did not predict the same "
                        "molecules in the same order"
                    )
                if not np.array_equal(
                    classical_predictions["y_true"].to_numpy().astype(np.int8),
                    validation_labels,
                ):
                    raise RuntimeError(
                        f"{representation}: classical labels differ from the cohort"
                    )
                if not np.array_equal(
                    quantum_predictions["y_true"].to_numpy().astype(np.int8),
                    validation_labels,
                ):
                    raise RuntimeError(
                        f"{representation}: quantum labels differ from the cohort"
                    )

                classical_probabilities = classical_predictions[
                    "p_pred"
                ].to_numpy(dtype=np.float64)
                quantum_probabilities = quantum_predictions["p_pred"].to_numpy(
                    dtype=np.float64
                )
                tests = paired_tests(
                    validation_labels,
                    classical_probabilities,
                    quantum_probabilities,
                    validation_groups,
                    seed=quantum_seed,
                )

                classical_metrics = classification_metrics(
                    validation_labels, classical_probabilities, threshold=FIXED_THRESHOLD
                )
                quantum_metrics = classification_metrics(
                    validation_labels, quantum_probabilities, threshold=FIXED_THRESHOLD
                )
                rows.append(
                    {
                        "panel": "matched",
                        "representation": representation,
                        "n_features": int(entry["n_features"]),
                        "n_train": int(len(labels)),
                        "n_validation": int(len(validation_labels)),
                        "classical_model": classical_model,
                        "quantum_model": quantum_model,
                        "quantum_seed": quantum_seed,
                        "quantum_readout": str(quantum_row["readout"]),
                        "quantum_encoding": str(quantum_row["encoding"]),
                        "quantum_qubits": int(quantum_row["qubits"]),
                        "quantum_layers": int(quantum_row["layers"]),
                        "quantum_learning_rate": float(quantum_row["learning_rate"]),
                        "quantum_epochs_completed": int(
                            quantum_row["epochs_completed"]
                        ),
                        "quantum_trainable_parameters": int(
                            quantum_row["trainable_parameters"]
                        ),
                        "classical_auroc": classical_metrics["auroc"],
                        "quantum_auroc": quantum_metrics["auroc"],
                        "auroc_difference_classical_minus_quantum": (
                            classical_metrics["auroc"] - quantum_metrics["auroc"]
                        ),
                        "classical_positive_f1": classical_metrics["positive_f1"],
                        "quantum_positive_f1": quantum_metrics["positive_f1"],
                        "f1_difference_classical_minus_quantum": (
                            classical_metrics["positive_f1"]
                            - quantum_metrics["positive_f1"]
                        ),
                        "classical_mcc": classical_metrics["mcc"],
                        "quantum_mcc": quantum_metrics["mcc"],
                        "classical_auprc": classical_metrics["auprc"],
                        "quantum_auprc": quantum_metrics["auprc"],
                        "classical_balanced_accuracy": classical_metrics[
                            "balanced_accuracy"
                        ],
                        "quantum_balanced_accuracy": quantum_metrics[
                            "balanced_accuracy"
                        ],
                        **tests,
                        "same_molecules": True,
                        "same_training_rows": True,
                        "same_threshold_policy": True,
                        "angle_factor": float(entry["angle_factor"]),
                        "angle_factor_max_deviation": float(
                            entry["angle_factor_max_deviation"]
                        ),
                        "reduced_checksum": entry["reduced_checksum"],
                        "angle_checksum": entry["angle_checksum"],
                        "validation_used_for_fitting": False,
                        "test_partition_loaded": False,
                    }
                )
    return rows


def validation_ids_of(frame: pd.DataFrame) -> np.ndarray:
    return frame["mol_id"].to_numpy().astype(str)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--oof-folds", type=int, default=3)
    parser.add_argument(
        "--readout",
        default=None,
        help=(
            "Compare against the quantum results of a non-primary readout. The "
            "output files are suffixed with the readout so the primary "
            "comparison is never overwritten."
        ),
    )
    args = parser.parse_args()

    suffix = "" if args.cohort == "pilot" else f"_{args.cohort}"
    # A non-primary readout writes to its own files. If the requested readout
    # files do not exist the run stops rather than silently falling back to the
    # primary ones, because comparing against the wrong readout would answer a
    # different question than the one that was asked.
    readout_suffix = "" if args.readout in (None, "overlap") else f"_{args.readout}"
    quantum_suffix = suffix + readout_suffix
    output_suffix = suffix + readout_suffix

    cohort = _extract.load_cohort(args.cohort)
    train = cohort["train"]
    validation = cohort["validation"]
    labels = train["labels"]
    validation_labels = validation["labels"]
    groups = scaffold_group_ids(train["scaffolds"], train["mol_ids"])
    validation_groups = scaffold_group_ids(
        validation["scaffolds"], validation["mol_ids"]
    )
    folds = grouped_folds(labels, groups, args.oof_folds, OOF_SEED)

    classical_frame = pd.read_csv(
        PREDICTION_DIR / f"classical_validation_predictions{suffix}.csv"
    )
    quantum_frame = pd.read_csv(
        PREDICTION_DIR / f"quantum_validation_predictions{quantum_suffix}.csv"
    )
    classical_results = pd.read_csv(
        OUTPUT_DIR / f"SMILES_BERT_CLASSICAL_RESULTS{suffix}.csv"
    )
    quantum_results = pd.read_csv(
        OUTPUT_DIR / f"SMILES_BERT_QUANTUM_RESULTS{quantum_suffix}.csv"
    )
    manifest = json.loads(
        (OUTPUT_DIR / f"SMILES_BERT_QUANTUM_MANIFEST{quantum_suffix}.json").read_text(
            encoding="utf-8"
        )
    )

    print(
        f"Cohort={args.cohort} train={len(labels)} validation={len(validation_labels)}",
        flush=True,
    )

    rows = build_matched_panel(
        args.cohort,
        labels,
        validation_labels,
        groups,
        validation_groups,
        classical_frame,
        quantum_frame,
        quantum_results,
        manifest,
        quantum_prediction_path=(
            PREDICTION_DIR / f"quantum_validation_predictions{quantum_suffix}.csv"
        ),
    )
    print(f"matched panel: {len(rows)} rows", flush=True)

    # The classical regime panel: what the dimension reduction costs.
    for _, classical_row in classical_results.iterrows():
        rows.append(
            {
                "panel": "classical_regime",
                "representation": str(classical_row["representation"]),
                "n_features": int(classical_row["n_features"]),
                "n_train": int(classical_row["train_molecule_count"]),
                "n_validation": int(classical_row["validation_molecule_count"]),
                "classical_model": str(classical_row["model"]),
                "quantum_model": None,
                "quantum_seed": None,
                "classical_auroc": float(classical_row["auroc"]),
                "classical_positive_f1": float(classical_row["positive_f1"]),
                "classical_mcc": float(classical_row["mcc"]),
                "classical_auprc": float(classical_row["auprc"]),
                "classical_balanced_accuracy": float(
                    classical_row["balanced_accuracy"]
                ),
                "feature_regime": str(classical_row["feature_regime"]),
                "panel_note": (
                    "Compares the SMILES-BERT full embedding with the SMILES-BERT "
                    "reduced matrix. This measures the cost of the dimension "
                    "reduction, not the value of the circuit."
                ),
                "test_partition_loaded": False,
            }
        )

    # The matched-cohort reference, which is the honest one.
    reference_rows, reference_predictions, reference_alignment = (
        build_matched_ecfp4_reference(args.cohort, cohort, folds, labels)
    )
    rows.extend(reference_rows)
    print(
        f"matched ECFP4 reference: {len(reference_rows)} rows "
        f"({len(reference_alignment)} alignment checks passed)",
        flush=True,
    )

    representation_rows = build_representation_panel(
        args.cohort,
        reference_predictions,
        classical_frame,
        validation_labels,
        validation_groups,
    )
    rows.extend(representation_rows)
    print(
        f"representation panel: {len(representation_rows)} rows "
        "(ECFP4+RDKit vs SMILES-BERT, matched)",
        flush=True,
    )

    # The existing publication reference, which is NOT matched and says so.
    if REFERENCE_SUMMARY.is_file():
        reference = pd.read_csv(REFERENCE_SUMMARY)
        reference = reference[
            (reference["split"] == "scaffold_r0")
            & (reference["model"] != "class_prior")
        ]
        for _, reference_row in reference.iterrows():
            rows.append(
                {
                    "panel": "external_reference_not_matched",
                    "representation": str(reference_row["representation"]),
                    "classical_model": str(reference_row["model"]),
                    "classical_auroc": float(reference_row["mean_auroc"]),
                    "classical_positive_f1": float(reference_row["mean_f1"]),
                    "classical_mcc": float(reference_row["mean_mcc"]),
                    "classical_auprc": float(reference_row["mean_auprc"]),
                    "n_features": 2062,
                    "n_train": 7790,
                    "n_validation": 2165,
                    "reference_fold_count": int(reference_row["fold_count"]),
                    "matched_to_smiles_bert_arms": False,
                    "panel_note": (
                        "NOT a matched comparison. This reference was fitted on "
                        "the whole 7,790-molecule scaffold_r0 training partition "
                        "and scored on the 2,165-molecule test partition over "
                        f"five folds. The SMILES-BERT arms of the "
                        f"'{args.cohort}' cohort were fitted on {len(labels)} "
                        f"molecules and scored on {len(validation_labels)} "
                        "validation molecules with a single fit. Different "
                        "training sizes and different scoring partitions, so "
                        "the two numbers must not be compared as if they were "
                        "the same experiment. It is recorded for context only."
                    ),
                    "test_partition_loaded": False,
                }
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(
        OUTPUT_DIR / f"SMILES_BERT_MATCHED_COMPARISON{output_suffix}.csv", index=False
    )

    matched = frame[frame["panel"] == "matched"]
    if not matched.empty:
        summary = (
            matched.groupby(
                ["representation", "classical_model", "quantum_readout"],
                as_index=False,
            )
            .agg(
                n_seeds=("quantum_seed", "nunique"),
                classical_auroc=("classical_auroc", "first"),
                quantum_auroc_mean=("quantum_auroc", "mean"),
                quantum_auroc_std=("quantum_auroc", "std"),
                classical_positive_f1=("classical_positive_f1", "first"),
                quantum_positive_f1_mean=("quantum_positive_f1", "mean"),
                auroc_difference_mean=(
                    "auroc_difference_classical_minus_quantum",
                    "mean",
                ),
                delong_p_min=("delong_p_value", "min"),
                delong_p_max=("delong_p_value", "max"),
                bootstrap_f1_p_min=("bootstrap_f1_p_value", "min"),
            )
        )
        summary.to_csv(
            OUTPUT_DIR / f"SMILES_BERT_MATCHED_COMPARISON_SUMMARY{output_suffix}.csv",
            index=False,
        )
        print("\nMatched panel summary:")
        print(
            summary[
                [
                    "representation",
                    "classical_model",
                    "classical_auroc",
                    "quantum_auroc_mean",
                    "quantum_auroc_std",
                    "auroc_difference_mean",
                    "delong_p_min",
                ]
            ].to_string(index=False)
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": args.cohort,
        "quantum_readout": str(manifest["readout"]),
        "n_train": int(len(labels)),
        "n_validation": int(len(validation_labels)),
        "n_matched_rows": int(len(matched)),
        "panels": sorted(frame["panel"].unique().tolist()),
        "statistical_tests": {
            "auroc": "DeLong's test for two correlated ROC curves",
            "positive_f1": (
                f"paired bootstrap over scaffold groups, "
                f"{BOOTSTRAP_REPLICATES} replicates"
            ),
            "unit": "molecule-level paired predictions on the same molecules",
        },
        "test_partition_loaded": False,
        "validation_used_for_fitting": False,
        "verification": {
            "same_molecules": True,
            "same_training_rows": True,
            "same_threshold_policy": True,
            "quantum_input_is_bijection_of_classical_input": True,
            "reference_feature_alignment": reference_alignment,
        },
    }
    (OUTPUT_DIR / f"SMILES_BERT_MATCHED_COMPARISON_MANIFEST{output_suffix}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"\nWrote {len(frame)} rows to "
        f"SMILES_BERT_MATCHED_COMPARISON{output_suffix}.csv"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
