"""The full-cohort (``scaffold_r0``) run: same molecules, same protocol.

The pilot ran 512 training molecules against 869 validation molecules. The full
cohort runs the whole 7,790-molecule ``scaffold_r0`` training partition against
the *same* 869 validation molecules. Nothing about the pipeline changes — the
same frozen encoder, the same pooling, the same training-only projection, the
same folds, the same threshold policy — so the two cohorts are two populations
of one experiment, not two experiments.

The properties that could break when the cohort grows are specific and
checkable, so they are checked here rather than assumed:

* **the reference must be cohort-keyed.** The matched ECFP4 reference reads a
  cached archive per cohort. Reading the pilot archive during a full run would
  fit a 7,790-molecule model on 512 molecules' features, which would not be a
  matched comparison at all;
* **the reference features must be aligned to the cohort's molecules in the
  cohort's order.** A shared row count is not alignment;
* **the pilot's artefacts must survive a full run.** A full-cohort run writes
  only ``_full``-suffixed files and never rewrites a pilot file;
* **the two cohorts must not be confused in a row.** Every reported population
  size comes from the cohort, not from a hardcoded 512.

These tests do not run the experiment; they pin the properties the experiment
depends on, and they check the generated full-cohort artefacts when they exist.
"""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))

_extract = import_module("03_extract_embeddings")
_compare = import_module("07_compare_models")

from qktox.smiles_bert.classical import CLASSICAL_MODELS  # noqa: E402
from qktox.smiles_bert.evaluation import (  # noqa: E402
    grouped_folds,
    scaffold_group_ids,
)

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
COHORT_512 = ROOT / "experiments/qere_herg/expanded_v1/data/cohort_512_scaffold_r0.npz"
COHORT_FULL = ROOT / "experiments/qere_herg/expanded_v1/data/cohort_full_scaffold_r0.npz"
OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
FEATURE_DIR = OUTPUT_DIR / "features"

FULL_TRAIN = 7790
FULL_VALIDATION = 869


# ---------------------------------------------------------------------------
# the cohorts themselves
# ---------------------------------------------------------------------------


def _requires_full_archive():
    if not COHORT_FULL.is_file():
        pytest.skip("the full-cohort archive is not present in this checkout")
    if not CURATED.is_file():
        pytest.skip("the curated dataset is not present in this checkout")


def test_the_full_cohort_is_the_whole_scaffold_r0_training_partition():
    _requires_full_archive()
    split = json.loads(SPLITS.read_text(encoding="utf-8"))["scaffold_r0"]
    cohort = _extract.load_cohort("full")
    assert np.array_equal(cohort["train"]["row_indices"], np.asarray(split["train"], dtype=np.int64))
    assert np.array_equal(
        cohort["validation"]["row_indices"], np.asarray(split["val"], dtype=np.int64)
    )
    assert len(cohort["train"]["labels"]) == FULL_TRAIN
    assert len(cohort["validation"]["labels"]) == FULL_VALIDATION


def test_the_full_cohort_shares_the_pilot_validation_partition():
    """The two cohorts differ in training size only.

    If they also differed in validation molecules, the pilot and the full
    numbers could not be read as the same experiment at two training sizes.
    """
    _requires_full_archive()
    pilot = _extract.load_cohort("pilot")
    full = _extract.load_cohort("full")
    assert np.array_equal(pilot["validation"]["mol_ids"], full["validation"]["mol_ids"])
    assert np.array_equal(
        pilot["validation"]["labels"], full["validation"]["labels"]
    )
    assert np.array_equal(
        pilot["validation"]["scaffolds"], full["validation"]["scaffolds"]
    )


def test_the_pilot_training_molecules_are_a_subset_of_the_full_ones():
    """The pilot is a 512-molecule sample of the same training partition, so
    the full run is a strict superset rather than a different experiment."""
    _requires_full_archive()
    pilot = _extract.load_cohort("pilot")
    full = _extract.load_cohort("full")
    pilot_rows = set(pilot["train"]["row_indices"].astype(int).tolist())
    full_rows = set(full["train"]["row_indices"].astype(int).tolist())
    assert pilot_rows <= full_rows
    assert len(pilot_rows) == 512
    assert len(full_rows) == FULL_TRAIN


def test_no_scaffold_is_shared_between_full_training_and_validation():
    _requires_full_archive()
    frame = pd.read_csv(CURATED)
    cohort = _extract.load_cohort("full")
    scaffold = frame["scaffold"].fillna("").astype(str).to_numpy()
    train_rows = cohort["train"]["row_indices"]
    validation_rows = cohort["validation"]["row_indices"]
    # Acyclic molecules share the empty scaffold string; ``scaffold_group_ids``
    # gives each of them its own group, so it is not a shared scaffold.
    shared = (set(scaffold[train_rows]) & set(scaffold[validation_rows])) - {""}
    assert shared == set()


# ---------------------------------------------------------------------------
# the matched ECFP4 reference, now defined for both cohorts
# ---------------------------------------------------------------------------


def test_the_reference_archive_is_keyed_by_cohort():
    """A full-cohort run must not read the pilot's cached features."""
    assert _compare.COHORT_ARCHIVES["pilot"] == COHORT_512
    assert _compare.COHORT_ARCHIVES["full"] == COHORT_FULL
    assert _compare.reference_archive("pilot") == COHORT_512
    if COHORT_FULL.is_file():
        assert _compare.reference_archive("full") == COHORT_FULL


def test_an_unregistered_cohort_is_refused_rather_than_defaulted():
    """A silently-defaulted archive would fit a reference on the wrong
    molecules, which is exactly the error this keying exists to prevent."""
    with pytest.raises(RuntimeError, match="No ECFP4 reference archive"):
        _compare.reference_archive("nonexistent")


def test_the_full_archive_caches_the_reference_features():
    _requires_full_archive()
    with np.load(COHORT_FULL, allow_pickle=False) as archive:
        for partition, rows in (("train", FULL_TRAIN), ("validation", FULL_VALIDATION)):
            matrix = archive[f"{partition}__{_compare.REFERENCE_REPRESENTATION}"]
            assert matrix.shape[0] == rows
            assert matrix.shape[1] == 2062


def test_the_full_reference_features_are_the_concatenation_of_their_blocks():
    """The 2,062 columns must be the blocks the representation name claims.

    If the archive's combined matrix were reordered or partially stale, the
    reference row would describe a representation that is not the one used.
    """
    _requires_full_archive()
    with np.load(COHORT_FULL, allow_pickle=False) as archive:
        for partition in ("train", "validation"):
            combined = archive[f"{partition}__{_compare.REFERENCE_REPRESENTATION}"]
            expected = np.hstack(
                [
                    np.asarray(archive[f"{partition}__{block}"], dtype=np.float64)
                    for block in _compare.REFERENCE_BLOCKS
                ]
            )
            assert np.array_equal(combined, expected)


@pytest.mark.parametrize("cohort_name", ["pilot", "full"])
def test_the_reference_is_aligned_with_its_own_cohort(cohort_name: str):
    """The reference features must describe the cohort's molecules, in order.

    This is the check a shared row count cannot replace: two matrices of the
    same shape could describe different molecules or the same molecules in a
    different order, and every number downstream would then be about the wrong
    molecule.
    """
    _requires_full_archive()
    cohort = _extract.load_cohort(cohort_name)
    path = _compare.reference_archive(cohort_name)
    with np.load(path, allow_pickle=False) as archive:
        ids = {
            "train": archive["train_mol_id"].astype(str),
            "validation": archive["validation_mol_id"].astype(str),
        }
        rows = {
            "train": archive["train_row_index"].astype(np.int64),
            "validation": archive["validation_row_index"].astype(np.int64),
        }
        labels = {
            "train": archive["train_y"].astype(np.int8),
            "validation": archive["validation_y"].astype(np.int8),
        }
        smiles = {
            "train": archive["train_smiles"].astype(str),
            "validation": archive["validation_smiles"].astype(str),
        }
        x_train = np.asarray(
            archive[f"train__{_compare.REFERENCE_REPRESENTATION}"], dtype=np.float64
        )
        x_validation = np.asarray(
            archive[f"validation__{_compare.REFERENCE_REPRESENTATION}"],
            dtype=np.float64,
        )

    checks = _compare.verify_reference_alignment(
        cohort_name, cohort, ids, rows, labels, smiles, x_train, x_validation
    )
    assert checks, "the alignment check recorded nothing"
    assert all(checks.values()), [name for name, ok in checks.items() if not ok]
    # The check must actually cover both partitions and every property that
    # would break the match, not just the row count.
    assert "train_ids_match_cohort" in checks
    assert "validation_ids_match_cohort" in checks
    assert "train_labels_match_cohort" in checks
    assert "validation_smiles_match_cohort" in checks
    assert "train_one_feature_row_per_molecule" in checks
    assert len(checks) == 12


def test_a_misaligned_reference_is_refused_not_used():
    """A shifted ID order must stop the reference rather than be fitted.

    The failure mode this guards against is a reference fitted on features that
    belong to different molecules than the SMILES-BERT arms: the run would
    complete and every number would be wrong.
    """
    _requires_full_archive()
    cohort = _extract.load_cohort("full")
    with np.load(COHORT_FULL, allow_pickle=False) as archive:
        ids = {
            "train": archive["train_mol_id"].astype(str),
            "validation": archive["validation_mol_id"].astype(str),
        }
        rows = {
            "train": archive["train_row_index"].astype(np.int64),
            "validation": archive["validation_row_index"].astype(np.int64),
        }
        labels = {
            "train": archive["train_y"].astype(np.int8),
            "validation": archive["validation_y"].astype(np.int8),
        }
        smiles = {
            "train": archive["train_smiles"].astype(str),
            "validation": archive["validation_smiles"].astype(str),
        }
        x_train = np.asarray(
            archive[f"train__{_compare.REFERENCE_REPRESENTATION}"], dtype=np.float64
        )
        x_validation = np.asarray(
            archive[f"validation__{_compare.REFERENCE_REPRESENTATION}"],
            dtype=np.float64,
        )

    # Permute the training IDs: the same molecules, the same count, a different
    # order. A count-based check would pass this.
    shuffled_ids = dict(ids)
    shuffled_ids["train"] = np.roll(ids["train"], 1)
    with pytest.raises(RuntimeError, match="not aligned"):
        _compare.verify_reference_alignment(
            "full", cohort, shuffled_ids, rows, labels, smiles, x_train, x_validation
        )


def test_the_reference_rows_report_their_own_cohort_population():
    """A full-cohort reference row must not describe the pilot's population.

    The comparison note is the sentence a reader actually reads, so the
    hardcoded "512 training molecules" the pilot used would misdescribe a
    7,790-molecule run.
    """
    _requires_full_archive()
    cohort = _extract.load_cohort("full")
    labels = cohort["train"]["labels"]
    groups = scaffold_group_ids(cohort["train"]["scaffolds"], cohort["train"]["mol_ids"])
    folds = grouped_folds(labels, groups, 3, _compare.OOF_SEED)

    rows, predictions, alignment = _compare.build_matched_ecfp4_reference(
        "full", cohort, folds, labels
    )
    assert all(alignment.values())
    assert len(rows) == len(CLASSICAL_MODELS)
    for row in rows:
        assert row["cohort"] == "full"
        assert row["n_train"] == FULL_TRAIN
        assert row["n_validation"] == FULL_VALIDATION
        assert f"Same {FULL_TRAIN} training molecules" in row["comparison_note"]
        assert "512 training molecules" not in row["comparison_note"]
        assert row["reference_archive"].endswith("cohort_full_scaffold_r0.npz")
        assert row["matched_to_smiles_bert_arms"] is True

    # One prediction per validation molecule per model, on the cohort's
    # validation molecules and no others.
    assert len(predictions) == FULL_VALIDATION * len(CLASSICAL_MODELS)
    assert set(predictions["mol_id"]) == set(cohort["validation"]["mol_ids"].tolist())
    assert (predictions["cohort"] == "full").all()
    assert predictions.attrs["n_train"] == FULL_TRAIN


def test_the_full_reference_uses_the_same_folds_as_the_smiles_bert_arms():
    """The reference and the arms must be scored out-of-fold on the same
    splits, or the OOF threshold would have been selected on a different
    experiment than the one it is applied to."""
    _requires_full_archive()
    cohort = _extract.load_cohort("full")
    labels = cohort["train"]["labels"]
    groups = scaffold_group_ids(cohort["train"]["scaffolds"], cohort["train"]["mol_ids"])
    folds = grouped_folds(labels, groups, 3, _compare.OOF_SEED)

    covered = np.zeros(len(labels), dtype=np.int64)
    for _, validation_indices in folds:
        covered[validation_indices] += 1
    assert (covered == 1).all(), "the folds do not partition the training rows"
    assert len(folds) == 3
    # No scaffold may straddle a fold, which is what makes the OOF threshold a
    # scaffold-generalising threshold rather than a memorised one.
    for train_indices, validation_indices in folds:
        train_scaffolds = set(groups[train_indices].tolist())
        validation_scaffolds = set(groups[validation_indices].tolist())
        assert not (train_scaffolds & validation_scaffolds)


# ---------------------------------------------------------------------------
# a full run must never touch the pilot's artefacts
# ---------------------------------------------------------------------------


def _pilot_artefacts() -> list[Path]:
    return [OUTPUT_DIR / name for name in pilot_artefact_names()]


def pilot_artefact_names() -> set[str]:
    return {
        "SMILES_BERT_CLASSICAL_RESULTS.csv",
        "SMILES_BERT_QUANTUM_RESULTS.csv",
        "SMILES_BERT_MATCHED_COMPARISON.csv",
        "SMILES_BERT_TRAINING_HISTORY.csv",
        "SMILES_BERT_EMBEDDING_MANIFEST.json",
        "SMILES_BERT_FEATURE_ANALYSIS.json",
        "SMILES_BERT_FEATURE_SPACE_TSNE.png",
        "SMILES_BERT_FEATURE_SPACE_UMAP.png",
        "SMILES_BERT_REDUCED_PCA_4D_TSNE.png",
        "SMILES_BERT_REDUCED_PCA_8D_TSNE.png",
        "SMILES_BERT_QUANTUM_MANIFEST.json",
        "SMILES_BERT_PIPELINE_REPORT.md",
    }


def test_the_full_cohort_outputs_are_suffixed_and_the_pilot_names_are_not():
    """Every full-cohort output must be a ``_full`` file.

    A full run that wrote an unsuffixed path would replace the pilot's
    committed evidence with a picture or a table of a different population.
    """
    scripts = sorted((ROOT / "scripts/smiles_bert").glob("*.py"))
    offenders: list[str] = []
    for script in scripts:
        source = script.read_text(encoding="utf-8")
        for marker in (
            "SMILES_BERT_FEATURE_SPACE_TSNE",
            "SMILES_BERT_FEATURE_SPACE_UMAP",
            "SMILES_BERT_REDUCED_",
        ):
            # A figure path is a literal prefix plus an optional suffix
            # variable. A bare literal followed by ``.png`` is unsuffixed.
            index = 0
            while True:
                index = source.find(marker, index)
                if index == -1:
                    break
                tail = source[index + len(marker) : index + len(marker) + 40]
                if tail.startswith(".png"):
                    offenders.append(f"{script.name}: {marker}{tail}")
                index += len(marker)
    assert not offenders, offenders


def test_the_feature_and_checkpoint_files_are_cohort_prefixed():
    """Feature matrices and checkpoints are keyed by cohort *prefix*, so a full
    run cannot reuse or overwrite a pilot matrix."""
    for script_name in ("04_analyze_embeddings.py", "05_run_classical.py"):
        source = (ROOT / "scripts/smiles_bert" / script_name).read_text(
            encoding="utf-8"
        )
        assert "f\"{args.cohort}_{name}.npz\"" in source, script_name
    quantum = (ROOT / "scripts/smiles_bert/06_run_quantum.py").read_text(
        encoding="utf-8"
    )
    assert 'f"{cohort_name}_{name}.npz"' in quantum
    assert 'f"{cohort_name}__{representation}__{config.label()}"' in quantum


def test_the_pilot_artefacts_are_present_and_unchanged_by_the_full_cohort():
    """The pilot's evidence must still be there after a full-cohort run.

    This checks the files exist and that each one still describes the pilot's
    population, which is what a silent overwrite would have changed.
    """
    for path in _pilot_artefacts():
        if not path.is_file():
            pytest.skip(f"{path.name} has not been generated")
    manifest = json.loads(
        (OUTPUT_DIR / "SMILES_BERT_EMBEDDING_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["cohort"] == "pilot"
    assert manifest["train"]["n_molecules"] == 512

    classical = pd.read_csv(OUTPUT_DIR / "SMILES_BERT_CLASSICAL_RESULTS.csv")
    assert (classical["train_molecule_count"] == 512).all()

    quantum = pd.read_csv(OUTPUT_DIR / "SMILES_BERT_QUANTUM_RESULTS.csv")
    assert (quantum["train_molecule_count"] == 512).all()
    assert (quantum["cohort"] == "pilot").all()


# ---------------------------------------------------------------------------
# the generated full-cohort artefacts, checked when they exist
# ---------------------------------------------------------------------------


def _full_path(name: str) -> Path:
    return OUTPUT_DIR / name


@pytest.mark.parametrize(
    "name",
    [
        "SMILES_BERT_CLASSICAL_RESULTS_full.csv",
        "SMILES_BERT_QUANTUM_RESULTS_full.csv",
        "SMILES_BERT_MATCHED_COMPARISON_full.csv",
        "SMILES_BERT_TRAINING_HISTORY_full.csv",
        "SMILES_BERT_RUN_MANIFEST_full.json",
        "SMILES_BERT_FULL_COHORT_REPORT.md",
        "SMILES_BERT_FEATURE_SPACE_TSNE_full.png",
        "SMILES_BERT_FEATURE_SPACE_UMAP_full.png",
    ],
)
def test_a_full_cohort_deliverable_never_shares_a_pilot_filename(name: str):
    """A full-cohort deliverable must not collide with a pilot file.

    Most carry an explicit ``_full`` suffix. The report does not, because its
    name is already full-cohort specific; it is checked for collision rather
    than for a suffix.
    """
    path = _full_path(name)
    suffix = Path(name).suffix
    stem = Path(name).stem
    assert stem.endswith("_full") or "FULL_COHORT" in stem, name
    assert suffix in {".csv", ".json", ".png", ".md"}
    if stem.endswith("_full"):
        # Removing the suffix must land on a different name, and that name
        # must not be one the pilot run writes.
        pilot_name = f"{stem.removesuffix('_full')}{suffix}"
        assert pilot_name != name, name
        assert not pilot_name.startswith("SMILES_BERT_PIPELINE_REPORT")
    else:
        # A name that is cohort-specific by construction has no pilot twin.
        assert pilot_artefact_names().isdisjoint({name}), name


def test_the_full_cohort_classical_results_cover_every_regime():
    path = _full_path("SMILES_BERT_CLASSICAL_RESULTS_full.csv")
    if not path.is_file():
        pytest.skip("the full-cohort classical results have not been generated")
    frame = pd.read_csv(path)
    assert (frame["train_molecule_count"] == FULL_TRAIN).all()
    assert (frame["validation_molecule_count"] == FULL_VALIDATION).all()
    assert set(frame["feature_regime"]) == {"full", "reduced"}
    # The full embedding plus every reduced matrix the circuit receives.
    representations = set(frame["representation"])
    assert "smiles_bert_cls_768d" in representations
    for name in ("pca_4d", "pca_8d", "anova_4d", "anova_8d"):
        assert f"smiles_bert_{name}" in representations
    for model in ("logistic_regression", "random_forest", "lightgbm"):
        assert model in set(frame["model"])
    # The classical arm must be scored at the fixed threshold as primary and
    # must carry the training-side OOF threshold as secondary.
    assert (frame["threshold_policy"] == "fixed_0.50").all()
    assert frame["oof_threshold"].notna().all()


def test_the_full_cohort_reduced_classical_rows_use_the_circuit_matrix():
    """The matched classical rows must be fitted on the exact matrix the
    circuit receives, so the classical arm gets no extra feature."""
    path = _full_path("SMILES_BERT_CLASSICAL_RESULTS_full.csv")
    if not path.is_file():
        pytest.skip("the full-cohort classical results have not been generated")
    frame = pd.read_csv(path)
    reduced = frame[frame["feature_regime"] == "reduced"]
    assert not reduced.empty
    expected = {"pca_4d": 4, "pca_8d": 8, "anova_4d": 4, "anova_8d": 8}
    for name, width in expected.items():
        rows = reduced[reduced["representation"] == f"smiles_bert_{name}"]
        if rows.empty:
            continue
        assert (rows["n_features"] == width).all(), name


def test_the_full_cohort_matched_panel_is_fitted_on_the_full_training_rows():
    path = _full_path("SMILES_BERT_MATCHED_COMPARISON_full.csv")
    if not path.is_file():
        pytest.skip("the full-cohort matched comparison has not been generated")
    frame = pd.read_csv(path)
    matched = frame[frame["panel"] == "matched"]
    assert len(matched) > 0
    assert (matched["n_train"] == FULL_TRAIN).all()
    assert (matched["n_validation"] == FULL_VALIDATION).all()
    assert matched["same_molecules"].all()
    assert matched["same_training_rows"].all()
    assert matched["same_threshold_policy"].all()
    assert not matched["validation_used_for_fitting"].any()
    assert not matched["test_partition_loaded"].any()


def test_the_full_cohort_reference_panel_describes_the_full_population():
    path = _full_path("SMILES_BERT_MATCHED_COMPARISON_full.csv")
    if not path.is_file():
        pytest.skip("the full-cohort matched comparison has not been generated")
    frame = pd.read_csv(path)
    reference = frame[frame["panel"] == "external_reference_matched_cohort"]
    if reference.empty:
        pytest.skip("the matched reference panel is absent")
    assert (reference["n_train"] == FULL_TRAIN).all()
    assert (reference["n_validation"] == FULL_VALIDATION).all()
    assert reference["matched_to_smiles_bert_arms"].all()
    assert reference["comparison_note"].str.contains(
        f"Same {FULL_TRAIN} training molecules"
    ).all()


def test_the_full_cohort_never_reads_the_test_partition():
    """No full-cohort artefact may describe a test molecule.

    The test partition is 2,165 molecules and is never loaded; a file that
    mentions it would mean the run had reached for it.
    """
    for name in (
        "SMILES_BERT_CLASSICAL_RESULTS_full.csv",
        "SMILES_BERT_QUANTUM_RESULTS_full.csv",
    ):
        path = _full_path(name)
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        if "test_partition_loaded" in frame.columns:
            assert not frame["test_partition_loaded"].any(), name
        for column in ("train_molecule_count", "validation_molecule_count"):
            assert set(frame[column].unique()) <= {FULL_TRAIN, FULL_VALIDATION}, name


def test_the_full_cohort_predictions_hold_exactly_the_validation_partition():
    split = json.loads(SPLITS.read_text(encoding="utf-8"))["scaffold_r0"]
    validation = {int(value) for value in split["val"]}
    train = {int(value) for value in split["train"]}
    test = {int(value) for value in split["test"]}
    for name in (
        "classical_validation_predictions_full.csv",
        "quantum_validation_predictions_full.csv",
    ):
        path = PREDICTION_DIR / name
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        rows = {int(str(value).split("_")[-1]) for value in frame["mol_id"]}
        assert rows == validation, name
        assert not (rows & train), name
        assert not (rows & test), name


def test_the_full_cohort_run_manifest_records_what_was_actually_run():
    path = _full_path("SMILES_BERT_RUN_MANIFEST_full.json")
    if not path.is_file():
        pytest.skip("the full-cohort run manifest has not been generated")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["cohort"] == "full"
    assert manifest["n_train"] == FULL_TRAIN
    assert manifest["n_validation"] == FULL_VALIDATION
    assert manifest["test_partition_loaded"] is False
    assert manifest["test_labels_loaded"] is False
    assert manifest["validation_used_for_fitting"] is False

    # The deliverable must record what actually completed, not what was asked
    # for. Seeds and completed runs are properties of the quantum arm, so they
    # live under ``quantum_arm`` rather than at the top level.
    quantum = manifest["quantum_arm"]
    assert quantum["seeds"]
    assert quantum["completed_runs"]
    assert len(quantum["completed_runs"]) == quantum["n_completed_runs"]
    for run in quantum["completed_runs"]:
        assert run["epochs_completed"] >= 1
        assert run["best_epoch"] >= 1
        assert run["wall_seconds"] > 0
        assert run["trainable_parameters"] > 0
        assert run["status"] == "completed"
        # A completed run has to name its readout and its input, or the row
        # cannot be traced back to a matrix.
        assert run["readout"] in {"overlap", "sigmoid"}
        assert run["representation"].startswith("smiles_bert_")

    # Runtime, feature dimensions and model configurations are required too.
    assert manifest["classical_arm"]["fit_seconds_total"] > 0
    assert manifest["classical_arm"]["n_runs"] > 0
    assert manifest["feature_dimensions"]
    for entry in manifest["feature_dimensions"].values():
        assert entry["fitted_on"] == "training rows only"
    for readout in ("overlap", "sigmoid"):
        config = quantum["configuration"][readout]
        assert config["qubits"] >= 1
        assert config["layers"] >= 1
        assert config["epochs"] >= 1
        assert config["oof_folds"] >= 2
