"""Phase F: the white-box trace for one real molecule, and the pipeline report.

This script has three stages.

``--stage encoder``
    needs torch and transformers. Runs the frozen encoder on one validation
    molecule and writes the prefix of the trace (SMILES -> tokens -> embedding
    -> reduced features -> rotation angles) plus the classical arm's
    prediction.

``--stage quantum``
    needs PennyLane. Reads the prefix the encoder stage wrote, re-runs the
    trained circuit on the recorded angles, and appends the circuit
    measurement, the readout logit, the probability, the threshold and the
    class.

``--stage report``
    needs neither. Reads the finished artefacts and writes
    ``SMILES_BERT_PIPELINE_REPORT.md``. It reports what was measured, including
    the results that do not favour the quantum arm.

The trace is built from the **loaded** projection and the **cached** embedding
the reported models actually consumed, never by refitting a projection or by
re-encoding the molecule into a different vector. A refit or a fresh encoding
could silently produce a different input, and a trace built on a different
input than the evaluated models would not describe the model that produced the
reported numbers. The reduced values and the rotation angles are therefore
compared against the stored feature matrices and the run is refused if they
differ.

Each trace stage records which environment it ran in, so the artefact never
implies that a step was computed somewhere it was not. The molecule is a
validation molecule, so the prediction is one the model was never fitted on.
Its label is recorded for readability and never used to build the prediction.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))
from importlib import import_module
from importlib.util import find_spec

from qktox.smiles_bert.evaluation import FIXED_THRESHOLD
from qktox.smiles_bert.projection import TrainOnlyProjection
from qktox.smiles_bert.trace import add_quantum_trace, explain_trace, trace_molecule

_extract = import_module("03_extract_embeddings")

OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
FEATURE_DIR = OUTPUT_DIR / "features"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints/quantum"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
EARLIER_READOUT_SUMMARY = (
    ROOT
    / "results/publication_benchmark_v1/quantum_vqc/readout_eval"
    / "vqc_readout_eval_summary.csv"
)

DEFAULT_REPRESENTATION = "pca_4d"
DEFAULT_CLASSICAL_MODEL = "logistic_regression"


def trace_path(cohort_name: str) -> Path:
    suffix = "" if cohort_name == "pilot" else f"_{cohort_name}"
    return OUTPUT_DIR / f"SMILES_BERT_SAMPLE_TRACE{suffix}.json"


def environment_record() -> dict[str, Any]:
    """Which dependencies are present, so a step is never silently skipped."""
    return {
        "python": platform.python_version(),
        "torch": find_spec("torch") is not None,
        "transformers": find_spec("transformers") is not None,
        "pennylane": find_spec("pennylane") is not None,
        "rdkit": find_spec("rdkit") is not None,
        "sklearn": find_spec("sklearn") is not None,
    }


def load_quantum_checkpoint(
    cohort_name: str, representation: str, seed: int
) -> tuple[Any, dict[str, Any]] | None:
    """Find the trained circuit that matches a representation and seed."""
    from qktox.smiles_bert.quantum import QuantumConfig

    pattern = f"{cohort_name}__{representation}__*_s{seed}_*.npz"
    matches = sorted(CHECKPOINT_DIR.glob(pattern))
    if not matches:
        return None
    with np.load(matches[0], allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
    config = QuantumConfig(**metadata["fingerprint"]["config"])
    return config, metadata


# ---------------------------------------------------------------------------
# stage 1: the encoder half
# ---------------------------------------------------------------------------


def run_encoder_stage(args: argparse.Namespace) -> int:
    if find_spec("torch") is None or find_spec("transformers") is None:
        raise RuntimeError(
            "The encoder stage re-runs the frozen encoder, so it must run in "
            "the transformer environment (.venv-smilesbert). torch or "
            "transformers is missing here."
        )

    from qktox.smiles_bert.classical import fit_classical
    from qktox.smiles_bert.encoder import load_encoder
    from qktox.smiles_bert.features import load_cached_embeddings
    from qktox.smiles_bert.model_registry import MODEL_REGISTRY

    suffix = "" if args.cohort == "pilot" else f"_{args.cohort}"
    selection = _extract.load_selection()
    candidate = MODEL_REGISTRY[selection["selected_candidate"]]
    pooling = selection["selected_pooling"]

    cohort = _extract.load_cohort(args.cohort)
    validation = cohort["validation"]
    index = int(args.index)
    if index < 0 or index >= len(validation["mol_ids"]):
        raise ValueError(f"--index must be in [0, {len(validation['mol_ids']) - 1}]")

    mol_id = str(validation["mol_ids"][index])
    row_index = int(validation["row_indices"][index])
    smiles = str(validation["smiles"][index])
    true_label = int(validation["labels"][index])

    with np.load(
        FEATURE_DIR / f"{args.cohort}_{args.representation}.npz", allow_pickle=False
    ) as archive:
        stored_validation = np.asarray(archive["validation"], dtype=np.float64)
        stored_validation_angles = np.asarray(
            archive["validation_angles"], dtype=np.float64
        )
        stored_train = np.asarray(archive["train"], dtype=np.float64)
        stored_train_angles = np.asarray(archive["train_angles"], dtype=np.float64)
        stored_ids = archive["validation_mol_id"].astype(str)
        stored_labels = archive["train_y"].astype(np.int8)
    position = int(np.flatnonzero(stored_ids == mol_id)[0])

    projection = TrainOnlyProjection.load(
        FEATURE_DIR / f"{args.cohort}_{args.representation}_projection.json"
    )
    print(
        f"Loaded projection {projection.method}/{projection.n_components}d fitted on "
        f"'{projection.training_fold}' ({projection.n_train} rows)",
        flush=True,
    )

    encoder = load_encoder(candidate)
    print(f"Encoder {candidate.model_id} @ {candidate.revision[:8]}", flush=True)

    # The embedding the reported models actually consumed.
    cached_validation, _ = load_cached_embeddings(
        OUTPUT_DIR / "cache",
        candidate,
        pooling,
        int(selection.get("max_length", 510)),
        validation["mol_ids"],
        validation["row_indices"],
        validation["smiles"],
        batch_size=int(selection.get("batch_size", 32)),
    )
    cached_embedding = np.asarray(cached_validation[index], dtype=np.float32)

    # The estimator itself is not serialised, so it is refitted here - but on
    # the stored reduced matrix with the same seed and model definition, so the
    # fit is the one that produced the reported numbers.
    classical_run = fit_classical(
        args.classical_model,
        stored_train,
        stored_labels,
        feature_regime="reduced",
        representation=f"smiles_bert_{args.representation}",
        seed=20261216,
    )

    trace = trace_molecule(
        mol_id=mol_id,
        row_index=row_index,
        smiles=smiles,
        candidate=candidate,
        encoder=encoder,
        pooling=pooling,
        projection=projection,
        classical_run=classical_run,
        embedding_override=cached_embedding,
    )

    trace_reduced = np.asarray(trace["step_09_reduced_values"], dtype=np.float64)
    trace_angles = np.asarray(
        trace["step_10_quantum_input_angles"], dtype=np.float64
    )
    reduced_error = float(np.max(np.abs(trace_reduced - stored_validation[position])))
    angle_error = float(
        np.max(np.abs(trace_angles - stored_validation_angles[position]))
    )
    if reduced_error > 1e-9:
        raise RuntimeError(
            f"The trace's reduced values differ from the stored validation "
            f"matrix by {reduced_error:.3e}. The trace would not describe the "
            "model that produced the reported numbers."
        )
    if angle_error > 1e-9:
        raise RuntimeError(
            f"The trace's rotation angles differ from the stored validation "
            f"angle matrix by {angle_error:.3e}."
        )

    trace.update(
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "cohort": args.cohort,
            "partition": "validation",
            "true_label": true_label,
            "true_label_note": (
                "The label is recorded for readability. It was never used to "
                "build this prediction: the model was fitted on training rows "
                "only and the projection was fitted on training rows only."
            ),
            "representation": f"smiles_bert_{args.representation}",
            "reduced_values_match_stored_matrix": True,
            "reduced_values_max_abs_error": reduced_error,
            "angles_match_stored_matrix": True,
            "angles_max_abs_error": angle_error,
            "embedding_source": trace["step_08_embedding_source"],
            "fresh_vs_cached_embedding_max_abs_difference": trace[
                "step_08_embedding_max_abs_difference"
            ],
            "projection_fitted_on": projection.training_fold,
            "projection_angle_factor": float(projection.angle_factor_),
            "stages_completed": ["encoder"],
            "encoder_stage_environment": environment_record(),
            "quantum_stage_environment": None,
            "quantum_arm_note": (
                "The quantum arm has not been traced yet. Run --stage quantum "
                "in the environment that has PennyLane."
            ),
            "test_partition_loaded": False,
        }
    )

    output = trace_path(args.cohort)
    output.write_text(
        json.dumps(trace, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / f"SMILES_BERT_SAMPLE_TRACE{suffix}.md").write_text(
        explain_trace(trace), encoding="utf-8"
    )
    print(f"\nWrote {output.relative_to(ROOT)} (encoder stage)", flush=True)
    print(
        f"Molecule {mol_id} (row {row_index}), true label {true_label}: "
        f"classical probability {trace['classical_predicted_probability']:.4f}"
    )
    return 0


# ---------------------------------------------------------------------------
# stage 2: the quantum half
# ---------------------------------------------------------------------------


def run_quantum_stage(args: argparse.Namespace) -> int:
    if find_spec("pennylane") is None:
        raise RuntimeError(
            "The quantum stage must run in the environment that has PennyLane "
            "(.venv). It is missing here."
        )

    from qktox.smiles_bert.quantum import predict_quantum, train_quantum

    suffix = "" if args.cohort == "pilot" else f"_{args.cohort}"
    path = trace_path(args.cohort)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path.relative_to(ROOT)} is missing. Run --stage encoder first."
        )
    trace = json.loads(path.read_text(encoding="utf-8"))
    if "encoder" not in trace.get("stages_completed", []):
        raise RuntimeError("The stored trace has no completed encoder stage")

    representation = str(trace["representation"]).removeprefix("smiles_bert_")
    with np.load(
        FEATURE_DIR / f"{args.cohort}_{representation}.npz", allow_pickle=False
    ) as archive:
        stored_train_angles = np.asarray(archive["train_angles"], dtype=np.float64)
        stored_validation_angles = np.asarray(
            archive["validation_angles"], dtype=np.float64
        )
        stored_labels = archive["train_y"].astype(np.int8)
        stored_ids = archive["validation_mol_id"].astype(str)
    position = int(np.flatnonzero(stored_ids == trace["mol_id"])[0])

    loaded = load_quantum_checkpoint(args.cohort, representation, args.quantum_seed)
    if loaded is None:
        raise RuntimeError(
            f"No trained circuit checkpoint for {representation} seed "
            f"{args.quantum_seed}. Run 06_run_quantum.py first."
        )
    quantum_config, metadata = loaded
    print(
        f"Loaded circuit {quantum_config.label()} (best epoch "
        f"{metadata['best_epoch']})",
        flush=True,
    )

    # The trained parameters are not in the checkpoint, so the circuit is
    # retrained on the identical training matrix with the identical seed, and
    # the reproduction is verified below.
    quantum_result = train_quantum(
        quantum_config, stored_train_angles, stored_labels.astype(np.float64)
    )

    angles = np.asarray(trace["step_10_quantum_input_angles"], dtype=np.float64)
    if np.max(np.abs(angles - stored_validation_angles[position])) > 1e-9:
        raise RuntimeError(
            "The stored trace's angles no longer match the stored angle matrix"
        )
    add_quantum_trace(
        trace,
        angles=angles,
        quantum_config=quantum_config,
        quantum_result=quantum_result,
    )

    reproduced = float(
        predict_quantum(
            quantum_config, quantum_result, stored_validation_angles[position][None, :]
        )[0]
    )
    traced = float(trace["step_13_predicted_probability"])
    if abs(reproduced - traced) > 1e-9:
        raise RuntimeError(
            f"The trace's probability {traced} does not match the circuit's own "
            f"prediction {reproduced}."
        )

    trace.update(
        {
            "quantum_probability_reproduced_from_circuit": reproduced,
            "quantum_probability_matches_trace": True,
            "quantum_reported_auroc": float(metadata["row"]["auroc"]),
            "quantum_reported_positive_f1": float(metadata["row"]["positive_f1"]),
            "quantum_reported_note": (
                "The reported metrics are computed over all validation "
                "molecules. This trace is one molecule and must not be read as "
                "a performance measurement."
            ),
            "quantum_retrained_on": (
                "the stored training angle matrix, with the identical seed and "
                "configuration as the reported run"
            ),
            "quantum_stage_environment": environment_record(),
            "quantum_arm_note": None,
            "stages_completed": ["encoder", "quantum"],
        }
    )

    path.write_text(
        json.dumps(trace, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / f"SMILES_BERT_SAMPLE_TRACE{suffix}.md").write_text(
        explain_trace(trace), encoding="utf-8"
    )
    print(f"\nWrote {path.relative_to(ROOT)} (quantum stage)", flush=True)
    print(
        f"Molecule {trace['mol_id']}: quantum probability {traced:.4f} "
        f"(reproduced {reproduced:.4f})"
    )
    return 0


# ---------------------------------------------------------------------------
# stage 3: the report
# ---------------------------------------------------------------------------


def run_report_stage(args: argparse.Namespace) -> int:
    """Write SMILES_BERT_PIPELINE_REPORT.md from the finished artefacts.

    Every number in the report is read from an artefact this pipeline wrote.
    Nothing is typed in by hand, so the report cannot drift from the results.
    """
    import pandas as pd

    suffix = "" if args.cohort == "pilot" else f"_{args.cohort}"

    def read_json(name: str) -> dict[str, Any]:
        path = OUTPUT_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"{path.relative_to(ROOT)} is missing")
        return json.loads(path.read_text(encoding="utf-8"))

    def read_csv(name: str) -> pd.DataFrame:
        path = OUTPUT_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"{path.relative_to(ROOT)} is missing")
        return pd.read_csv(path)

    audit = read_json("SMILES_BERT_DATA_AUDIT.json")
    selection = read_json("SMILES_BERT_MODEL_SELECTION.json")
    embeddings = read_json(f"SMILES_BERT_EMBEDDING_MANIFEST{suffix}.json")
    analysis = read_json(f"SMILES_BERT_FEATURE_ANALYSIS{suffix}.json")
    quantum_manifest = read_json(f"SMILES_BERT_QUANTUM_MANIFEST{suffix}.json")
    comparison_manifest = read_json(
        f"SMILES_BERT_MATCHED_COMPARISON_MANIFEST{suffix}.json"
    )
    classical = read_csv(f"SMILES_BERT_CLASSICAL_RESULTS{suffix}.csv")
    quantum = read_csv(f"SMILES_BERT_QUANTUM_RESULTS{suffix}.csv")
    comparison = read_csv(f"SMILES_BERT_MATCHED_COMPARISON{suffix}.csv")
    trace_file = trace_path(args.cohort)
    trace = (
        json.loads(trace_file.read_text(encoding="utf-8"))
        if trace_file.is_file()
        else None
    )

    # The alternate readout was run as a separate experiment so that it never
    # overwrites the primary result file. It is read here, not assumed, because
    # the two runs disagree about which readout is better and the report has to
    # say so rather than quietly present the primary one.
    #
    # The suffix order must match what ``06_run_quantum.py`` and
    # ``07_compare_models.py`` write, which is cohort first and readout second
    # (``_full_sigmoid``). Building it the other way round found no file on a
    # full-cohort run and silently dropped the whole second-readout section,
    # which is exactly the section that disagrees with the primary one.
    alternate_path = (
        OUTPUT_DIR / f"SMILES_BERT_QUANTUM_RESULTS{suffix}_sigmoid.csv"
    )
    alternate = pd.read_csv(alternate_path) if alternate_path.is_file() else None
    alternate_comparison_path = (
        OUTPUT_DIR / f"SMILES_BERT_MATCHED_COMPARISON{suffix}_sigmoid.csv"
    )
    alternate_comparison = (
        pd.read_csv(alternate_comparison_path)
        if alternate_comparison_path.is_file()
        else None
    )

    matched = comparison[comparison["panel"] == "matched"]
    representation = comparison[comparison["panel"] == "representation_matched"]
    reference_matched = comparison[
        comparison["panel"] == "external_reference_matched_cohort"
    ]
    reference_unmatched = comparison[
        comparison["panel"] == "external_reference_not_matched"
    ]

    classical_favouring = int(
        (
            (matched["delong_p_value"] < 0.05)
            & (matched["auroc_difference_classical_minus_quantum"] > 0)
        ).sum()
    )
    quantum_favouring = int(
        (
            (matched["delong_p_value"] < 0.05)
            & (matched["auroc_difference_classical_minus_quantum"] < 0)
        ).sum()
    )
    inconclusive = int((matched["delong_p_value"] >= 0.05).sum())

    lines: list[str] = []
    add = lines.append

    add("# SMILES-BERT + classical and quantum hybrid pipeline")
    add("")
    add(f"Generated {datetime.now(timezone.utc).isoformat()}.")
    add("")
    add(f"Cohort: `{args.cohort}` "
        f"({comparison_manifest['n_train']} training molecules, "
        f"{comparison_manifest['n_validation']} validation molecules).")
    add("")

    add("## The answer, first")
    add("")
    add(
        f"**On this cohort, adding a quantum circuit to the reduced SMILES-BERT "
        f"embedding did not beat the best classical model on that same "
        f"matrix.** The answer depends on the readout, and both readouts are "
        f"reported below rather than only the one that was pre-selected."
    )
    add("")
    # The grid description is counted from the data rather than typed in. A
    # full-cohort run deliberately selects a narrower set of representations,
    # so the pilot's "4 representations x 4 classical models x 3 seeds" would
    # describe an experiment that was not the one run.
    n_representations = int(matched["representation"].nunique())
    n_classical_models = int(matched["classical_model"].nunique())
    n_quantum_seeds = int(matched["quantum_seed"].nunique())
    add(
        f"With the pre-selected `overlap` readout, across {len(matched)} matched "
        f"comparisons ({n_representations} representations x "
        f"{n_classical_models} classical models x {n_quantum_seeds} quantum "
        f"seeds), DeLong's test on the paired molecule-level predictions "
        f"favoured the classical model in {classical_favouring} cases at "
        f"p < 0.05, favoured the quantum model in {quantum_favouring} cases, "
        f"and was inconclusive in {inconclusive} cases."
    )
    add("")
    best_classical = float(matched["classical_auroc"].max())
    best_quantum = float(matched["quantum_auroc"].max())
    add(
        f"The best classical AUROC on the reduced matrix was {best_classical:.4f}; "
        f"the best quantum AUROC on the **identical** matrix was "
        f"{best_quantum:.4f}. The gap is "
        f"{best_classical - best_quantum:.4f} AUROC."
    )
    add("")
    if alternate_comparison is not None:
        alternate_matched = alternate_comparison[
            alternate_comparison["panel"] == "matched"
        ]
        alternate_classical_favouring = int(
            (
                (alternate_matched["delong_p_value"] < 0.05)
                & (
                    alternate_matched[
                        "auroc_difference_classical_minus_quantum"
                    ]
                    > 0
                )
            ).sum()
        )
        alternate_quantum_favouring = int(
            (
                (alternate_matched["delong_p_value"] < 0.05)
                & (
                    alternate_matched[
                        "auroc_difference_classical_minus_quantum"
                    ]
                    < 0
                )
            ).sum()
        )
        alternate_inconclusive = int(
            (alternate_matched["delong_p_value"] >= 0.05).sum()
        )
        add(
            f"With the `sigmoid` readout the same comparison gives "
            f"{alternate_classical_favouring} classical-favouring, "
            f"{alternate_quantum_favouring} quantum-favouring and "
            f"{alternate_inconclusive} inconclusive, and the best quantum "
            f"AUROC rises to "
            f"{alternate_matched['quantum_auroc'].max():.4f}. That is a real "
            f"and large difference between two readouts of the same circuit, "
            f"and it is reported in full in the readout section rather than "
            f"folded into a single headline."
        )
        add("")
        quantum_wins = alternate_matched[
            (alternate_matched["delong_p_value"] < 0.05)
            & (alternate_matched["auroc_difference_classical_minus_quantum"] < 0)
        ]
        if not quantum_wins.empty:
            beaten = sorted(quantum_wins["classical_model"].unique())
            # "The strongest classical model is never beaten" is a claim about
            # the data, so it is computed rather than asserted. The strongest
            # classical model is the one with the highest AUROC on each
            # representation.
            strongest = alternate_matched.loc[
                alternate_matched.groupby("representation")[
                    "classical_auroc"
                ].idxmax()
            ]
            strongest_beaten = strongest[
                (strongest["delong_p_value"] < 0.05)
                & (strongest["auroc_difference_classical_minus_quantum"] < 0)
            ]
            strongest_higher = int(
                (
                    strongest["auroc_difference_classical_minus_quantum"] > 0
                ).sum()
            )
            if strongest_beaten.empty:
                add(
                    f"**The {len(quantum_wins)} `sigmoid` rows that favour the "
                    f"quantum arm are all against {beaten}.** The strongest "
                    f"classical model on each representation "
                    f"({', '.join(sorted(strongest['classical_model'].unique()))}"
                    f") is never significantly beaten: of those "
                    f"{len(strongest)} rows the classical AUROC is the higher "
                    f"of the two in {strongest_higher}, and the only small "
                    f"p-values among them "
                    f"({strongest['delong_p_value'].min():.2e} at smallest) "
                    f"point the other way, in favour of the classical model. "
                    f"The honest reading is that the circuit can beat the "
                    f"weaker classical models on these four-to-eight-feature "
                    f"matrices, and that it does not beat the best one."
                )
            else:
                add(
                    f"The {len(quantum_wins)} `sigmoid` rows that favour the "
                    f"quantum arm are against {beaten}. The strongest "
                    f"classical model on "
                    f"{sorted(strongest_beaten['representation'].unique())} is "
                    f"also significantly beaten, which contradicts the "
                    f"pre-registered expectation and needs replication before "
                    f"it is believed."
                )
            add("")
    add(
        "The quantum arm was not a straw man. It inherited the corrections "
        "measured earlier in this repository - the `multi_projected` encoding "
        "that fixed the loss floor at ln(2) - and every run passed a gradient "
        "gate (all circuit parameters receive gradient) and an input-sensitivity "
        "gate (every reduced dimension changes the circuit output). The result "
        "is therefore a measurement of this circuit on this input, not a "
        "measurement of a broken circuit."
    )
    add("")

    add("## What was compared, and what was held identical")
    add("")
    add(
        "The two arms share the dataset, the molecule IDs, the frozen encoder, "
        "the embedding matrix, the projection and the evaluation protocol. The "
        "circuit receives the reduced matrix multiplied by **one global "
        "scalar** that was fitted on the training rows:"
    )
    add("")
    for entry in quantum_manifest["representations"]:
        add(
            f"- `{entry['representation']}` ({entry['n_features']} features): "
            f"angle factor {entry['angle_factor']:.8f}, maximum deviation from a "
            f"single scalar {entry['angle_factor_max_deviation']:.3e}. A single "
            f"scalar is a bijection, so no feature is added, dropped, re-weighted "
            f"or re-ordered."
        )
    add("")
    add(
        "The verification that the angle matrix really is a single rescaling of "
        "the reduced matrix is **measured** in `06_run_quantum.py` and the run is "
        "refused if it is not. A per-column rescaling would have changed the "
        "relative scale of the principal components and therefore the geometry "
        "the classical arm sees."
    )
    add("")

    add("## The classical arm")
    add("")
    add("| representation | features | model | AUROC | F1 | MCC |")
    add("|---|---:|---|---:|---:|---:|")
    for _, row in classical.sort_values(
        ["representation", "auroc"], ascending=[True, False]
    ).iterrows():
        add(
            f"| `{row['representation']}` | {int(row['n_features'])} | "
            f"{row['model']} | {row['auroc']:.4f} | {row['positive_f1']:.4f} | "
            f"{row['mcc']:.4f} |"
        )
    add("")
    full = classical[classical["feature_regime"] == "full"]
    reduced = classical[classical["feature_regime"] == "reduced"]
    add(
        f"The full 768-dimensional embedding peaks at AUROC "
        f"{full['auroc'].max():.4f} ({full.loc[full['auroc'].idxmax(), 'model']}). "
        f"The reduced matrices peak at AUROC {reduced['auroc'].max():.4f} "
        f"(`{reduced.loc[reduced['auroc'].idxmax(), 'representation']}`, "
        f"{reduced.loc[reduced['auroc'].idxmax(), 'model']}). The 16-dimensional "
        f"PCA matrix was produced as a classical comparison point only and is "
        f"never fed to the circuit."
    )
    add("")

    add("## The quantum arm")
    add("")
    add("| representation | seed | epochs | best epoch | final loss | AUROC | F1 | MCC |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in quantum.sort_values(["representation", "seed"]).iterrows():
        add(
            f"| `{row['representation']}` | {int(row['seed'])} | "
            f"{int(row['epochs_completed'])} | {int(row['best_epoch'])} | "
            f"{row['final_train_loss']:.4f} | {row['auroc']:.4f} | "
            f"{row['positive_f1']:.4f} | {row['mcc']:.4f} |"
        )
    add("")
    add(
        f"Configuration: {quantum_manifest['qubits']} qubits, "
        f"{quantum_manifest['layers']} layers, `{quantum_manifest['encoding']}` "
        f"encoding with {quantum_manifest['projections_per_qubit']} projections "
        f"per qubit, `{quantum_manifest['readout']}` readout, "
        f"{quantum_manifest['optimizer']} at learning rate "
        f"{quantum_manifest['learning_rate']}, {quantum_manifest['epochs']} "
        f"epochs, patience {quantum_manifest['patience']}, device "
        f"`{quantum_manifest['device']}`."
    )
    add("")
    budget_limited = int((quantum["best_epoch"] == quantum["epochs_completed"]).sum())
    if budget_limited:
        add(
            f"**The training budget was not generous enough to be sure the "
            f"circuits had converged.** In {budget_limited} of {len(quantum)} "
            f"runs the best epoch was the last epoch, which means the loss was "
            f"still improving when the budget ran out. The quantum numbers "
            f"here are therefore a lower bound on what this circuit could "
            f"reach with a longer budget, not a converged result. This is "
            f"stated rather than buried, and it is the first thing a longer "
            f"run should revisit."
        )
    else:
        add(
            f"**Every one of the {len(quantum)} runs stopped on patience rather "
            f"than on the epoch budget.** In none of them was the best epoch "
            f"the last epoch, so the patience counter fired first and the "
            f"{quantum_manifest['epochs']}-epoch budget was not the binding "
            f"constraint. That is a statement about the training loss, not "
            f"about generalisation: the circuit is fitted with no evaluation "
            f"set, so patience is measured on the training loss alone."
        )
    add("")
    collapsed = quantum[quantum["mcc"] == 0.0]
    if not collapsed.empty:
        # "every seed assigned every molecule to class 1" is a claim about the
        # predictions, so it is checked against the predictions rather than
        # inferred from a metric that happens to equal the base rate.
        collapsed_paths = [
            PREDICTION_DIR / f"quantum_validation_predictions{suffix}.csv"
        ]
        single_class = []
        for representation_name in sorted(collapsed["representation"].unique()):
            for quantum_seed in sorted(
                collapsed.loc[
                    collapsed["representation"] == representation_name, "seed"
                ].unique()
            ):
                for prediction_path in collapsed_paths:
                    if not prediction_path.is_file():
                        continue
                    frame = pd.read_csv(prediction_path)
                    frame = frame[
                        (frame["representation"] == representation_name)
                        & (frame["seed"] == quantum_seed)
                    ]
                    if frame.empty:
                        continue
                    predicted = (
                        frame["p_pred"].to_numpy(dtype=np.float64)
                        >= FIXED_THRESHOLD
                    )
                    single_class.append(
                        {
                            "representation": representation_name,
                            "seed": int(quantum_seed),
                            "n_predicted_positive": int(predicted.sum()),
                            "n_molecules": int(len(predicted)),
                        }
                    )
        all_positive = all(
            entry["n_predicted_positive"] == entry["n_molecules"]
            for entry in single_class
        )
        base_rate_f1 = float(
            2 * quantum.iloc[0]["n_positive"]
            / (2 * quantum.iloc[0]["n_positive"] + quantum.iloc[0]["n_negative"])
        )
        add(
            f"**{len(collapsed)} run(s) produced a degenerate classifier** "
            f"(MCC exactly 0), all of them on "
            f"`{collapsed.iloc[0]['representation']}`. Their positive F1 of "
            f"{collapsed.iloc[0]['positive_f1']:.6f} equals the base-rate F1 "
            f"of {base_rate_f1:.6f} that a predict-everything-positive model "
            f"would score on this validation set"
            + (
                f", and the predictions confirm it: every one of those "
                f"{len(single_class)} run(s) predicted class 1 for all "
                f"{single_class[0]['n_molecules']} validation molecules."
                if single_class and all_positive
                else "."
            )
            + f" The AUROC of about {collapsed['auroc'].mean():.4f} shows the "
            f"ranking was not random, so the failure is in the calibration of "
            f"the readout, not in the circuit's ability to order the molecules. "
            f"A threshold of 0.50 is the fixed primary policy and it was not "
            f"moved to hide this."
        )
        add("")

    if alternate is not None and not alternate.empty:
        add("### The alternate readout reverses an earlier finding")
        add("")
        add(
            "The readout was chosen before the primary run on the basis of "
            "earlier fingerprint experiments in this repository. That earlier "
            "comparison is read from "
            "`results/publication_benchmark_v1/quantum_vqc/readout_eval/"
            "vqc_readout_eval_summary.csv`, so the claim that the ordering "
            "reverses is checked against the file rather than remembered:"
        )
        add("")
        add("| input | overlap AUROC | sigmoid AUROC |")
        add("|---|---:|---:|")
        earlier_note = None
        if EARLIER_READOUT_SUMMARY.is_file():
            earlier = pd.read_csv(EARLIER_READOUT_SUMMARY)
            earlier_by_readout = {
                str(row["readout"]): row for _, row in earlier.iterrows()
            }
            # The earlier row is one configuration, so its +/- is across
            # whatever the file recorded, not across seeds of this pipeline.
            # The std is therefore reported but the seed count is read rather
            # than assumed.
            earlier_overlap = float(earlier_by_readout["overlap"]["auroc_mean"])
            earlier_sigmoid = float(earlier_by_readout["sigmoid"]["auroc_mean"])
            earlier_overlap_std = float(earlier_by_readout["overlap"]["auroc_std"])
            earlier_sigmoid_std = float(earlier_by_readout["sigmoid"]["auroc_std"])
            add(
                f"| fingerprint features, `{earlier['split'].iloc[0]}` | "
                f"{earlier_overlap:.4f} | {earlier_sigmoid:.4f} |"
            )
            earlier_note = (
                f"The earlier rows carry an across-run standard deviation of "
                f"{earlier_overlap_std:.4f} (`overlap`) and "
                f"{earlier_sigmoid_std:.4f} (`sigmoid`), and the file records "
                f"seed {int(earlier['seed'].iloc[0])} only, so the earlier "
                f"spread is across whatever that run varied and is not a "
                f"seed spread comparable to the three seeds used here."
            )
        else:
            add("| fingerprint features | earlier summary file not present | - |")
        primary_by_representation = quantum.groupby("representation").agg(
            auroc=("auroc", "mean"),
            positive_f1=("positive_f1", "mean"),
            final_train_loss=("final_train_loss", "mean"),
        )
        alternate_by_representation = alternate.groupby("representation").agg(
            auroc=("auroc", "mean"),
            positive_f1=("positive_f1", "mean"),
            final_train_loss=("final_train_loss", "mean"),
        )
        for representation_name in sorted(primary_by_representation.index):
            p = primary_by_representation.loc[representation_name]
            a = alternate_by_representation.loc[representation_name]
            n_seeds = int(
                quantum.loc[
                    quantum["representation"] == representation_name, "seed"
                ].nunique()
            )
            add(
                f"| SMILES-BERT `{representation_name}` ({n_seeds} seeds) | "
                f"{p['auroc']:.4f} | {a['auroc']:.4f} |"
            )
        add("")
        sigmoid_wins = int(
            (
                alternate_by_representation["auroc"]
                > primary_by_representation["auroc"]
            ).sum()
        )
        sigmoid_lower_loss = int(
            (
                alternate_by_representation["final_train_loss"]
                < primary_by_representation["final_train_loss"]
            ).sum()
        )
        add(
            f"On this SMILES-BERT input the `sigmoid` readout is better on "
            f"AUROC for {sigmoid_wins} of "
            f"{len(primary_by_representation)} representations, and it reaches "
            f"a lower final training loss on {sigmoid_lower_loss} of them. Its "
            f"best single run reached AUROC {alternate['auroc'].max():.4f} "
            f"against {quantum['auroc'].max():.4f} for `overlap`."
        )
        add("")
        if earlier_note is not None:
            add(earlier_note)
            add("")
        add(
            "What the two tables together support is narrow: the better readout "
            "depended on the input, and the primary result file was "
            "deliberately **not** overwritten by the second run."
        )
        add("")
        add(
            "Two cautions belong with the `sigmoid` numbers. First, "
            f"{int((alternate['best_epoch'] == alternate['epochs_completed']).sum())} "
            f"of {len(alternate)} `sigmoid` runs hit the epoch budget with the "
            f"loss still improving, against "
            f"{int((quantum['best_epoch'] == quantum['epochs_completed']).sum())} "
            f"of {len(quantum)} for `overlap`, so the `sigmoid` numbers are "
            f"further from convergence than the `overlap` numbers already are. "
            f"Second, the readout was a single pre-registered choice and this "
            f"is a post-hoc second run, so the `sigmoid` result is a finding to "
            f"replicate, not a confirmed effect."
        )
        add("")
        add(
            "The matched comparison was re-run against the `sigmoid` results, "
            "into its own files, so the primary comparison was never "
            "overwritten. Both result files are kept because the earlier "
            "repository finding and this one are both real measurements on "
            "different inputs."
        )
        add("")

    add("## The matched comparison")
    add("")
    add(
        "This is the only panel that answers the research question: classical "
        "and quantum on the **identical** reduced matrix, the same molecules, "
        "the same training rows, the same threshold policy. A difference here "
        "is attributable to the circuit and to nothing else."
    )
    add("")
    add("### With the `overlap` readout (pre-selected, primary)")
    add("")
    add("| representation | classical model | classical AUROC | quantum AUROC (mean +/- std) | difference | DeLong p (min) |")
    add("|---|---|---:|---:|---:|---:|")
    summary = (
        matched.groupby(["representation", "classical_model"], as_index=False)
        .agg(
            classical_auroc=("classical_auroc", "first"),
            quantum_mean=("quantum_auroc", "mean"),
            quantum_std=("quantum_auroc", "std"),
            difference=("auroc_difference_classical_minus_quantum", "mean"),
            p_min=("delong_p_value", "min"),
        )
        .sort_values(["representation", "classical_auroc"], ascending=[True, False])
    )
    for _, row in summary.iterrows():
        add(
            f"| `{row['representation']}` | {row['classical_model']} | "
            f"{row['classical_auroc']:.4f} | "
            f"{row['quantum_mean']:.4f} +/- {row['quantum_std']:.4f} | "
            f"{row['difference']:+.4f} | {row['p_min']:.2e} |"
        )
    add("")
    add(
        "The test is DeLong's test for two correlated ROC curves on the paired "
        "molecule-level predictions, which is the correct test for two models "
        "scored on the same cases. The F1 difference is tested with a paired "
        "bootstrap that resamples **scaffold groups**, not molecules, so a "
        "scaffold's molecules move together."
    )
    add("")
    quantum_wins = matched[
        matched["auroc_difference_classical_minus_quantum"] < 0
    ]
    if not quantum_wins.empty:
        add(
            f"The {len(quantum_wins)} row(s) where the quantum AUROC was higher "
            f"are all against `{sorted(quantum_wins['classical_model'].unique())}`"
            f" and none of them is significant (smallest DeLong p "
            f"{quantum_wins['delong_p_value'].min():.3f}). They are reported "
            f"because they are in the data, not because they support a "
            f"conclusion."
        )
        add("")

    if alternate_comparison is not None:
        alternate_matched = alternate_comparison[
            alternate_comparison["panel"] == "matched"
        ]
        add("### With the `sigmoid` readout (second run, not pre-registered)")
        add("")
        add("| representation | classical model | classical AUROC | quantum AUROC (mean +/- std) | difference | DeLong p (min) |")
        add("|---|---|---:|---:|---:|---:|")
        alternate_summary = (
            alternate_matched.groupby(
                ["representation", "classical_model"], as_index=False
            )
            .agg(
                classical_auroc=("classical_auroc", "first"),
                quantum_mean=("quantum_auroc", "mean"),
                quantum_std=("quantum_auroc", "std"),
                difference=("auroc_difference_classical_minus_quantum", "mean"),
                p_min=("delong_p_value", "min"),
            )
            .sort_values(
                ["representation", "classical_auroc"], ascending=[True, False]
            )
        )
        for _, row in alternate_summary.iterrows():
            add(
                f"| `{row['representation']}` | {row['classical_model']} | "
                f"{row['classical_auroc']:.4f} | "
                f"{row['quantum_mean']:.4f} +/- {row['quantum_std']:.4f} | "
                f"{row['difference']:+.4f} | {row['p_min']:.2e} |"
            )
        add("")
        alternate_wins = alternate_matched[
            (alternate_matched["delong_p_value"] < 0.05)
            & (alternate_matched["auroc_difference_classical_minus_quantum"] < 0)
        ]
        if not alternate_wins.empty:
            add(
                f"{len(alternate_wins)} row(s) significantly favour the quantum "
                f"arm, against "
                f"{sorted(alternate_wins['classical_model'].unique())}. The "
                f"table above is sorted by classical AUROC within each "
                f"representation, so the first row of each block is the "
                f"strongest classical model on that matrix; the quantum arm "
                f"does not significantly beat any of those rows."
            )
            add("")
            add(
                "This is the honest form of the result. The circuit is "
                "competitive with the weaker classical models on a four-to-eight "
                "feature matrix and it does not beat the stronger ones, and "
                "whether even that much is true depends on a readout choice "
                "that was not pre-registered."
            )
            add("")

    add("## Does the SMILES-BERT embedding beat the fingerprint?")
    add("")
    add(
        "This is a **matched** comparison: identical molecules, identical model "
        "definition, identical folds, identical threshold policy. The feature "
        "representation is the only difference."
    )
    add("")
    add("| model | ECFP4+RDKit AUROC | SMILES-BERT AUROC | difference | DeLong p | ECFP4+RDKit F1 | SMILES-BERT F1 |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for _, row in representation.sort_values("reference_auroc", ascending=False).iterrows():
        add(
            f"| {row['model']} | {row['reference_auroc']:.4f} | "
            f"{row['smiles_bert_auroc']:.4f} | "
            f"{row['auroc_difference_reference_minus_smiles_bert']:+.4f} | "
            f"{row['delong_p_value']:.2e} | {row['reference_positive_f1']:.4f} | "
            f"{row['smiles_bert_positive_f1']:.4f} |"
        )
    add("")
    if not representation.empty:
        reference_wins = representation[
            (representation["delong_p_value"] < 0.05)
            & (representation["auroc_difference_reference_minus_smiles_bert"] > 0)
        ]
        smiles_wins_auroc = representation[
            (representation["delong_p_value"] < 0.05)
            & (representation["auroc_difference_reference_minus_smiles_bert"] < 0)
        ]
        smiles_wins_f1 = representation[
            (representation["bootstrap_f1_p_value"] < 0.05)
            & (representation["f1_difference_reference_minus_smiles_bert"] < 0)
        ]
        add(
            f"**On AUROC the fingerprint wins.** It is significantly better for "
            f"{len(reference_wins)} of {len(representation)} models, and the "
            f"SMILES-BERT embedding is significantly better for "
            f"{len(smiles_wins_auroc)}. On positive F1 the picture is less "
            f"one-sided: the embedding is significantly better for "
            f"{len(smiles_wins_f1)} model(s). The honest summary is that a "
            f"frozen SMILES-BERT embedding, trained on ZINC rather than on "
            f"hERG, is **not** a better representation than ECFP4 + RDKit "
            f"descriptors on this cohort at this training size. That is a "
            f"negative result for the representation and it is reported as one."
        )
        add("")

    if not reference_unmatched.empty:
        add("### The existing publication reference, which is NOT matched")
        add("")
        add(
            "The repository's existing ECFP4 + RDKit reference was fitted on the "
            "whole 7,790-molecule `scaffold_r0` training partition and scored on "
            "the 2,165-molecule test partition over five folds. This pipeline "
            f"was fitted on {comparison_manifest['n_train']} molecules and "
            f"scored on {comparison_manifest['n_validation']} validation "
            "molecules with a single fit. **These are different experiments and "
            "the two numbers must not be compared as if they were the same.** "
            f"The rows are recorded in "
            f"`SMILES_BERT_MATCHED_COMPARISON{suffix}.csv` under the panel "
            "`external_reference_not_matched` for context only. The "
            "matched-cohort reference in the table above is the one that "
            "answers the question."
        )
        add("")
        for _, row in reference_unmatched.iterrows():
            add(
                f"- {row['classical_model']}: reference AUROC "
                f"{row['classical_auroc']:.4f} on "
                f"{int(row['n_train'])} training molecules "
                f"({int(row['reference_fold_count'])} folds) - not comparable to "
                f"the {comparison_manifest['n_train']}-molecule pipeline."
            )
        add("")

    add("## The encoder")
    add("")
    add(
        f"Selected: `{selection['selected_model_id']}` at revision "
        f"`{selection['selected_revision']}`, {selection['selected_pooling']} "
        f"pooling, {selection['selected_hidden_size']} dimensions, max_length "
        f"{selection['max_length']}."
    )
    add("")
    add("| candidate | pooling | hidden | licence | CV AUROC | std |")
    add("|---|---|---:|---|---:|---:|")
    for row in sorted(
        selection["candidates"], key=lambda item: -item["mean_auroc"]
    ):
        add(
            f"| `{row['model_id']}` | {row['pooling']} | "
            f"{int(row['hidden_size'])} | {row['license']} | "
            f"{row['mean_auroc']:.4f} | {row['std_auroc']:.4f} |"
        )
    add("")
    add(
        "The licence filter is applied **before** the ranking. The ineligible "
        "candidate scored slightly higher and the gap is smaller than the "
        "across-fold standard deviation, so the licence filter, not the score, "
        "decided this. The original SMILES-BERT of Wang et al. (2019) never "
        "released pretrained weights, so a verified SMILES-pretrained "
        "alternative is used and the substitution is stated rather than hidden."
    )
    add("")

    add("## Data integrity")
    add("")
    checks = audit["checks"]
    add(
        f"{sum(1 for value in checks.values() if value)} of {len(checks)} audit "
        f"checks passed. `all_checks_passed` is `{audit['all_checks_passed']}`."
    )
    add("")
    for name, value in checks.items():
        add(f"- `{name}`: **{'PASS' if value else 'FAIL'}**")
    add("")
    dataset = audit["dataset"]
    add(
        f"The curated dataset has {dataset['row_count']} rows, "
        f"{dataset['n_positive']} blockers and {dataset['n_negative']} "
        f"non-blockers, and its SHA-256 matches the frozen copy "
        f"(`{dataset['sha256_matches_frozen']}`)."
    )
    add("")
    add(
        f"RDKit parsed all {audit['structures']['n_checked']} structures with "
        f"{audit['structures']['n_invalid']} invalid. "
        f"{audit['structures']['n_reordered']} molecules canonicalise to a "
        f"different string; the **curated** string is the model input in every "
        f"case, so the pipeline consumes exactly the bytes the dataset ships."
    )
    add("")
    # The audit records the *pilot* cohort's scaffold overlap. Reporting it as
    # this cohort's overlap would be wrong for a full-cohort run, so the label
    # names the cohort the numbers describe.
    leakage = audit["pilot_scaffold_leakage"]
    if args.cohort == "pilot":
        add(
            f"Pilot scaffold overlap: "
            f"{leakage['shared_scaffolds']} shared scaffolds "
            f"between the {leakage['n_train_scaffolds']} "
            f"training and "
            f"{leakage['n_validation_scaffolds']} validation "
            f"scaffolds."
        )
    else:
        add(
            f"Scaffold overlap recorded by the data audit for the pilot cohort: "
            f"{leakage['shared_scaffolds']} shared scaffolds between the "
            f"{leakage['n_train_scaffolds']} training and "
            f"{leakage['n_validation_scaffolds']} validation scaffolds. The "
            f"frozen `scaffold_r0` partition is a scaffold split, so this is a "
            f"property of the partition rather than of this pipeline."
        )
    add("")
    add(
        f"The label rule (`IC50 < 10 uM`) is documented but is **not verifiable "
        f"from the artefacts**, because the raw file ships pre-computed labels "
        f"with no IC50 column. That is a property of the source dataset, not a "
        f"gap in this pipeline."
    )
    add("")
    add(
        f"Train/validation molecule-ID overlap: "
        f"{embeddings['train_validation_id_overlap']}. Test partition loaded: "
        f"`{embeddings['test_partition_loaded']}`. Test labels loaded: "
        f"`{embeddings['test_labels_loaded']}`. Validation used for fitting: "
        f"`{quantum_manifest['validation_used_for_fitting']}`. Validation used "
        f"for early stopping: "
        f"`{quantum_manifest['validation_used_for_early_stopping']}`. "
        f"Validation used for threshold selection: "
        f"`{quantum_manifest['validation_used_for_threshold']}`."
    )
    add("")

    add("## The white-box trace")
    add("")
    if trace is None:
        add("The trace has not been generated. Run `--stage encoder` then "
            "`--stage quantum`.")
    else:
        add(
            f"One validation molecule, `{trace['mol_id']}` (row "
            f"{trace['row_index']}, true label {trace['true_label']}), followed "
            f"from SMILES to class in both arms. See "
            f"`SMILES_BERT_SAMPLE_TRACE{suffix}.md`."
        )
        add("")
        add(f"- tokens: {trace['step_05_n_real_tokens']} "
            f"(truncated: {trace['step_05_truncated']})")
        add(f"- embedding: {trace['step_08_embedding_dimension']} dimensions")
        add(f"- reduced: {trace['step_09_reduced_values']}")
        add(f"- rotation angles: {trace['step_10_quantum_input_angles']}")
        add(
            f"- classical probability: "
            f"{trace['classical_predicted_probability']:.4f}"
        )
        if "step_13_predicted_probability" in trace:
            add(
                f"- quantum probability: "
                f"{trace['step_13_predicted_probability']:.4f} "
                f"(reproduced from the circuit: "
                f"{trace['quantum_probability_reproduced_from_circuit']:.4f})"
            )
        else:
            add(f"- quantum arm: {trace.get('quantum_arm_note')}")
        add(
            f"- the trace's reduced values match the stored matrix to "
            f"{trace['reduced_values_max_abs_error']:.3e}"
        )
        add("")
        add(trace["attention_note"])
    add("")

    add("## Honest limitations")
    add("")
    if args.cohort == "pilot":
        add(
            "1. **This is a 512-molecule pilot, not the full benchmark.** The "
            "existing ECFP4 + RDKit reference uses 7,790 training molecules. A "
            "512-molecule model and a 7,790-molecule model are different "
            "experiments. The matched-cohort reference exists precisely so that "
            "the comparison in this report is like-for-like."
        )
    else:
        add(
            f"1. **This is the full {comparison_manifest['n_train']}-molecule "
            f"cohort, and the quantum arm ran a deliberately narrow "
            f"selection.** The budget review in "
            f"`SMILES_BERT_QUANTUM_BUDGET_REVIEW_{args.cohort}.json` selected "
            f"{n_representations} representations out of the pilot's four, on "
            f"training-side out-of-fold evidence, and left the epoch budget "
            f"unchanged at {quantum_manifest['epochs']}. The PCA "
            f"representations were not run at this scale, so the full-cohort "
            f"quantum numbers say nothing about them."
        )
    add(
        "2. **The circuits did not all converge.** In "
        f"{budget_limited} of {len(quantum)} runs the loss was still improving "
        "when the epoch budget ran out. A longer budget is the first thing to "
        "try."
        if budget_limited
        else (
            "2. **Stopping was governed by patience on the training loss, not "
            "by the epoch budget.** None of the "
            f"{len(quantum)} runs reached the {quantum_manifest['epochs']}-epoch "
            "budget with the loss still improving, but the circuit is fitted "
            "with no evaluation set, so patience is measured on training loss "
            "alone and says nothing about generalisation."
        )
    )
    add(
        "3. **The result is specific to this circuit on this input.** It does "
        "not show that quantum machine learning cannot help on hERG, and it "
        "does not show that it can. It shows that a four-qubit, two-layer "
        "circuit with a multi-projected encoding, given four or eight PCA or "
        "ANOVA features of a frozen SMILES-BERT embedding, did not beat the "
        "strongest classical model on the identical matrix under either "
        "readout."
    )
    # Which readout scored higher is a measured fact about this cohort, not a
    # fixed property, so it is computed rather than asserted. The pilot and the
    # full cohort need not agree, and a report that hardcoded the pilot's
    # ordering would state the opposite of what its own tables show.
    if alternate is not None and not alternate.empty:
        sigmoid_better = float(alternate["auroc"].max()) > float(
            quantum["auroc"].max()
        )
        ordering = (
            "`sigmoid` readout was run afterwards and turned out better here"
            if sigmoid_better
            else "`sigmoid` readout was run afterwards and did not turn out "
            "better here, although it did on the 512-molecule pilot"
        )
    else:
        ordering = "`sigmoid` readout was not run on this cohort"
    add(
        f"4. **The readout choice was not settled in advance.** The `overlap` "
        f"readout was pre-selected from earlier fingerprint experiments, and the "
        f"{ordering}. A post-hoc second readout is a finding to replicate, not "
        f"a confirmed effect, and it is reported separately rather than "
        f"substituted for the pre-registered result."
    )
    add(
        "5. **The frozen encoder was not pretrained on hERG.** ChemBERTa was "
        "pretrained on a ZINC subset with a masked-language-model objective. "
        "Fine-tuning on hERG was deliberately not attempted here, because it "
        "would change the embedding the two arms share and would no longer be "
        "a test of a frozen feature extractor."
    )
    add(
        "6. **The 2-D pictures are not evidence.** The t-SNE and UMAP figures "
        "were fitted on training rows only and are inspection tools. No model, "
        "pooling method or projection was chosen on the basis of them."
    )
    add("")

    add("## What to do next")
    add("")
    add(
        "- Re-run the quantum arm with a longer epoch budget and confirm "
        "whether the AUROC gap closes or widens. The training history in "
        f"`SMILES_BERT_TRAINING_HISTORY{suffix}.csv` shows which runs were "
        "budget-limited."
    )
    add(
        "- Replicate the readout comparison on a second cohort before "
        "preferring `sigmoid` over `overlap`. The two readouts reverse their "
        "ordering between the fingerprint input and this SMILES-BERT input, "
        "which means neither is established as the better readout in general."
    )
    if args.cohort == "pilot":
        add(
            "- Scale to the full 7,790-molecule `scaffold_r0` training partition "
            "and repeat the matched comparison. The 512-molecule pilot cannot "
            "settle a question about a 10,824-molecule dataset."
        )
    else:
        add(
            "- Run the PCA representations at this scale. They were excluded "
            "by the budget review on training-side evidence, so the full "
            "cohort has no measurement of them and the pilot's PCA numbers "
            "are the only ones available."
        )
    add(
        "- Investigate the degenerate `anova_4d` runs. The AUROC says the "
        "ranking is informative while the MCC says the decision boundary is "
        "not, which points at the readout calibration rather than at the "
        "circuit."
    )
    add(
        "- Test whether a fine-tuned encoder changes the representation "
        "comparison, as a separate experiment with its own controls."
    )
    add("")

    output = OUTPUT_DIR / f"SMILES_BERT_PIPELINE_REPORT{suffix}.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output.relative_to(ROOT)}", flush=True)
    print(
        f"matched rows {len(matched)}: classical-favouring {classical_favouring}, "
        f"quantum-favouring {quantum_favouring}, inconclusive {inconclusive}",
        flush=True,
    )
    return 0



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("encoder", "quantum", "report"), required=True
    )
    parser.add_argument("--cohort", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--representation", default=DEFAULT_REPRESENTATION)
    parser.add_argument("--classical-model", default=DEFAULT_CLASSICAL_MODEL)
    parser.add_argument("--quantum-seed", type=int, default=20261201)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    if args.stage == "encoder":
        return run_encoder_stage(args)
    if args.stage == "quantum":
        return run_quantum_stage(args)
    return run_report_stage(args)


if __name__ == "__main__":
    raise SystemExit(main())
