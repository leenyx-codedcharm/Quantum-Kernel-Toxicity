"""The per-molecule white-box trace.

The trace exists so that a reader can follow one molecule from its raw SMILES
string to its predicted class without trusting any step. That only works if the
recorded steps are *consistent with each other* and *consistent with the
artefacts the reported metrics came from*, so the tests here are arithmetic
rather than structural:

* the token sequence, the token IDs and the attention mask have the same
  length, and the hidden-state shape agrees with them;
* the reduced values are the stored reduced matrix's row for that molecule,
  and the rotation angles are that row times one scalar;
* the quantum probability is exactly ``sigmoid(measurement . weights + bias)``,
  and the classical probability is the stored prediction row;
* the final class is the probability compared against the recorded threshold;
* the trace describes a molecule the model was not fitted on.

The trace is built in two stages by two environments, because the encoder needs
torch and the circuit needs PennyLane and neither environment has both. That is
recorded in the artefact and asserted here, because a trace that silently ran
in one environment would not be the trace the pipeline actually produced.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

pytest.importorskip("pennylane")

from qktox.smiles_bert.evaluation import FIXED_THRESHOLD  # noqa: E402
from qktox.smiles_bert.model_registry import MODEL_REGISTRY  # noqa: E402
from qktox.smiles_bert.quantum import QuantumConfig, train_quantum  # noqa: E402
from qktox.smiles_bert.tokenizer import smiles_hash  # noqa: E402
from qktox.smiles_bert.trace import add_quantum_trace, explain_trace  # noqa: E402

OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
FEATURE_DIR = OUTPUT_DIR / "features"

TRACE_PATH = OUTPUT_DIR / "SMILES_BERT_SAMPLE_TRACE.json"

SMALL = QuantumConfig(
    qubits=4, layers=2, epochs=2, patience=2, seed=11, learning_rate=0.1
)


def _trace() -> dict:
    if not TRACE_PATH.is_file():
        pytest.skip("the sample trace has not been generated")
    return json.loads(TRACE_PATH.read_text(encoding="utf-8"))


def _prefix(**overrides) -> dict:
    """The smallest trace prefix ``explain_trace`` can render."""
    record = {
        "mol_id": "herg_karim_000000",
        "row_index": 0,
        "step_01_original_smiles": "CCO",
        "step_02_canonical_smiles": "CCO",
        "step_02_canonicalisation_status": "unchanged",
        "step_02_canonicalisation_reason": "",
        "step_02_input_smiles": "CCO",
        "step_03_tokens": ["<s>", "CC", "O", "</s>"],
        "step_04_token_ids": [0, 319, 51, 2],
        "step_05_attention_mask": [1, 1, 1, 1],
        "step_05_n_real_tokens": 4,
        "step_05_truncated": False,
        "step_06_hidden_state_shape": [1, 4, 768],
        "step_06_hidden_state_meaning": "(batch, tokens, hidden_size)",
        "step_07_pooling_method": "cls",
        "step_07_pooling_meaning": "CLS token hidden state",
        "step_08_embedding_dimension": 768,
        "step_08_embedding_first_10": [0.0] * 10,
        "step_09_reduced_dimension": 4,
        "step_09_reduced_values": [0.1, -0.2, 0.3, -0.4],
        "step_09_projection_method": "pca",
        "step_09_projection_training_fold": "pilot_train",
        "step_10_quantum_input_angles": None,
        "step_10_angle_factor": 1.0,
        "attention_note": "No attention weight is used to attribute the prediction.",
    }
    record.update(overrides)
    return record


# ---------------------------------------------------------------------------
# the recorded steps agree with each other
# ---------------------------------------------------------------------------


def test_the_token_sequence_the_ids_and_the_mask_have_one_length():
    trace = _trace()
    n = trace["step_05_n_real_tokens"]
    assert len(trace["step_03_tokens"]) == n
    assert len(trace["step_04_token_ids"]) == n
    assert len(trace["step_05_attention_mask"]) == n
    # The trace ran one molecule with no padding, so every position is real.
    assert sum(trace["step_05_attention_mask"]) == n
    assert set(trace["step_05_attention_mask"]) == {1}


def test_the_hidden_state_shape_agrees_with_the_token_count():
    trace = _trace()
    batch, tokens, hidden = trace["step_06_hidden_state_shape"]
    assert batch == 1
    assert tokens == trace["step_05_n_real_tokens"]
    # One contextual vector per token, and the hidden size is the encoder's.
    assert hidden == MODEL_REGISTRY["chemberta_100m"].hidden_size
    assert trace["step_08_embedding_dimension"] == hidden


def test_the_input_hash_is_the_hash_of_the_recorded_input():
    trace = _trace()
    assert trace["step_02_input_smiles_sha256"] == smiles_hash(
        trace["step_02_input_smiles"]
    )


def test_the_model_input_is_the_curated_string_not_the_rdkit_form():
    """The curated string is what the tokenizer received, so the cached
    embeddings stay tied to the frozen dataset even when RDKit would write a
    different canonical form."""
    trace = _trace()
    assert trace["step_02_input_smiles"] == trace["step_01_original_smiles"]
    assert trace["step_02_canonicalisation_status"] in ("unchanged", "reordered")
    if trace["step_02_canonicalisation_status"] == "reordered":
        assert trace["step_02_canonical_smiles"] != trace["step_02_input_smiles"]
        assert trace["step_02_canonicalisation_reason"] == (
            "rdkit_canonical_form_differs"
        )


def test_the_model_and_revision_are_the_recorded_frozen_ones():
    trace = _trace()
    candidate = MODEL_REGISTRY["chemberta_100m"]
    assert trace["model_id"] == candidate.model_id
    assert trace["model_revision"] == candidate.revision
    assert trace["max_length"] == 510


def test_the_projection_was_fitted_on_the_training_fold():
    trace = _trace()
    assert trace["step_09_projection_training_fold"] == "pilot_train"
    assert trace["projection_fitted_on"] == "pilot_train"


def test_the_angles_are_the_reduced_values_times_one_scalar():
    trace = _trace()
    reduced = np.asarray(trace["step_09_reduced_values"], dtype=np.float64)
    angles = np.asarray(trace["step_10_quantum_input_angles"], dtype=np.float64)
    factor = float(trace["step_10_angle_factor"])
    assert reduced.shape == angles.shape == (trace["step_09_reduced_dimension"],)
    assert factor > 0
    np.testing.assert_allclose(angles, reduced * factor, rtol=0, atol=1e-12)


def test_the_quantum_probability_is_the_sigmoid_of_the_recorded_readout():
    """The final number must be reproducible from the steps above it, or the
    trace is a narrative rather than a record."""
    trace = _trace()
    measurement = np.asarray(trace["step_11_circuit_measurement"], dtype=np.float64)
    weights = np.asarray(trace["step_12_readout_weights"], dtype=np.float64)
    bias = float(trace["step_12_readout_bias"])
    assert measurement.shape == weights.shape

    logit = float(np.dot(measurement, weights) + bias)
    assert logit == pytest.approx(trace["step_12_readout_logit"], abs=1e-12)
    probability = float(1.0 / (1.0 + np.exp(-logit)))
    assert probability == pytest.approx(
        trace["step_13_predicted_probability"], abs=1e-12
    )
    # The trace also recorded a circuit-level reproduction; it must agree.
    assert trace["quantum_probability_reproduced_from_circuit"] == pytest.approx(
        probability, abs=1e-12
    )
    assert trace["quantum_probability_matches_trace"] is True


def test_the_overlap_measurement_is_a_set_of_fidelities():
    """The overlap readout returns squared fidelities, so every entry is in
    ``[0, 1]`` and the vector length is the number of reference states."""
    trace = _trace()
    measurement = np.asarray(trace["step_11_circuit_measurement"], dtype=np.float64)
    assert trace["quantum_readout"] == "overlap"
    assert measurement.min() >= 0.0
    assert measurement.max() <= 1.0
    assert len(measurement) == len(trace["step_12_readout_weights"])
    assert "fidelity" in trace["step_11_measurement_meaning"]


def test_both_arms_apply_the_same_fixed_threshold():
    trace = _trace()
    assert trace["classical_threshold"] == FIXED_THRESHOLD
    assert trace["step_14_applied_threshold"] == FIXED_THRESHOLD


def test_the_predicted_class_is_the_probability_against_the_threshold():
    trace = _trace()
    assert trace["classical_predicted_class"] == int(
        trace["classical_predicted_probability"] >= trace["classical_threshold"]
    )
    assert trace["step_15_predicted_class"] == int(
        trace["step_13_predicted_probability"] >= trace["step_14_applied_threshold"]
    )


def test_no_atom_level_attribution_is_claimed():
    """Attention in a transformer is not a causal explanation, and the trace
    must not present it as one."""
    trace = _trace()
    note = trace["attention_note"]
    assert "No attention weight" in note
    assert "not a causal explanation" in note


# ---------------------------------------------------------------------------
# the trace agrees with the artefacts the reported metrics came from
# ---------------------------------------------------------------------------


def test_the_reduced_values_are_the_stored_matrix_row_for_that_molecule():
    trace = _trace()
    path = FEATURE_DIR / "pilot_pca_4d.npz"
    if not path.is_file():
        pytest.skip("the pca_4d matrix has not been generated")
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["validation_mol_id"].astype(str)
        matches = np.flatnonzero(ids == trace["mol_id"])
        assert len(matches) == 1, "the traced molecule must be a validation molecule"
        stored = archive["validation"][int(matches[0])]
        stored_angles = archive["validation_angles"][int(matches[0])]

    reduced = np.asarray(trace["step_09_reduced_values"], dtype=np.float64)
    angles = np.asarray(trace["step_10_quantum_input_angles"], dtype=np.float64)
    assert float(np.max(np.abs(stored - reduced))) == pytest.approx(0.0, abs=1e-12)
    assert float(np.max(np.abs(stored_angles - angles))) == pytest.approx(
        0.0, abs=1e-12
    )
    assert trace["reduced_values_match_stored_matrix"] is True
    assert trace["angles_match_stored_matrix"] is True


def test_the_quantum_probability_is_the_stored_prediction_row():
    trace = _trace()
    path = PREDICTION_DIR / "quantum_validation_predictions.csv"
    if not path.is_file():
        pytest.skip("the quantum validation predictions have not been generated")
    frame = pd.read_csv(path)
    subset = frame[
        (frame["mol_id"] == trace["mol_id"])
        & (frame["representation"] == trace["representation"])
        & (frame["seed"] == trace["quantum_seed"])
    ]
    assert len(subset) == 1
    assert float(subset["p_pred"].iloc[0]) == pytest.approx(
        trace["step_13_predicted_probability"], abs=1e-12
    )
    assert int(subset["y_true"].iloc[0]) == trace["true_label"]


def test_the_classical_probability_is_the_stored_prediction_row():
    trace = _trace()
    path = PREDICTION_DIR / "classical_validation_predictions.csv"
    if not path.is_file():
        pytest.skip("the classical validation predictions have not been generated")
    frame = pd.read_csv(path)
    subset = frame[
        (frame["mol_id"] == trace["mol_id"])
        & (frame["representation"] == trace["representation"])
        & (frame["model"] == trace["classical_model"])
    ]
    assert len(subset) == 1
    assert float(subset["p_pred"].iloc[0]) == pytest.approx(
        trace["classical_predicted_probability"], abs=1e-12
    )


def test_the_traced_molecule_was_never_a_training_molecule():
    """The trace shows a prediction for a molecule the model was not fitted on.
    A training molecule would make the probability a training score rather than
    a prediction."""
    trace = _trace()
    path = PREDICTION_DIR / "classical_oof_predictions.csv"
    if not path.is_file():
        pytest.skip("the classical out-of-fold predictions have not been generated")
    oof = pd.read_csv(path)
    assert trace["mol_id"] not in set(oof["mol_id"])
    assert trace["partition"] == "validation"
    note = trace["true_label_note"]
    assert "never used to build this prediction" in note


def test_the_embedding_difference_is_recorded_rather_than_hidden():
    """The trace computes a fresh single-molecule embedding and uses the cached
    one. The two differ because the cache was built with batched inference, and
    that difference must be recorded rather than smoothed over."""
    trace = _trace()
    difference = trace["step_08_embedding_max_abs_difference"]
    assert difference >= 0.0
    assert trace["fresh_vs_cached_embedding_max_abs_difference"] == difference
    assert "batched inference" in trace["step_08_embedding_difference_note"]
    assert "embedding cache" in trace["step_08_embedding_source"]
    assert "reported models were fitted on" in trace["step_08_embedding_source"]
    # The difference is a float32 accumulation-order effect, not a different
    # model: it must stay far below any embedding magnitude.
    assert difference < 1e-3


def test_the_two_stage_build_is_recorded_with_its_two_environments():
    """The encoder stage needs torch and the circuit stage needs PennyLane, and
    neither environment has both. A trace that claimed one environment ran both
    would not be the trace this pipeline produced."""
    trace = _trace()
    assert trace["stages_completed"] == ["encoder", "quantum"]
    encoder_env = trace["encoder_stage_environment"]
    quantum_env = trace["quantum_stage_environment"]
    assert encoder_env["torch"] is True
    assert encoder_env["transformers"] is True
    assert encoder_env["pennylane"] is False
    assert quantum_env["pennylane"] is True
    assert quantum_env["torch"] is False
    assert quantum_env["transformers"] is False


def test_the_trace_never_touched_the_test_partition():
    trace = _trace()
    assert trace["test_partition_loaded"] is False


def test_the_trace_does_not_claim_to_be_a_performance_measurement():
    trace = _trace()
    assert "must not be read as a performance measurement" in (
        trace["quantum_reported_note"]
    )
    assert "identical seed and configuration" in trace["quantum_retrained_on"]


# ---------------------------------------------------------------------------
# the rendering and the quantum stage
# ---------------------------------------------------------------------------


def test_explain_trace_renders_every_step_it_was_given():
    text = explain_trace(_prefix())
    assert text.startswith("# Processing trace for herg_karim_000000")
    for marker in (
        "1. **Original SMILES**",
        "2. **RDKit validation and canonicalisation**",
        "3. **Tokens**",
        "4. **Token IDs**",
        "5. **Attention mask**",
        "6. **Transformer hidden states**",
        "7. **Pooling**",
        "8. **Molecular embedding**",
        "9. **Reduced features**",
    ):
        assert marker in text, marker
    # No quantum angles were recorded, so step 10 must not be rendered.
    assert "10. **Quantum input angles**" not in text
    # No arms were supplied, so neither arm's summary appears.
    assert "**Classical arm**" not in text
    assert "11. **Circuit measurement**" not in text
    assert text.rstrip().endswith(_prefix()["attention_note"])


def test_explain_trace_renders_the_quantum_arm_when_it_was_traced():
    text = explain_trace(
        _prefix(
            step_10_quantum_input_angles=[0.1, -0.2, 0.3, -0.4],
            step_11_circuit_measurement=[0.2, 0.3],
            step_11_measurement_meaning="squared fidelity",
            step_12_readout_logit=-0.5,
            step_13_predicted_probability=0.3775,
            step_14_applied_threshold=0.5,
            step_15_predicted_class=0,
        )
    )
    assert "10. **Quantum input angles**" in text
    assert "11. **Circuit measurement**" in text
    assert "12. **Classical readout logit**" in text
    assert "13. **Predicted probability**" in text
    assert "14. **Applied threshold**" in text
    assert "15. **Final predicted class**" in text


def test_explain_trace_names_the_canonicalisation_reason_when_there_is_one():
    text = explain_trace(
        _prefix(
            step_02_canonical_smiles="CCO",
            step_02_input_smiles="OCC",
            step_02_canonicalisation_status="reordered",
            step_02_canonicalisation_reason="rdkit_canonical_form_differs",
        )
    )
    assert "rdkit_canonical_form_differs" in text
    # The string fed to the tokenizer is the curated one, not the canonical one.
    assert "`OCC`" in text


def test_the_quantum_stage_writes_the_steps_the_readout_requires():
    """The second stage reads the angles the first stage wrote and appends the
    circuit steps, so nothing about the molecule changes between the stages."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(24, 4)) * 0.3
    y = rng.integers(0, 2, size=24).astype(np.float64)
    result = train_quantum(SMALL, x, y)

    trace = add_quantum_trace(
        _prefix(),
        angles=x[:1],
        quantum_config=SMALL,
        quantum_result=result,
        threshold=FIXED_THRESHOLD,
    )
    for key in (
        "step_11_circuit_measurement",
        "step_11_measurement_meaning",
        "step_12_readout_logit",
        "step_12_readout_weights",
        "step_12_readout_bias",
        "step_13_predicted_probability",
        "step_14_applied_threshold",
        "step_15_predicted_class",
    ):
        assert key in trace, key

    measurement = np.asarray(trace["step_11_circuit_measurement"])
    weights = np.asarray(trace["step_12_readout_weights"])
    assert measurement.shape == weights.shape
    logit = float(np.dot(measurement, weights) + trace["step_12_readout_bias"])
    assert logit == pytest.approx(trace["step_12_readout_logit"], abs=1e-12)
    assert trace["step_13_predicted_probability"] == pytest.approx(
        float(1.0 / (1.0 + np.exp(-logit))), abs=1e-12
    )
    assert trace["step_14_applied_threshold"] == FIXED_THRESHOLD
    assert trace["step_15_predicted_class"] == int(
        trace["step_13_predicted_probability"] >= FIXED_THRESHOLD
    )
    # The configuration is recorded alongside the numbers, so a trace cannot be
    # read as belonging to a different circuit.
    assert trace["quantum_qubits"] == SMALL.qubits
    assert trace["quantum_layers"] == SMALL.layers
    assert trace["quantum_encoding"] == SMALL.encoding
    assert trace["quantum_readout"] == SMALL.readout
    assert trace["quantum_projections_per_qubit"] == SMALL.projections_per_qubit
    assert trace["quantum_seed"] == SMALL.seed


def test_the_quantum_stage_is_deterministic():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(24, 4)) * 0.3
    y = rng.integers(0, 2, size=24).astype(np.float64)
    result = train_quantum(SMALL, x, y)

    first = add_quantum_trace(
        _prefix(), angles=x[:1], quantum_config=SMALL, quantum_result=result
    )
    second = add_quantum_trace(
        _prefix(), angles=x[:1], quantum_config=SMALL, quantum_result=result
    )
    np.testing.assert_allclose(
        first["step_11_circuit_measurement"],
        second["step_11_circuit_measurement"],
        rtol=0,
        atol=0,
    )
    assert first["step_13_predicted_probability"] == (
        second["step_13_predicted_probability"]
    )


def test_the_quantum_stage_refuses_a_result_without_its_references():
    """An overlap readout without its training reference features would have to
    re-select them, which would silently pick different molecules than the
    reported model used."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(24, 4)) * 0.3
    y = rng.integers(0, 2, size=24).astype(np.float64)
    result = train_quantum(SMALL, x, y)
    broken = dict(result)
    broken["reference_features"] = None

    with pytest.raises(RuntimeError, match="must carry its training reference"):
        add_quantum_trace(
            _prefix(), angles=x[:1], quantum_config=SMALL, quantum_result=broken
        )


def test_a_sigmoid_trace_reads_pauli_expectations_instead():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(24, 4)) * 0.3
    y = rng.integers(0, 2, size=24).astype(np.float64)
    config = QuantumConfig(
        qubits=4, layers=2, epochs=2, patience=2, seed=11, readout="sigmoid"
    )
    result = train_quantum(config, x, y)

    trace = add_quantum_trace(
        _prefix(), angles=x[:1], quantum_config=config, quantum_result=result
    )
    assert "PauliZ" in trace["step_11_measurement_meaning"]
    measurement = np.asarray(trace["step_11_circuit_measurement"])
    # PauliZ expectation values lie in [-1, 1], unlike fidelities in [0, 1].
    assert measurement.min() >= -1.0
    assert measurement.max() <= 1.0
    assert trace["quantum_readout"] == "sigmoid"
