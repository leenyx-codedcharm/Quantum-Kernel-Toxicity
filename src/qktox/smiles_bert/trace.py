"""Per-molecule white-box processing trace.

The point of this module is that a reader can follow one molecule from its raw
SMILES string to its predicted class without trusting any step. Every
intermediate quantity is recorded: the curated string, the RDKit canonical
form, the token sequence, the token IDs, the attention mask, the shape of the
transformer's hidden state, the pooling operation, the reduced feature values,
the rotation angles, the circuit measurement values, the readout logit, the
probability, the threshold and the final class.

The trace deliberately separates the two arms. The classical arm ends at a
classical model's probability; the quantum arm passes the *same* reduced
features through the circuit. Both traces share the prefix, which is the
visible proof that the two arms differ only after the projection.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .evaluation import FIXED_THRESHOLD
from .model_registry import ModelCandidate
from .tokenizer import smiles_hash, tokenise_smiles, verify_and_canonicalise


def trace_molecule(
    *,
    mol_id: str,
    row_index: int,
    smiles: str,
    candidate: ModelCandidate,
    encoder: Any,
    pooling: str,
    projection: Any,
    classical_run: Any | None = None,
    quantum_config: Any | None = None,
    quantum_result: dict[str, Any] | None = None,
    threshold: float = FIXED_THRESHOLD,
    embedding_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build the complete input-to-output record for one molecule.

    ``embedding_override`` supplies the embedding the trained models actually
    consumed, taken from the verified cache. It is used for every downstream
    step, and the freshly computed embedding is recorded next to it.

    The two are not bit-identical, and the difference is not an error: the
    cached matrix was produced by batched inference, which pads a batch of
    molecules to a common length, while this trace runs one molecule with no
    padding. The transformer's float32 accumulation therefore follows a
    different order. The measured difference is recorded in the trace as
    ``step_08_embedding_max_abs_difference``, and the trace's downstream values
    come from the cached embedding because that is the matrix the reported
    models were fitted on.
    """
    import torch

    canonical, input_smiles, status, reason = verify_and_canonicalise(
        smiles, row_index, mol_id
    )
    tokens, token_ids, attention_mask, truncated = tokenise_smiles(
        input_smiles, encoder.tokenizer, encoder.max_length
    )

    encoded = encoder.tokenizer(
        [input_smiles],
        truncation=True,
        max_length=encoder.max_length,
        padding=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        outputs = encoder.model(**encoded)
    hidden = outputs.last_hidden_state.detach().to("cpu").numpy()
    mask = encoded["attention_mask"].detach().to("cpu").numpy()

    from .pooling import pool_hidden_states

    fresh_embedding = pool_hidden_states(hidden, mask, method=pooling)
    if embedding_override is None:
        embedding = fresh_embedding
        embedding_source = "freshly computed by this trace"
        embedding_difference = 0.0
    else:
        override = np.asarray(embedding_override, dtype=np.float32).reshape(1, -1)
        if override.shape != fresh_embedding.shape:
            raise ValueError(
                f"The cached embedding has shape {override.shape} but the "
                f"freshly computed one has shape {fresh_embedding.shape}"
            )
        embedding = override
        embedding_source = (
            "the verified embedding cache, which is the matrix the reported "
            "models were fitted on"
        )
        embedding_difference = float(np.max(np.abs(override - fresh_embedding)))

    reduced = projection.transform(embedding)
    angles = (
        projection.to_angles(reduced)
        if projection.angle_scale is not None
        else None
    )

    trace: dict[str, Any] = {
        "mol_id": str(mol_id),
        "row_index": int(row_index),
        "step_01_original_smiles": smiles,
        "step_02_canonical_smiles": canonical,
        "step_02_canonicalisation_status": status,
        "step_02_canonicalisation_reason": reason,
        "step_02_input_smiles": input_smiles,
        "step_02_input_smiles_sha256": smiles_hash(input_smiles),
        "step_03_tokens": list(tokens),
        "step_04_token_ids": list(token_ids),
        "step_05_attention_mask": list(attention_mask),
        "step_05_n_real_tokens": int(sum(attention_mask)),
        "step_05_truncated": bool(truncated),
        "step_06_hidden_state_shape": list(hidden.shape),
        "step_06_hidden_state_meaning": (
            "(batch, tokens, hidden_size) - one contextual vector per token"
        ),
        "step_07_pooling_method": pooling,
        "step_07_pooling_meaning": (
            "CLS token hidden state"
            if pooling == "cls"
            else "mean over real tokens only, padding excluded by the mask"
        ),
        "step_08_embedding_dimension": int(embedding.shape[1]),
        "step_08_embedding_first_10": [float(v) for v in embedding[0][:10]],
        "step_08_fresh_embedding_first_10": [
            float(v) for v in fresh_embedding[0][:10]
        ],
        "step_08_embedding_source": embedding_source,
        "step_08_embedding_max_abs_difference": embedding_difference,
        "step_08_embedding_difference_note": (
            "The cached embedding came from batched inference, which pads a "
            "batch to a common length; this trace ran the molecule alone with "
            "no padding. Float32 accumulation order therefore differs. The "
            "downstream values use the cached embedding because that is the "
            "matrix the reported models were fitted on."
        ),
        "step_09_reduced_dimension": int(reduced.shape[1]),
        "step_09_reduced_values": [float(v) for v in reduced[0]],
        "step_09_projection_method": projection.method,
        "step_09_projection_training_fold": projection.training_fold,
        "step_10_quantum_input_angles": (
            None if angles is None else [float(v) for v in angles[0]]
        ),
        "step_10_angle_factor": float(projection.angle_factor_),
        "model_id": candidate.model_id,
        "model_revision": candidate.revision,
        "max_length": int(encoder.max_length),
    }

    if classical_run is not None:
        probability = float(
            classical_run.predict_proba(np.asarray(reduced, dtype=np.float64))[0]
        )
        trace.update(
            {
                "classical_model": classical_run.model_name,
                "classical_feature_regime": classical_run.feature_regime,
                "classical_predicted_probability": probability,
                "classical_threshold": float(threshold),
                "classical_predicted_class": int(probability >= threshold),
            }
        )

    if quantum_config is not None and quantum_result is not None:
        add_quantum_trace(
            trace,
            angles=np.asarray(angles if angles is not None else reduced),
            quantum_config=quantum_config,
            quantum_result=quantum_result,
            threshold=threshold,
        )

    trace["attention_note"] = (
        "No attention weight is used to attribute the prediction to specific "
        "atoms. Attention in a transformer is not a causal explanation, and no "
        "atom-level attribution is claimed by this pipeline."
    )
    return trace


def add_quantum_trace(
    trace: dict[str, Any],
    *,
    angles: np.ndarray,
    quantum_config: Any,
    quantum_result: dict[str, Any],
    threshold: float = FIXED_THRESHOLD,
) -> dict[str, Any]:
    """Append the quantum arm's steps to an existing trace, in place.

    This is separate from :func:`trace_molecule` because it needs PennyLane but
    not torch. The two halves of the pipeline run in two environments - the
    encoder needs torch, the circuit needs PennyLane - so the trace is built in
    two stages by the environment that has each dependency. Nothing about the
    molecule changes between the stages: the second stage reads the rotation
    angles the first stage wrote.
    """
    from qktox.pennylane_vqc import (
        build_circuit,
        build_state_circuit,
        observable_matrix,
        overlap_features,
        _initial_theta,
    )
    from .quantum import build_spec

    spec = build_spec(quantum_config)
    x = np.asarray(angles, dtype=np.float64).reshape(1, -1)
    theta = quantum_result["parameters"]["theta"]
    head = quantum_result["parameters"]["head"]
    bias = float(quantum_result["parameters"]["bias"])

    if quantum_config.readout == "overlap":
        circuit, n_parameters, _, _ = build_state_circuit(spec, x.shape[1])
        reference_theta = _initial_theta(spec, n_parameters)
        reference_features = quantum_result["reference_features"]
        if reference_features is None:
            raise RuntimeError(
                "An overlap-readout result must carry its training reference "
                "features so that the trace uses the same references as the "
                "reported model"
            )
        rows = []
        for row in reference_features:
            prepared = circuit(
                np.asarray(row, dtype=np.float64)[None, :], reference_theta
            )
            rows.append(np.asarray(prepared, dtype=np.complex128).reshape(-1))
        reference_states = np.asarray(rows, dtype=np.complex128)
        measurement = np.asarray(
            overlap_features(circuit, theta, x, reference_states), dtype=np.float64
        )
        measurement_meaning = (
            "squared fidelity |<psi(x)|ref_j>|^2 against each training-only "
            "reference state"
        )
    else:
        circuit, _, _, _ = build_circuit(spec, x.shape[1])
        measurement = np.asarray(
            observable_matrix(circuit, x, theta), dtype=np.float64
        )
        measurement_meaning = (
            "PauliZ expectation values on each qubit and each entangled pair"
        )

    logit = float(np.dot(measurement[0], head) + bias)
    probability = float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))
    trace.update(
        {
            "step_11_circuit_measurement": [float(v) for v in measurement[0]],
            "step_11_measurement_meaning": measurement_meaning,
            "step_12_readout_logit": logit,
            "step_12_readout_weights": [float(v) for v in np.asarray(head)],
            "step_12_readout_bias": bias,
            "step_13_predicted_probability": probability,
            "step_14_applied_threshold": float(threshold),
            "step_15_predicted_class": int(probability >= threshold),
            "quantum_qubits": quantum_config.qubits,
            "quantum_layers": quantum_config.layers,
            "quantum_encoding": quantum_config.encoding,
            "quantum_readout": quantum_config.readout,
            "quantum_projections_per_qubit": quantum_config.projections_per_qubit,
            "quantum_learning_rate": quantum_config.learning_rate,
            "quantum_seed": quantum_config.seed,
        }
    )
    return trace



def explain_trace(trace: dict[str, Any]) -> str:
    """Render a trace as readable English."""
    lines = [
        f"# Processing trace for {trace['mol_id']}",
        "",
        f"1. **Original SMILES** (row {trace['row_index']} of the curated dataset):",
        f"   `{trace['step_01_original_smiles']}`",
        "2. **RDKit validation and canonicalisation**:",
        f"   canonical form `{trace['step_02_canonical_smiles']}`",
        f"   status `{trace['step_02_canonicalisation_status']}`"
        + (
            f" ({trace['step_02_canonicalisation_reason']})"
            if trace["step_02_canonicalisation_reason"]
            else ""
        ),
        f"   the string fed to the tokenizer is the curated one: "
        f"`{trace['step_02_input_smiles']}`",
        f"3. **Tokens** ({trace['step_05_n_real_tokens']} real tokens, "
        f"truncated={trace['step_05_truncated']}):",
        "   `" + " ".join(trace["step_03_tokens"]) + "`",
        "4. **Token IDs**:",
        "   `" + " ".join(str(value) for value in trace["step_04_token_ids"]) + "`",
        "5. **Attention mask**:",
        "   `" + " ".join(str(value) for value in trace["step_05_attention_mask"]) + "`",
        "6. **Transformer hidden states**:",
        f"   shape {tuple(trace['step_06_hidden_state_shape'])} "
        f"({trace['step_06_hidden_state_meaning']})",
        "7. **Pooling**:",
        f"   `{trace['step_07_pooling_method']}` - {trace['step_07_pooling_meaning']}",
        "8. **Molecular embedding**:",
        f"   {trace['step_08_embedding_dimension']} dimensions, first values "
        f"{[round(v, 4) for v in trace['step_08_embedding_first_10']]}",
        "9. **Reduced features** "
        f"({trace['step_09_projection_method']}, fitted on "
        f"`{trace['step_09_projection_training_fold']}`):",
        f"   {trace['step_09_reduced_dimension']} dimensions, values "
        f"{[round(v, 4) for v in trace['step_09_reduced_values']]}",
    ]
    if trace.get("step_10_quantum_input_angles") is not None:
        lines += [
            "10. **Quantum input angles** (radians):",
            f"    {[round(v, 4) for v in trace['step_10_quantum_input_angles']]}",
        ]
    if "classical_predicted_probability" in trace:
        lines += [
            f"**Classical arm** (`{trace['classical_model']}`, "
            f"{trace['classical_feature_regime']} features):",
            f"    probability {trace['classical_predicted_probability']:.4f}, "
            f"threshold {trace['classical_threshold']}, "
            f"predicted class {trace['classical_predicted_class']}",
        ]
    if "step_13_predicted_probability" in trace:
        lines += [
            "11. **Circuit measurement**:",
            f"    {[round(v, 4) for v in trace['step_11_circuit_measurement']]}",
            f"    ({trace['step_11_measurement_meaning']})",
            "12. **Classical readout logit**:",
            f"    {trace['step_12_readout_logit']:.4f}",
            "13. **Predicted probability**:",
            f"    {trace['step_13_predicted_probability']:.4f}",
            "14. **Applied threshold**:",
            f"    {trace['step_14_applied_threshold']}",
            "15. **Final predicted class**:",
            f"    {trace['step_15_predicted_class']}",
        ]
    lines += ["", trace["attention_note"]]
    return "\n".join(lines) + "\n"
