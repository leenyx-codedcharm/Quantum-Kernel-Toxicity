import importlib.util
from pathlib import Path

import numpy as np
import yaml
import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_SPEC = importlib.util.spec_from_file_location(
    "qere_herg_test_module",
    ROOT / "src" / "qktox" / "qere_herg.py",
)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
qere = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(qere)


def test_selected_label_reader_does_not_parse_unselected_values(tmp_path):
    source = tmp_path / "labels.csv"
    source.write_text(
        "smiles,label\n"
        "training-a,0\n"
        "held-out-a,not-a-label\n"
        "training-b,1\n"
        "held-out-b,also-not-a-label\n",
        encoding="utf-8",
    )

    assert qere.read_selected_labels(source, [0, 2]).tolist() == [0, 1]


def test_row_index_parser_rejects_wrong_dataset_or_identity():
    assert qere.row_index_from_molecule_id("herg_karim_001234", "herg_karim") == 1234
    with pytest.raises(ValueError):
        qere.row_index_from_molecule_id("herg_karim_1234", "herg_karim")
    with pytest.raises(ValueError):
        qere.row_index_from_molecule_id("dili_001234", "herg_karim")


def test_locked_pilot_loader_preserves_train_validation_id_alignment():
    config = yaml.safe_load(
        (ROOT / "experiments" / "qere_herg" / "configs" / "qere_herg.yaml").read_text(
            encoding="utf-8"
        )
    )
    inputs = qere.load_locked_pilot_inputs(ROOT, config)
    train = inputs["partitions"]["train"]
    validation = inputs["partitions"]["val"]

    assert len(train["mol_id"]) == len(train["y"]) == 64
    assert len(validation["mol_id"]) == len(validation["y"]) == 128
    assert not set(train["mol_id"]) & set(validation["mol_id"])
    assert all(
        qere.row_index_from_molecule_id(molecule_id, "herg_karim") == row_index
        for molecule_id, row_index in zip(train["mol_id"], train["row_index"])
    )
    assert inputs["test_labels_loaded"] is False
    assert inputs["test_feature_values_used_for_fit_or_evaluation"] is False
    assert inputs["all_row_cached_feature_arrays_opened_for_alignment"] is True


@pytest.mark.parametrize("method", ["pca", "anova"])
def test_projection_transform_is_fit_on_training_rows_only(method):
    rng = np.random.default_rng(42)
    train = rng.normal(size=(30, 12))
    labels = np.tile([0, 1], 15)
    validation = rng.normal(size=(9, 12))

    x_train, x_val, details = qere.fit_train_only_projection(
        train,
        validation,
        labels,
        n_components=4,
        method=method,
    )
    altered_val_train, altered_val_output, altered_details = (
        qere.fit_train_only_projection(
            train,
            validation + 10000.0,
            labels,
            n_components=4,
            method=method,
        )
    )

    assert x_train.shape == altered_val_train.shape == (30, 4)
    assert x_val.shape == altered_val_output.shape == (9, 4)
    np.testing.assert_allclose(x_train, altered_val_train)
    assert details == altered_details
    assert details["fit_partition"] == "train"
    assert details["fit_rows"] == 30


def test_fidelity_kernel_is_symmetric_psd_with_unit_diagonal():
    states = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    states[2] /= np.linalg.norm(states[2])

    kernel = qere.fidelity_kernel_from_states(states, states)

    np.testing.assert_allclose(kernel, kernel.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(kernel), np.ones(3), atol=1e-12)
    assert np.linalg.eigvalsh(kernel).min() >= -1e-12


def test_kernel_resource_estimate_matches_matrix_shapes():
    values = qere.estimate_kernel_resources(64, 128, 4)
    assert values["training_gram_bytes"] == 64 * 64 * 8
    assert values["validation_cross_bytes"] == 128 * 64 * 8
    assert values["train_and_validation_statevector_bytes"] == 192 * 16 * 16


def test_pennylane_default_qubit_circuit_and_gradients():
    qml = pytest.importorskip("pennylane")
    from pennylane import numpy as pnp

    for wires in (4, 8):
        circuit = qere.build_vqc_qnode(wires, n_layers=2, reupload=True)
        inputs = pnp.array(np.random.default_rng(42).normal(size=(3, wires)))
        theta = pnp.array(np.zeros((2, wires, 3)), requires_grad=True)
        output = circuit(inputs, theta)
        stacked = pnp.stack(output, axis=-1)
        gradient = qml.grad(lambda value: pnp.sum(circuit(inputs, value)[0]))(theta)
        assert stacked.shape == (3, 2 * wires - 1)
        assert gradient.shape == theta.shape
        assert np.isfinite(np.asarray(stacked)).all()
        assert np.isfinite(np.asarray(gradient)).all()


def test_pennylane_fidelity_state_map_is_normalized():
    pytest.importorskip("pennylane")
    state_map = qere.build_fidelity_state_qnode(4, repetitions=2)
    state = np.asarray(state_map(np.zeros(4)), dtype=np.complex128)
    assert state.shape == (16,)
    assert np.isclose(np.vdot(state, state).real, 1.0)
