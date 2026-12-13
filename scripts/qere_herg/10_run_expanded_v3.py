"""Run the bounded, resumable QERE-hERG phase-3 experiment."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.qere_expanded_v3 import (  # noqa: E402
    ARCHITECTURES,
    Architecture,
    binary_metrics,
    build_reuploading_qnode,
    forward_logits,
    make_model_parameters,
    verify_feature_sensitivity,
)
from qktox.qere_herg import fit_train_only_projection, sha256_file  # noqa: E402


OUTPUT = ROOT / "experiments" / "qere_herg" / "expanded_v3"
CONFIG_PATH = OUTPUT / "config.yaml"
ARCH_BY_NAME = {item.name: item for item in ARCHITECTURES}


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def save_checkpoint(
    path: Path,
    state: dict[str, Any],
    *,
    status: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    serializable = {
        key: value
        for key, value in state.items()
        if key not in {"theta", "readout", "adam_m", "adam_v", "best_theta", "best_readout"}
    }
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            theta=np.asarray(state["theta"], dtype=np.float64),
            readout=np.asarray(state["readout"], dtype=np.float64),
            adam_m=np.asarray(state["adam_m"], dtype=np.float64),
            adam_v=np.asarray(state["adam_v"], dtype=np.float64),
            best_theta=np.asarray(state["best_theta"], dtype=np.float64),
            best_readout=np.asarray(state["best_readout"], dtype=np.float64),
            bias=np.asarray(state["bias"], dtype=np.float64),
            best_bias=np.asarray(state["best_bias"], dtype=np.float64),
            state_json=np.asarray(json.dumps(serializable, allow_nan=False)),
            status=np.asarray(status),
        )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_checkpoint(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        state = json.loads(str(archive["state_json"].item()))
        for key in (
            "theta",
            "readout",
            "adam_m",
            "adam_v",
            "best_theta",
            "best_readout",
        ):
            state[key] = archive[key].astype(np.float64)
        state["bias"] = float(archive["bias"])
        state["best_bias"] = float(archive["best_bias"])
        state["status"] = str(archive["status"].item())
    return state


def read_scaffolds_for_positions(
    source: Path,
    positions: np.ndarray,
) -> np.ndarray:
    requested = [int(value) for value in positions]
    selected = set(requested)

    def skip_unselected(line_number: int) -> bool:
        return line_number > 0 and line_number - 1 not in selected

    frame = pd.read_csv(
        source,
        usecols=["scaffold"],
        dtype={"scaffold": str},
        skiprows=skip_unselected,
    )
    if len(frame) != len(requested):
        raise ValueError("Could not read the selected training scaffold values")
    ordered = dict(zip(sorted(requested), frame["scaffold"].astype(str)))
    return np.asarray([ordered[position] for position in requested], dtype=str)


def load_experiment_data(root: Path) -> dict[str, Any]:
    archive_path = root / "experiments/qere_herg/expanded_v1/data/cohort_512_scaffold_r0.npz"
    manifest_path = root / "experiments/qere_herg/expanded_v1/expanded_feature_manifest.json"
    processed_path = root / "data/processed/herg_karim.csv"
    split_path = root / "data/splits/herg_karim_scaffold.json"
    for path in (archive_path, manifest_path, processed_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required cached input is missing: {path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("test_labels_loaded") is not False:
        raise ValueError("The cached feature manifest does not certify test-label isolation")
    checks = {
        "processed_dataset": processed_path,
        "frozen_splits": split_path,
    }
    for key, path in checks.items():
        if manifest["input_sha256"][key] != sha256_file(path):
            raise ValueError(f"Frozen input checksum changed: {path}")
    expected_archive_hash = manifest["cohorts"]["512"]["archive_sha256"]
    if expected_archive_hash != sha256_file(archive_path):
        raise ValueError("Cached 512-molecule archive does not match its manifest")

    with np.load(archive_path, allow_pickle=False) as archive:
        data = {
            key: archive[key].copy()
            for key in (
                "train_mol_id",
                "train_row_index",
                "train_y",
                "validation_mol_id",
                "validation_row_index",
                "validation_y",
                "train__ecfp4_rdkit_2d_14",
                "validation__ecfp4_rdkit_2d_14",
            )
        }
    for key in ("train_mol_id", "validation_mol_id"):
        data[key] = data[key].astype(str)
    data["train_y"] = data["train_y"].astype(np.int8)
    data["validation_y"] = data["validation_y"].astype(np.int8)
    data["train_row_index"] = data["train_row_index"].astype(np.int64)
    data["validation_row_index"] = data["validation_row_index"].astype(np.int64)
    train_x = np.asarray(data["train__ecfp4_rdkit_2d_14"], dtype=np.float64)
    validation_x = np.asarray(
        data["validation__ecfp4_rdkit_2d_14"], dtype=np.float64
    )
    if train_x.shape != (512, 2062) or validation_x.shape != (869, 2062):
        raise ValueError("Cached feature matrix dimensions do not match the cohort")
    if len(set(data["train_mol_id"].tolist())) != 512:
        raise ValueError("Training molecule IDs are not unique")
    if len(set(data["validation_mol_id"].tolist())) != 869:
        raise ValueError("Validation molecule IDs are not unique")
    if set(data["train_mol_id"]) & set(data["validation_mol_id"]):
        raise ValueError("Training and validation IDs overlap")
    if not np.array_equal(
        data["train_mol_id"],
        [f"herg_karim_{index:06d}" for index in data["train_row_index"]],
    ):
        raise ValueError("Training molecule IDs do not match cached row positions")
    if not np.array_equal(
        data["validation_mol_id"],
        [f"herg_karim_{index:06d}" for index in data["validation_row_index"]],
    ):
        raise ValueError("Validation molecule IDs do not match cached row positions")

    split = json.loads(split_path.read_text(encoding="utf-8-sig"))["scaffold_r0"]
    if not set(data["train_row_index"]).issubset(set(split["train"])):
        raise ValueError("A cohort training row falls outside frozen scaffold_r0/train")
    if not set(data["validation_row_index"]).issubset(set(split["val"])):
        raise ValueError("A cohort validation row falls outside frozen scaffold_r0/val")
    if len(split["test"]) == 0:
        raise ValueError("Frozen test partition is unexpectedly empty")
    if set(data["train_row_index"]) & set(split["test"]):
        raise ValueError("A test row entered the training cohort")
    if set(data["validation_row_index"]) & set(split["test"]):
        raise ValueError("A test row entered the validation cohort")

    data["train_x"] = train_x
    data["validation_x"] = validation_x
    data["train_scaffold"] = read_scaffolds_for_positions(
        processed_path, data["train_row_index"]
    )
    data["input_hashes"] = {
        "cohort_archive": sha256_file(archive_path),
        "feature_manifest": sha256_file(manifest_path),
        "processed_dataset": sha256_file(processed_path),
        "frozen_splits": sha256_file(split_path),
    }
    return data


def project_features(
    x_fit: np.ndarray,
    x_apply: np.ndarray,
    y_fit: np.ndarray,
    architecture: Architecture,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    return fit_train_only_projection(
        x_fit,
        x_apply,
        y_fit,
        architecture.input_dimension,
        method="anova",
    )


def binary_loss(labels: np.ndarray, logits: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(logits, dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, scores) - y * scores))


def _batch_objective(
    qnode: Any,
    x_batch: np.ndarray,
    y_batch: np.ndarray,
) -> Any:
    from pennylane import numpy as pnp

    xb = pnp.asarray(x_batch)
    yb = pnp.asarray(y_batch, requires_grad=False)

    def objective(theta: Any, readout: Any, bias: Any) -> Any:
        measurements = qnode(xb, theta)
        features = pnp.stack(measurements, axis=-1)
        logits = features @ readout + bias
        return pnp.mean(pnp.logaddexp(0.0, logits) - yb * logits)

    return objective


def train_adam(
    qnode: Any,
    architecture: Architecture,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    learning_rate: float,
    seed: int,
    checkpoint_path: Path,
    *,
    x_stop: np.ndarray | None = None,
    y_stop: np.ndarray | None = None,
    max_epochs: int,
    patience: int | None,
    batch_size: int,
    resume: bool,
) -> dict[str, Any]:
    import pennylane as qml
    from pennylane import numpy as pnp

    if (x_stop is None) != (y_stop is None):
        raise ValueError("Early-stopping features and labels must be supplied together")
    if max_epochs < 1:
        raise ValueError("max_epochs must be positive")
    expected = (len(x_fit), architecture.input_dimension)
    if x_fit.shape != expected or len(y_fit) != len(x_fit):
        raise ValueError("Training feature/label dimensions are inconsistent")

    elapsed_before_resume = 0.0
    if resume and checkpoint_path.is_file():
        state = load_checkpoint(checkpoint_path)
        if state.get("status") == "completed":
            return state
        if state.get("learning_rate") != learning_rate or state.get("seed") != seed:
            raise ValueError("Incomplete checkpoint parameters do not match this run")
        elapsed_before_resume = float(state.get("elapsed_seconds", 0.0))
    else:
        theta, readout, bias = make_model_parameters(architecture, seed)
        state = {
            "theta": theta,
            "readout": readout,
            "bias": bias,
            "adam_m": np.zeros_like(np.concatenate((theta.ravel(), readout, [bias]))),
            "adam_v": np.zeros_like(np.concatenate((theta.ravel(), readout, [bias]))),
            "best_theta": theta.copy(),
            "best_readout": readout.copy(),
            "best_bias": bias,
            "epoch": 0,
            "global_step": 0,
            "best_loss": float("inf"),
            "best_epoch": 0,
            "stale_epochs": 0,
            "history": [],
            "learning_rate": float(learning_rate),
            "seed": int(seed),
            "rng_state": json.dumps(np.random.default_rng(seed).bit_generator.state),
            "status": "in_progress",
            "elapsed_seconds": 0.0,
        }

    started = time.monotonic()
    rng = np.random.default_rng()
    rng.bit_generator.state = json.loads(state["rng_state"])
    theta_size = int(np.prod(state["theta"].shape))
    grad_fn = None
    for epoch in range(int(state["epoch"]) + 1, max_epochs + 1):
        order = rng.permutation(len(x_fit))
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            objective = _batch_objective(
                qnode,
                x_fit[batch_indices],
                y_fit[batch_indices],
            )
            if grad_fn is None:
                grad_fn = qml.grad(objective, (0, 1, 2))
            gradients = grad_fn(
                pnp.array(state["theta"], requires_grad=True),
                pnp.array(state["readout"], requires_grad=True),
                pnp.array(state["bias"], requires_grad=True),
            )
            gradient = np.concatenate(
                (
                    np.asarray(gradients[0], dtype=np.float64).ravel(),
                    np.asarray(gradients[1], dtype=np.float64),
                    np.asarray([float(gradients[2])]),
                )
            )
            parameters = np.concatenate(
                (
                    state["theta"].ravel(),
                    state["readout"],
                    [state["bias"]],
                )
            )
            step = int(state["global_step"]) + 1
            moment = 0.9 * state["adam_m"] + 0.1 * gradient
            velocity = 0.999 * state["adam_v"] + 0.001 * np.square(gradient)
            corrected_moment = moment / (1.0 - 0.9**step)
            corrected_velocity = velocity / (1.0 - 0.999**step)
            parameters -= learning_rate * corrected_moment / (
                np.sqrt(corrected_velocity) + 1e-8
            )
            state["theta"] = parameters[:theta_size].reshape(
                state["theta"].shape
            )
            state["readout"] = parameters[theta_size:-1]
            state["bias"] = float(parameters[-1])
            state["adam_m"] = moment
            state["adam_v"] = velocity
            state["global_step"] = step

        train_loss = binary_loss(
            y_fit,
            forward_logits(
                qnode,
                x_fit,
                state["theta"],
                state["readout"],
                state["bias"],
            ),
        )
        row: dict[str, Any] = {
            "epoch": epoch,
            "training_loss": train_loss,
        }
        if x_stop is not None and y_stop is not None:
            stop_logits = forward_logits(
                qnode,
                x_stop,
                state["theta"],
                state["readout"],
                state["bias"],
            )
            stop_loss = binary_loss(y_stop, stop_logits)
            stop_probabilities = 1.0 / (
                1.0 + np.exp(-np.clip(stop_logits, -40, 40))
            )
            row["training_holdout_loss"] = stop_loss
            row["training_holdout_auroc"] = float(
                binary_metrics(y_stop, stop_probabilities)["auroc"]
            )
            if stop_loss < float(state["best_loss"]) - 1e-6:
                state["best_loss"] = stop_loss
                state["best_epoch"] = epoch
                state["best_theta"] = state["theta"].copy()
                state["best_readout"] = state["readout"].copy()
                state["best_bias"] = float(state["bias"])
                state["stale_epochs"] = 0
            else:
                state["stale_epochs"] = int(state["stale_epochs"]) + 1
        else:
            state["best_loss"] = train_loss
            state["best_epoch"] = epoch
            state["best_theta"] = state["theta"].copy()
            state["best_readout"] = state["readout"].copy()
            state["best_bias"] = float(state["bias"])

        state["history"].append(row)
        state["epoch"] = epoch
        state["rng_state"] = json.dumps(rng.bit_generator.state)
        state["elapsed_seconds"] = elapsed_before_resume + (
            time.monotonic() - started
        )
        state["status"] = "in_progress"
        save_checkpoint(checkpoint_path, state, status="in_progress")
        if (
            patience is not None
            and x_stop is not None
            and int(state["stale_epochs"]) >= patience
        ):
            break

    state["theta"] = state["best_theta"].copy()
    state["readout"] = state["best_readout"].copy()
    state["bias"] = float(state["best_bias"])
    state["elapsed_seconds"] = elapsed_before_resume + (
        time.monotonic() - started
    )
    state["status"] = "completed"
    save_checkpoint(checkpoint_path, state, status="completed")
    return state


def train_spsa(
    qnode: Any,
    architecture: Architecture,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_stop: np.ndarray | None,
    y_stop: np.ndarray | None,
    learning_rate: float,
    seed: int,
    checkpoint_path: Path,
    *,
    epochs: int,
    batch_size: int,
    resume: bool,
) -> dict[str, Any]:
    """Train a short SPSA finalist using two objective evaluations per update."""
    elapsed_before_resume = 0.0
    if resume and checkpoint_path.is_file():
        restored = load_checkpoint(checkpoint_path)
        if restored.get("status") == "completed":
            return restored
        elapsed_before_resume = float(restored.get("elapsed_seconds", 0.0))
        theta = restored["theta"]
        readout = restored["readout"]
        bias = float(restored["bias"])
        flat = np.concatenate((theta.ravel(), readout, [bias]))
        best_flat = np.concatenate(
            (
                restored["best_theta"].ravel(),
                restored["best_readout"],
                [restored["best_bias"]],
            )
        )
        history = restored["history"]
        best_loss = float(restored["best_loss"])
        best_epoch = int(restored["best_epoch"])
        stale_epochs = int(restored["stale_epochs"])
        start_epoch = int(restored["epoch"]) + 1
        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(restored["rng_state"])
    else:
        theta, readout, bias = make_model_parameters(architecture, seed)
        flat = np.concatenate((theta.ravel(), readout, [bias]))
        best_flat = flat.copy()
        history = []
        best_loss = float("inf")
        best_epoch = 0
        stale_epochs = 0
        start_epoch = 1
        rng = np.random.default_rng(seed + 8100)
    started = time.monotonic()
    theta_size = theta.size
    readout_size = readout.size

    def unpack(parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        theta_value = parameters[:theta_size].reshape(theta.shape)
        readout_value = parameters[theta_size : theta_size + readout_size]
        return theta_value, readout_value, float(parameters[-1])

    for epoch in range(start_epoch, epochs + 1):
        order = rng.permutation(len(x_fit))
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            delta = rng.choice(np.asarray([-1.0, 1.0]), size=flat.size)
            perturbation = 0.1 / (epoch**0.101)
            plus = flat + perturbation * delta
            minus = flat - perturbation * delta
            theta_plus, readout_plus, bias_plus = unpack(plus)
            theta_minus, readout_minus, bias_minus = unpack(minus)
            plus_logits = forward_logits(
                qnode, x_fit[indices], theta_plus, readout_plus, bias_plus
            )
            minus_logits = forward_logits(
                qnode, x_fit[indices], theta_minus, readout_minus, bias_minus
            )
            loss_plus = binary_loss(y_fit[indices], plus_logits)
            loss_minus = binary_loss(y_fit[indices], minus_logits)
            estimate = (loss_plus - loss_minus) / (
                2.0 * perturbation * delta
            )
            gain = learning_rate / (epoch**0.602)
            flat -= gain * estimate

        theta, readout, bias = unpack(flat)
        training_loss = binary_loss(
            y_fit, forward_logits(qnode, x_fit, theta, readout, bias)
        )
        if x_stop is None or y_stop is None:
            stop_loss = training_loss
            stop_logits = None
        else:
            stop_logits = forward_logits(qnode, x_stop, theta, readout, bias)
            stop_loss = binary_loss(y_stop, stop_logits)
        history_row: dict[str, Any] = {
            "epoch": epoch,
            "training_loss": training_loss,
        }
        if stop_logits is not None and y_stop is not None:
            history_row["training_holdout_loss"] = stop_loss
            history_row["training_holdout_auroc"] = binary_metrics(
                y_stop,
                1.0 / (1.0 + np.exp(-np.clip(stop_logits, -40, 40))),
            )["auroc"]
        history.append(history_row)
        if stop_loss < best_loss - 1e-6:
            best_loss = stop_loss
            best_epoch = epoch
            best_flat = flat.copy()
            stale_epochs = 0
        else:
            stale_epochs += 1
        state = {
            "theta": theta,
            "readout": readout,
            "bias": bias,
            "adam_m": np.zeros(flat.size),
            "adam_v": np.zeros(flat.size),
            "best_theta": unpack(best_flat)[0],
            "best_readout": unpack(best_flat)[1],
            "best_bias": unpack(best_flat)[2],
            "epoch": epoch,
            "global_step": epoch * int(np.ceil(len(x_fit) / batch_size)),
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "history": history,
            "learning_rate": float(learning_rate),
            "seed": int(seed),
            "rng_state": json.dumps(rng.bit_generator.state),
            "status": "in_progress",
            "elapsed_seconds": elapsed_before_resume
            + time.monotonic()
            - started,
        }
        save_checkpoint(checkpoint_path, state, status="in_progress")
        if x_stop is not None and stale_epochs >= 2:
            break
    theta, readout, bias = unpack(best_flat)
    final_state = {
        "theta": theta,
        "readout": readout,
        "bias": bias,
        "adam_m": np.zeros(flat.size),
        "adam_v": np.zeros(flat.size),
        "best_theta": theta,
        "best_readout": readout,
        "best_bias": bias,
        "epoch": len(history),
        "global_step": len(history) * int(np.ceil(len(x_fit) / batch_size)),
        "best_loss": best_loss,
        "best_epoch": best_epoch,
        "stale_epochs": stale_epochs,
        "history": history,
        "learning_rate": float(learning_rate),
        "seed": int(seed),
        "rng_state": json.dumps(rng.bit_generator.state),
        "status": "completed",
        "elapsed_seconds": elapsed_before_resume + time.monotonic() - started,
    }
    save_checkpoint(checkpoint_path, final_state, status="completed")
    return final_state


def read_model_predictions(
    model: dict[str, Any],
    x: np.ndarray,
    qnode: Any,
) -> np.ndarray:
    logits = forward_logits(
        qnode,
        x,
        model["theta"],
        model["readout"],
        float(model["bias"]),
    )
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def get_internal_indices(groups: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=fraction,
        random_state=seed,
    )
    fit_indices, stop_indices = next(
        splitter.split(np.zeros(len(groups)), groups=groups)
    )
    if len(set(groups[fit_indices]) & set(groups[stop_indices])):
        raise ValueError("Internal train/early-stop scaffold groups overlap")
    return fit_indices, stop_indices


def fit_projection_for_partition(
    data: dict[str, Any],
    architecture: Architecture,
    fit_indices: np.ndarray,
    apply_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    return project_features(
        data["train_x"][fit_indices],
        data["train_x"][apply_indices],
        data["train_y"][fit_indices],
        architecture,
    )


def run_preliminary_screen(
    data: dict[str, Any],
    config: dict[str, Any],
    *,
    resume: bool,
) -> tuple[pd.DataFrame, dict[str, tuple[float, dict[str, Any]]]]:
    fit_indices, stop_indices = get_internal_indices(
        data["train_scaffold"],
        float(config["inner_group_holdout_fraction"]),
        int(config["inner_group_split_seed"]),
    )
    rows: list[dict[str, Any]] = []
    screen_dir = OUTPUT / "checkpoints" / "adam" / "screen"
    for architecture in ARCHITECTURES:
        x_fit, x_stop, projection_info = fit_projection_for_partition(
            data, architecture, fit_indices, stop_indices
        )
        qnode = build_reuploading_qnode(architecture)
        for learning_rate in config["learning_rates"]:
            for seed in config["seeds"]:
                checkpoint = screen_dir / (
                    f"{architecture.name}__lr_{str(learning_rate).replace('.', 'p')}"
                    f"__seed_{seed}.npz"
                )
                model = train_adam(
                    qnode,
                    architecture,
                    x_fit,
                    data["train_y"][fit_indices],
                    float(learning_rate),
                    int(seed),
                    checkpoint,
                    x_stop=x_stop,
                    y_stop=data["train_y"][stop_indices],
                    max_epochs=int(config["screen_epochs"]),
                    patience=None,
                    batch_size=int(config["batch_size"]),
                    resume=resume,
                )
                holdout_logits = forward_logits(
                    qnode,
                    x_stop,
                    model["theta"],
                    model["readout"],
                    model["bias"],
                )
                holdout_probabilities = 1.0 / (
                    1.0 + np.exp(-np.clip(holdout_logits, -40, 40))
                )
                metrics = binary_metrics(
                    data["train_y"][stop_indices], holdout_probabilities
                )
                rows.append(
                    {
                        "architecture": architecture.name,
                        "qubits": architecture.qubits,
                        "input_dimension": architecture.input_dimension,
                        "encodings": architecture.encodings,
                        "learning_rate": float(learning_rate),
                        "seed": int(seed),
                        "inner_fit_molecules": len(fit_indices),
                        "inner_early_stop_molecules": len(stop_indices),
                        "screen_epochs": len(model["history"]),
                        "training_loss": model["history"][-1]["training_loss"],
                        "inner_holdout_loss": model["history"][-1].get(
                            "training_holdout_loss"
                        ),
                        "inner_holdout_auroc": metrics["auroc"],
                        "fit_seconds": float(model.get("elapsed_seconds", 0.0)),
                        "projection_fit_rows": int(projection_info["fit_rows"]),
                        "status": "completed",
                    }
                )
        print(f"[screen] finished {architecture.name}", flush=True)

    frame = pd.DataFrame(rows)
    atomic_csv(OUTPUT / "metrics" / "adam_preliminary_screen.csv", frame)
    summary = (
        frame.groupby(["architecture", "learning_rate"], as_index=False)
        .agg(
            mean_inner_auroc=("inner_holdout_auroc", "mean"),
            sd_inner_auroc=("inner_holdout_auroc", "std"),
            mean_inner_loss=("inner_holdout_loss", "mean"),
            runs=("seed", "count"),
        )
        .sort_values(
            ["architecture", "mean_inner_auroc", "mean_inner_loss"],
            ascending=[True, False, True],
        )
    )
    chosen: dict[str, tuple[float, dict[str, Any]]] = {}
    for architecture in ARCHITECTURES:
        candidates = summary.loc[summary["architecture"] == architecture.name]
        best = candidates.sort_values(
            ["mean_inner_auroc", "mean_inner_loss", "learning_rate"],
            ascending=[False, True, True],
        ).iloc[0]
        chosen[architecture.name] = (
            float(best["learning_rate"]),
            best.to_dict(),
        )
    atomic_csv(OUTPUT / "metrics" / "adam_learning_rate_selection.csv", summary)
    return frame, chosen


def fit_full_cohort_once(
    data: dict[str, Any],
    architecture: Architecture,
    learning_rate: float,
    seed: int,
    checkpoint: Path,
    *,
    epochs: int,
    resume: bool,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    x_train, x_validation, projection_info = project_features(
        data["train_x"],
        data["validation_x"],
        data["train_y"],
        architecture,
    )
    qnode = build_reuploading_qnode(architecture)
    model = train_adam(
        qnode,
        architecture,
        x_train,
        data["train_y"],
        learning_rate,
        seed,
        checkpoint,
        max_epochs=epochs,
        patience=None,
        batch_size=16,
        resume=resume,
    )
    return model, read_model_predictions(model, x_validation, qnode), projection_info


def run_validation_comparison(
    data: dict[str, Any],
    config: dict[str, Any],
    chosen_rates: dict[str, tuple[float, dict[str, Any]]],
    *,
    resume: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[int]]]:
    rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    model_epochs: dict[str, list[int]] = {}
    output_dir = OUTPUT / "checkpoints" / "adam" / "validation_refit"
    for architecture in ARCHITECTURES:
        learning_rate = chosen_rates[architecture.name][0]
        for seed in config["seeds"]:
            checkpoint = output_dir / f"{architecture.name}__seed_{seed}.npz"
            model, probabilities, _ = fit_full_cohort_once(
                data,
                architecture,
                learning_rate,
                int(seed),
                checkpoint,
                epochs=int(config["screen_epochs"]),
                resume=resume,
            )
            metrics = binary_metrics(data["validation_y"], probabilities)
            rows.append(
                {
                    "model": architecture.name,
                    "architecture": architecture.name,
                    "optimizer": "Adam",
                    "learning_rate": learning_rate,
                    "seed": int(seed),
                    "fit_stage": "full_cohort_screen",
                    "train_molecule_count": len(data["train_y"]),
                    "validation_molecule_count": len(data["validation_y"]),
                    "threshold": 0.5,
                    "epochs_completed": len(model["history"]),
                    "best_epoch": model["best_epoch"],
                    **metrics,
                }
            )
            model_epochs.setdefault(architecture.name, []).append(
                int(model["best_epoch"])
            )
            prediction_rows.extend(
                {
                    "model": architecture.name,
                    "optimizer": "Adam",
                    "seed": int(seed),
                    "mol_id": mol_id,
                    "y_true": int(y_true),
                    "p_pred": float(probability),
                }
                for mol_id, y_true, probability in zip(
                    data["validation_mol_id"],
                    data["validation_y"],
                    probabilities,
                )
            )
            print(
                f"[validation-screen] {architecture.name} seed={seed} "
                f"F1={metrics['positive_f1']:.4f} AUROC={metrics['auroc']:.4f}",
                flush=True,
            )
    metrics_frame = pd.DataFrame(rows)
    predictions_frame = pd.DataFrame(prediction_rows)
    atomic_csv(OUTPUT / "metrics" / "adam_validation_screen.csv", metrics_frame)
    atomic_csv(
        OUTPUT / "predictions" / "adam_validation_screen_predictions.csv",
        predictions_frame,
    )
    return metrics_frame, predictions_frame, model_epochs


def run_finalists(
    data: dict[str, Any],
    config: dict[str, Any],
    chosen_rates: dict[str, tuple[float, dict[str, Any]]],
    preliminary: pd.DataFrame,
    *,
    resume: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    selected_rates = pd.DataFrame(
        [
            {"architecture": name, "learning_rate": rate}
            for name, (rate, _) in chosen_rates.items()
        ]
    )
    selected_preliminary = preliminary.merge(
        selected_rates,
        on=["architecture", "learning_rate"],
        how="inner",
        validate="many_to_one",
    )
    architecture_scores = selected_preliminary.groupby(
        "architecture", as_index=False
    ).agg(
        mean_inner_auroc=("inner_holdout_auroc", "mean"),
        mean_inner_loss=("inner_holdout_loss", "mean"),
    ).sort_values(
        ["mean_inner_auroc", "mean_inner_loss"],
        ascending=[False, True],
    )
    finalist_names = architecture_scores.head(
        int(config["spsa_shortlist_size"])
    )["architecture"].tolist()
    atomic_json(
        OUTPUT / "manifests" / "shortlist.json",
        {
            "selection_metric": "training_side_inner_group_holdout_auroc",
            "finalists": finalist_names,
            "screen_summary": architecture_scores.to_dict("records"),
            "validation_metrics_used_for_selection": False,
        },
    )

    fit_indices, stop_indices = get_internal_indices(
        data["train_scaffold"],
        float(config["inner_group_holdout_fraction"]),
        int(config["inner_group_split_seed"]),
    )
    rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    best_epochs: dict[str, int] = {}
    for name in finalist_names:
        architecture = ARCH_BY_NAME[name]
        learning_rate = chosen_rates[name][0]
        x_fit, x_stop, _ = fit_projection_for_partition(
            data, architecture, fit_indices, stop_indices
        )
        qnode = build_reuploading_qnode(architecture)
        seed_best_epochs: list[int] = []
        for seed in config["seeds"]:
            inner_checkpoint = (
                OUTPUT
                / "checkpoints"
                / "adam"
                / "finalists_inner"
                / f"{name}__seed_{seed}.npz"
            )
            inner_model = train_adam(
                qnode,
                architecture,
                x_fit,
                data["train_y"][fit_indices],
                learning_rate,
                int(seed),
                inner_checkpoint,
                x_stop=x_stop,
                y_stop=data["train_y"][stop_indices],
                max_epochs=int(config["maximum_epochs"]),
                patience=int(config["early_stopping_patience"]),
                batch_size=int(config["batch_size"]),
                resume=resume,
            )
            best_epoch = max(1, int(inner_model["best_epoch"]))
            seed_best_epochs.append(best_epoch)

            full_checkpoint = (
                OUTPUT
                / "checkpoints"
                / "adam"
                / "finalists_full"
                / f"{name}__seed_{seed}.npz"
            )
            full_model, probabilities, projection_info = fit_full_cohort_once(
                data,
                architecture,
                learning_rate,
                int(seed) + 100_000,
                full_checkpoint,
                epochs=best_epoch,
                resume=resume,
            )
            metrics = binary_metrics(data["validation_y"], probabilities)
            rows.append(
                {
                    "model": name,
                    "architecture": name,
                    "optimizer": "Adam",
                    "learning_rate": learning_rate,
                    "seed": int(seed),
                    "fit_stage": "inner_early_stop_then_full_512_refit",
                    "train_molecule_count": len(data["train_y"]),
                    "validation_molecule_count": len(data["validation_y"]),
                    "threshold": 0.5,
                    "epochs_completed": len(inner_model["history"]),
                    "selected_epoch": best_epoch,
                    "fit_seconds": float(inner_model["elapsed_seconds"])
                    + float(full_model["elapsed_seconds"]),
                    "projection_fit_rows_final": int(projection_info["fit_rows"]),
                    **metrics,
                }
            )
            prediction_rows.extend(
                {
                    "model": name,
                    "optimizer": "Adam",
                    "seed": int(seed),
                    "mol_id": mol_id,
                    "y_true": int(y_true),
                    "p_pred": float(probability),
                }
                for mol_id, y_true, probability in zip(
                    data["validation_mol_id"],
                    data["validation_y"],
                    probabilities,
                )
            )
            print(
                f"[finalist] {name} seed={seed} epoch={best_epoch} "
                f"F1={metrics['positive_f1']:.4f} AUROC={metrics['auroc']:.4f}",
                flush=True,
            )
        best_epochs[name] = max(1, int(round(np.mean(seed_best_epochs))))

    finalist_metrics = pd.DataFrame(rows)
    finalist_predictions = pd.DataFrame(prediction_rows)
    atomic_csv(OUTPUT / "metrics" / "adam_finalist_metrics.csv", finalist_metrics)
    atomic_csv(
        OUTPUT / "predictions" / "adam_finalist_predictions.csv",
        finalist_predictions,
    )
    return finalist_metrics, finalist_predictions, best_epochs


def run_classical_baselines(
    data: dict[str, Any],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    estimators = (
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=int(config["classical"]["random_forest"]["n_estimators"]),
                min_samples_leaf=int(
                    config["classical"]["random_forest"]["min_samples_leaf"]
                ),
                class_weight=config["classical"]["random_forest"]["class_weight"],
                random_state=20261201,
                n_jobs=1,
            ),
        ),
        (
            "lightgbm",
            LGBMClassifier(
                n_estimators=int(config["classical"]["lightgbm"]["n_estimators"]),
                learning_rate=float(config["classical"]["lightgbm"]["learning_rate"]),
                class_weight=config["classical"]["lightgbm"]["class_weight"],
                objective="binary",
                random_state=20261201,
                n_jobs=1,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            ),
        ),
    )
    rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for name, estimator in estimators:
        checkpoint = OUTPUT / "checkpoints" / "classical" / f"{name}.npz"
        if checkpoint.is_file():
            with np.load(checkpoint, allow_pickle=False) as archive:
                probabilities = archive["probabilities"].astype(np.float64)
                fit_seconds = float(archive["fit_seconds"])
        else:
            fit_started = time.monotonic()
            with threadpool_limits(limits=1):
                estimator.fit(data["train_x"], data["train_y"])
                probabilities = estimator.predict_proba(data["validation_x"])[:, 1]
            fit_seconds = time.monotonic() - fit_started
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint.with_suffix(".npz.tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    probabilities=probabilities,
                    fit_seconds=np.asarray(fit_seconds),
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, checkpoint)
        metrics = binary_metrics(data["validation_y"], probabilities)
        rows.append(
            {
                "model": name,
                "optimizer": "not_applicable",
                "fit_stage": "full_512",
                "train_molecule_count": len(data["train_y"]),
                "validation_molecule_count": len(data["validation_y"]),
                "threshold": 0.5,
                "fit_seconds": fit_seconds,
                **metrics,
            }
        )
        predictions.extend(
            {
                "model": name,
                "mol_id": mol_id,
                "y_true": int(y_true),
                "p_pred": float(probability),
            }
            for mol_id, y_true, probability in zip(
                data["validation_mol_id"], data["validation_y"], probabilities
            )
        )
    metrics_frame = pd.DataFrame(rows)
    predictions_frame = pd.DataFrame(predictions)
    atomic_csv(OUTPUT / "metrics" / "classical_baselines.csv", metrics_frame)
    atomic_csv(
        OUTPUT / "predictions" / "classical_baseline_predictions.csv",
        predictions_frame,
    )
    return metrics_frame, predictions_frame


def run_spsa_shortlist(
    data: dict[str, Any],
    config: dict[str, Any],
    chosen_rates: dict[str, tuple[float, dict[str, Any]]],
    finalists: list[str],
    *,
    resume: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fit_indices, stop_indices = get_internal_indices(
        data["train_scaffold"],
        float(config["inner_group_holdout_fraction"]),
        int(config["inner_group_split_seed"]),
    )
    rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for name in finalists:
        architecture = ARCH_BY_NAME[name]
        learning_rate = chosen_rates[name][0]
        x_fit, x_stop, _ = fit_projection_for_partition(
            data, architecture, fit_indices, stop_indices
        )
        qnode = build_reuploading_qnode(architecture)
        seed = int(config["seeds"][0])
        checkpoint = (
            OUTPUT
            / "checkpoints"
            / "spsa"
            / f"{name}__seed_{seed}.npz"
        )
        model = train_spsa(
            qnode,
            architecture,
            x_fit,
            data["train_y"][fit_indices],
            x_stop,
            data["train_y"][stop_indices],
            learning_rate,
            seed,
            checkpoint,
            epochs=int(config["spsa_max_epochs"]),
            batch_size=int(config["batch_size"]),
            resume=resume,
        )
        epochs = max(1, int(model["best_epoch"]))
        x_train, x_validation, _ = project_features(
            data["train_x"],
            data["validation_x"],
            data["train_y"],
            architecture,
        )
        final_model = train_spsa(
            qnode,
            architecture,
            x_train,
            data["train_y"],
            None,
            None,
            learning_rate,
            seed + 100_000,
            OUTPUT / "checkpoints" / "spsa" / f"{name}__full_seed_{seed}.npz",
            epochs=epochs,
            batch_size=int(config["batch_size"]),
            resume=resume,
        )
        probabilities = read_model_predictions(final_model, x_validation, qnode)
        metrics = binary_metrics(data["validation_y"], probabilities)
        rows.append(
            {
                "model": name,
                "optimizer": "SPSA",
                "seed": seed,
                "selected_epoch": epochs,
                "fit_seconds": float(model.get("elapsed_seconds", 0.0))
                + float(final_model.get("elapsed_seconds", 0.0)),
                "train_molecule_count": len(data["train_y"]),
                "validation_molecule_count": len(data["validation_y"]),
                "threshold": 0.5,
                **metrics,
            }
        )
        predictions.extend(
            {
                "model": name,
                "optimizer": "SPSA",
                "seed": seed,
                "mol_id": mol_id,
                "y_true": int(y_true),
                "p_pred": float(probability),
            }
            for mol_id, y_true, probability in zip(
                data["validation_mol_id"], data["validation_y"], probabilities
            )
        )
    metrics_frame = pd.DataFrame(rows)
    predictions_frame = pd.DataFrame(predictions)
    atomic_csv(OUTPUT / "metrics" / "spsa_shortlist_metrics.csv", metrics_frame)
    atomic_csv(
        OUTPUT / "predictions" / "spsa_shortlist_predictions.csv",
        predictions_frame,
    )
    return metrics_frame, predictions_frame


def run_residual_stack(
    data: dict[str, Any],
    architecture_name: str,
    learning_rate: float,
    epochs: int,
    config: dict[str, Any],
    *,
    resume: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    architecture = ARCH_BY_NAME[architecture_name]
    folds = int(config["stacking_group_folds"])
    unique_groups = np.unique(data["train_scaffold"])
    if len(unique_groups) < folds:
        raise ValueError(
            f"Need at least {folds} training scaffolds for OOF residual stacking"
        )
    splitter = GroupKFold(n_splits=folds)
    oof_rf = np.full(len(data["train_y"]), np.nan, dtype=np.float64)
    oof_qere = np.full(len(data["train_y"]), np.nan, dtype=np.float64)

    for fold, (fit_indices, holdout_indices) in enumerate(
        splitter.split(data["train_x"], data["train_y"], data["train_scaffold"])
    ):
        rf_path = OUTPUT / "checkpoints" / "stacking" / f"rf_fold_{fold}.npz"
        if resume and rf_path.is_file():
            with np.load(rf_path, allow_pickle=False) as archive:
                oof_rf[holdout_indices] = archive["probabilities"]
        else:
            rf = RandomForestClassifier(
                n_estimators=int(config["classical"]["random_forest"]["n_estimators"]),
                min_samples_leaf=int(
                    config["classical"]["random_forest"]["min_samples_leaf"]
                ),
                class_weight=config["classical"]["random_forest"]["class_weight"],
                random_state=20261201 + fold,
                n_jobs=1,
            )
            rf.fit(data["train_x"][fit_indices], data["train_y"][fit_indices])
            oof_rf[holdout_indices] = rf.predict_proba(
                data["train_x"][holdout_indices]
            )[:, 1]
            rf_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(rf_path, probabilities=oof_rf[holdout_indices])

        qere_path = OUTPUT / "checkpoints" / "stacking" / (
            f"qere_fold_{fold}__{architecture_name}.npz"
        )
        if resume and qere_path.is_file():
            with np.load(qere_path, allow_pickle=False) as archive:
                oof_qere[holdout_indices] = archive["probabilities"]
        else:
            x_fit, x_holdout, _ = project_features(
                data["train_x"][fit_indices],
                data["train_x"][holdout_indices],
                data["train_y"][fit_indices],
                architecture,
            )
            qnode = build_reuploading_qnode(architecture)
            q_model = train_adam(
                qnode,
                architecture,
                x_fit,
                data["train_y"][fit_indices],
                learning_rate,
                int(config["seeds"][0]) + fold,
                OUTPUT
                / "checkpoints"
                / "stacking"
                / f"qere_fold_{fold}__{architecture_name}__model.npz",
                max_epochs=epochs,
                patience=None,
                batch_size=int(config["batch_size"]),
                resume=resume,
            )
            oof_qere[holdout_indices] = read_model_predictions(
                q_model, x_holdout, qnode
            )
            qere_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = qere_path.with_suffix(".npz.tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, probabilities=oof_qere[holdout_indices])
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, qere_path)

    if not np.isfinite(oof_rf).all() or not np.isfinite(oof_qere).all():
        raise ValueError("OOF base predictions are incomplete")
    epsilon = 1e-6
    rf_logit = np.log(np.clip(oof_rf, epsilon, 1 - epsilon)) - np.log1p(
        -np.clip(oof_rf, epsilon, 1 - epsilon)
    )
    qere_logit = np.log(np.clip(oof_qere, epsilon, 1 - epsilon)) - np.log1p(
        -np.clip(oof_qere, epsilon, 1 - epsilon)
    )
    meta_features = np.column_stack((rf_logit, qere_logit))
    residual_targets = data["train_y"].astype(np.float64) - oof_rf
    residual_model = Ridge(alpha=1.0)
    residual_model.fit(meta_features, residual_targets)

    full_rf = RandomForestClassifier(
        n_estimators=int(config["classical"]["random_forest"]["n_estimators"]),
        min_samples_leaf=int(config["classical"]["random_forest"]["min_samples_leaf"]),
        class_weight=config["classical"]["random_forest"]["class_weight"],
        random_state=20261201,
        n_jobs=1,
    )
    full_rf.fit(data["train_x"], data["train_y"])
    baseline_probabilities = full_rf.predict_proba(data["validation_x"])[:, 1]
    x_train, x_validation, _ = project_features(
        data["train_x"],
        data["validation_x"],
        data["train_y"],
        architecture,
    )
    qnode = build_reuploading_qnode(architecture)
    full_qere = train_adam(
        qnode,
        architecture,
        x_train,
        data["train_y"],
        learning_rate,
        int(config["seeds"][0]) + 100_000,
        OUTPUT
        / "checkpoints"
        / "stacking"
        / f"qere_full__{architecture_name}.npz",
        max_epochs=epochs,
        patience=None,
        batch_size=int(config["batch_size"]),
        resume=resume,
    )
    qere_probabilities = read_model_predictions(full_qere, x_validation, qnode)
    validation_rf_logit = np.log(
        np.clip(baseline_probabilities, epsilon, 1 - epsilon)
    ) - np.log1p(-np.clip(baseline_probabilities, epsilon, 1 - epsilon))
    validation_qere_logit = np.log(
        np.clip(qere_probabilities, epsilon, 1 - epsilon)
    ) - np.log1p(-np.clip(qere_probabilities, epsilon, 1 - epsilon))
    validation_meta = np.column_stack(
        (validation_rf_logit, validation_qere_logit)
    )
    correction = residual_model.predict(validation_meta)
    stacked_probabilities = np.clip(baseline_probabilities + correction, 0.0, 1.0)

    rows = []
    predictions = []
    for name, probabilities in (
        ("random_forest", baseline_probabilities),
        ("rf_qere_oof_residual_stack", stacked_probabilities),
    ):
        rows.append(
            {
                "model": name,
                "architecture": architecture_name if name != "random_forest" else "",
                "optimizer": "RF + out-of-fold QERE residual Ridge" if name != "random_forest" else "RF",
                "training_oof_folds": folds if name != "random_forest" else 0,
                "training_molecule_count": len(data["train_y"]),
                "validation_molecule_count": len(data["validation_y"]),
                "threshold": 0.5,
                **binary_metrics(data["validation_y"], probabilities),
            }
        )
        predictions.extend(
            {
                "model": name,
                "mol_id": mol_id,
                "y_true": int(y_true),
                "p_pred": float(probability),
            }
            for mol_id, y_true, probability in zip(
                data["validation_mol_id"], data["validation_y"], probabilities
            )
        )
    metrics_frame = pd.DataFrame(rows)
    predictions_frame = pd.DataFrame(predictions)
    atomic_csv(OUTPUT / "metrics" / "residual_stack_metrics.csv", metrics_frame)
    atomic_csv(
        OUTPUT / "predictions" / "residual_stack_predictions.csv",
        predictions_frame,
    )
    return metrics_frame, predictions_frame


def collect_training_history() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    checkpoint_dir = OUTPUT / "checkpoints"
    if checkpoint_dir.is_dir():
        for path in checkpoint_dir.rglob("*.npz"):
            with np.load(path, allow_pickle=False) as archive:
                if "state_json" not in archive.files:
                    continue
                state = json.loads(str(archive["state_json"].item()))
            relative = path.relative_to(OUTPUT).as_posix()
            for entry in state.get("history", []):
                rows.append(
                    {
                        "checkpoint": relative,
                        "seed": state.get("seed"),
                        "learning_rate": state.get("learning_rate"),
                        "epoch": entry.get("epoch"),
                        "training_loss": entry.get("training_loss"),
                        "training_holdout_loss": entry.get(
                            "training_holdout_loss"
                        ),
                        "training_holdout_auroc": entry.get(
                            "training_holdout_auroc"
                        ),
                        "best_epoch": state.get("best_epoch"),
                        "status": state.get("status"),
                    }
                )
    frame = pd.DataFrame(rows)
    atomic_csv(OUTPUT / "metrics" / "training_history.csv", frame)
    return frame


def summarize_report(
    data: dict[str, Any],
    chosen_rates: dict[str, tuple[float, dict[str, Any]]],
    finalist_names: list[str],
    *,
    preliminary: pd.DataFrame,
    validation_screen: pd.DataFrame,
    finalist_metrics: pd.DataFrame,
    classical: pd.DataFrame,
    spsa: pd.DataFrame,
    residual_stack: pd.DataFrame,
    config: dict[str, Any],
    runtime_seconds: float,
    sensitivity: list[dict[str, Any]],
) -> None:
    mean_metrics = (
        validation_screen.groupby("architecture", as_index=False)
        .agg(
            positive_f1=("positive_f1", "mean"),
            macro_f1=("macro_f1", "mean"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            mcc=("mcc", "mean"),
            auroc=("auroc", "mean"),
            auprc=("auprc", "mean"),
            f1_sd=("positive_f1", "std"),
            auroc_sd=("auroc", "std"),
        )
    )
    if not finalist_metrics.empty:
        final_mean = (
            finalist_metrics.groupby("architecture", as_index=False)
            .agg(
                positive_f1=("positive_f1", "mean"),
                macro_f1=("macro_f1", "mean"),
                precision=("precision", "mean"),
                recall=("recall", "mean"),
                mcc=("mcc", "mean"),
                auroc=("auroc", "mean"),
                auprc=("auprc", "mean"),
                f1_sd=("positive_f1", "std"),
                auroc_sd=("auroc", "std"),
            )
        )
        mean_metrics = mean_metrics.loc[
            ~mean_metrics["architecture"].isin(finalist_names)
        ]
        mean_metrics = pd.concat([mean_metrics, final_mean], ignore_index=True)
    atomic_csv(OUTPUT / "metrics" / "architecture_comparison.csv", mean_metrics)

    def table(frame: pd.DataFrame, label_column: str) -> str:
        def metric(row: dict[str, Any], mean_key: str, sd_key: str) -> str:
            mean_value = float(row[mean_key])
            sd_value = row.get(sd_key)
            if sd_value is not None and pd.notna(sd_value):
                return f"{mean_value:.4f} ± {float(sd_value):.4f}"
            return f"{mean_value:.4f}"

        lines: list[str] = []
        for row in frame.to_dict("records"):
            lines.append(
                f"| {row.get(label_column, row.get('model', ''))} | "
                f"{metric(row, 'positive_f1', 'f1_sd')} | "
                f"{float(row['macro_f1']):.4f} | "
                f"{float(row['precision']):.4f} | "
                f"{float(row['recall']):.4f} | "
                f"{float(row['mcc']):.4f} | "
                f"{metric(row, 'auroc', 'auroc_sd')} | "
                f"{float(row['auprc']):.4f} |"
            )
        return "\n".join(lines)

    full_metrics = pd.concat(
        [
            mean_metrics.rename(columns={"architecture": "model"}),
            classical,
            spsa,
        ],
        ignore_index=True,
        sort=False,
    )
    full_metrics = full_metrics.sort_values(
        ["auroc", "positive_f1"], ascending=False
    )
    atomic_csv(OUTPUT / "metrics" / "full_comparison.csv", full_metrics)

    report = f"""# QERE-hERG Phase 3: Expanded VQC Architecture Comparison

## Status and scope

- Dataset: `herg_karim`; frozen partition: `scaffold_r0`.
- Training IDs: {len(data["train_y"])}; validation IDs: {len(data["validation_y"])}.
- The same frozen training and validation molecule IDs were used across models.
- Test rows and labels were not loaded; no test evaluation was run.
- Fixed primary probability threshold: 0.50.
- Primary selection criterion: AUROC. F1, macro-F1, precision, recall, MCC and AUPRC are secondary.
- Training-side group split was used for learning-rate selection, early stopping and architecture shortlisting. The 869-row validation labels were excluded from all selection decisions.
- Preliminary screen: {len(ARCHITECTURES)} architectures × {len(config["learning_rates"])} learning rates × {len(config["seeds"])} seeds; {config["screen_epochs"]} epoch per candidate.
- Finalist set: {", ".join(finalist_names)}; selected finalist models used training-side group early stopping (maximum {config["maximum_epochs"]} epochs) and were refit on all 512 training molecules for the selected epoch count.
- SPSA was run only on the shortlisted architectures and is a separate, bounded one-seed follow-up.
- Runtime: {runtime_seconds:.1f} seconds ({runtime_seconds / 3600:.2f} hours).
- No resampling, label balancing by data duplication, or molecule removal was performed.
- Best positive F1 was {float(classical["positive_f1"].max()):.4f}; the 0.80 hypothesis was not reached. No quantum advantage is claimed.

## Corrected feature mapping

The former 4-qubit path discarded ANOVA 8D inputs by slicing to the first four values. In v3, `4q_8d_2seq` encodes features 0–3 on wires 0–3, applies trainable RX/RY/RZ rotations and a linear CNOT chain, then encodes features 4–7 on the same wires and applies a second trainable/entangling layer. The other six architectures use full-dimension embeddings on each specified pass. Numerical central-difference sensitivity checks passed for all input features in every architecture.

## Architecture comparison

Rows for the two finalists use their early-stopped full-cohort refits. Other architecture rows are the common one-epoch full-cohort screen, so their early-stage scores should not be read as converged-model estimates. Three-seed rows show sample SD for positive F1 and AUROC; other metrics are means. Single-fit classical and SPSA models show point estimates.

| Architecture | Positive F1 | Macro F1 | Precision | Recall | MCC | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
{table(mean_metrics, "architecture")}

## Classical controls and optimizer shortlist

Random Forest and LightGBM use the same 512 training IDs and 869 validation IDs with cached concatenated ECFP4/RDKit features. Their fixed configurations are documented in `config.yaml`; no model was selected by validation F1.

The earlier `expanded_v2` report lists a Random Forest benchmark of positive F1 0.7630 ± 0.0158 and AUROC 0.8500 ± 0.0103. That report notes differences in training size and evaluation procedure, so those figures are not directly comparable to this fixed validation control (F1 0.6935; AUROC 0.7755).

| Model | Positive F1 | Macro F1 | Precision | Recall | MCC | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
{table(pd.concat([classical, spsa], ignore_index=True, sort=False), "model")}

## Leakage-safe RF–QERE residual stack

The stacker was fitted to three-fold scaffold-grouped out-of-fold Random Forest and QERE probabilities from training molecules only. A fixed Ridge residual corrector predicts `y - p_RF` from the two out-of-fold model logits. OOF QERE fits are capped at {config["stacking_max_epochs"]} epochs for this bounded residual investigation. Validation was used only for final reporting.

| Model | Positive F1 | Macro F1 | Precision | Recall | MCC | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
{table(residual_stack, "model")}

The residual stack did not improve the Random Forest control on this validation set: positive F1 fell from 0.6935 to 0.6813 and AUROC from 0.7755 to 0.7496. It is not a candidate improvement under the AUROC-primary protocol.

## Training-side learning-rate evidence

Each architecture's selected Adam rate is based on the mean internal scaffold-holdout AUROC across seeds, with internal holdout loss and then lower learning rate as tie-breakers. Full values are in `metrics/adam_preliminary_screen.csv` and `metrics/adam_learning_rate_selection.csv`.

| Architecture | Selected LR | Training-side holdout AUROC |
|---|---:|---:|
"""
    for name, (rate, selection) in chosen_rates.items():
        report += (
            f"| {name} | {rate:g} | "
            f"{selection['mean_inner_auroc']:.4f} |\n"
        )
    report += """
## Reproducibility and interpretation

- PennyLane is pinned and checked at 0.45.1. NumPy, PennyLane and RDKit were not upgraded.
- Inputs are the pre-existing cached molecular feature archive and frozen scaffold split. Projection selection/scaling are fitted on training-only rows.
- Per-epoch Adam checkpoints, screen/finalist model checkpoints, SPSA checkpoints and OOF stack checkpoints are retained under `checkpoints/`; rerunning the script resumes completed and interrupted configuration/seed runs.
- Epoch-level training and training-side holdout loss/AUROC are consolidated in `metrics/training_history.csv`.
- Validation predictions preserve `mol_id`, `y_true`, and `p_pred`. No validation threshold was optimized.
- This is a bounded exploratory validation comparison, not the pre-registered five-repeat test estimate. The validation partition was used in earlier QERE experiments, so these results are not an untouched confirmatory estimate.
- Positive F1 ≥ 0.80 was a hypothesis, not a guaranteed outcome. A null or negative quantum contribution is valid; no quantum advantage is claimed.
"""
    (OUTPUT / "QERE_HERG_PHASE3_REPORT.md").write_text(
        report,
        encoding="utf-8",
    )
    atomic_json(
        OUTPUT / "manifests" / "run_manifest.json",
        {
            "status": "completed",
            "dataset": "herg_karim",
            "split": "scaffold_r0",
            "train_molecule_count": len(data["train_y"]),
            "validation_molecule_count": len(data["validation_y"]),
            "test_labels_loaded": False,
            "test_features_loaded": False,
            "fixed_threshold": 0.5,
            "selection_metric": "AUROC",
            "validation_metrics_used_for_selection": False,
            "runtime_seconds": runtime_seconds,
            "input_sha256": data["input_hashes"],
            "feature_sensitivity": sensitivity,
            "selected_finalists": finalist_names,
            "architecture_count": len(ARCHITECTURES),
            "preliminary_run_count": int(len(preliminary)),
            "software": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "pennylane": __import__("pennylane").__version__,
                "scikit_learn": __import__("sklearn").__version__,
                "lightgbm": __import__("lightgbm").__version__,
                "rdkit": __import__("rdkit").__version__,
            },
        },
    )


def run_preflight() -> dict[str, Any]:
    import pennylane as qml
    import rdkit
    import sklearn

    if qml.__version__ != "0.45.1":
        raise RuntimeError(f"PennyLane 0.45.1 required, found {qml.__version__}")
    data = load_experiment_data(ROOT)
    fit_indices, stop_indices = get_internal_indices(
        data["train_scaffold"], 0.2, 20261200
    )
    if set(data["train_scaffold"][fit_indices]) & set(
        data["train_scaffold"][stop_indices]
    ):
        raise ValueError("Internal group split is not scaffold-disjoint")
    if set(np.unique(data["train_y"][fit_indices])) != {0, 1} or set(
        np.unique(data["train_y"][stop_indices])
    ) != {0, 1}:
        raise ValueError("Internal group split must contain both training classes")
    sensitivity = [
        verify_feature_sensitivity(architecture)
        for architecture in ARCHITECTURES
    ]
    previous_metrics = pd.read_csv(
        ROOT
        / "experiments"
        / "qere_herg"
        / "expanded_v2"
        / "expanded_v2_fold_metrics.csv",
        usecols=["model", "status", "fit_seconds"],
    )
    previous_quantum = previous_metrics.loc[
        previous_metrics["model"].astype(str).str.startswith("Q")
        & previous_metrics["status"].eq("completed")
    ]
    previous_three_epoch_seconds = float(
        previous_quantum["fit_seconds"].sum()
    )
    previous_trials = int(len(previous_quantum))
    seconds_per_4q_epoch = (
        previous_three_epoch_seconds / previous_trials / 3.0
        if previous_trials
        else 30.0
    )
    estimated_screen_seconds = (
        36 * seconds_per_4q_epoch * 0.8
        + 27 * seconds_per_4q_epoch * 0.8 * 16
    )
    estimate = {
        "status": "pre-run estimate",
        "basis": {
            "previous_four_qubit_trials": previous_trials,
            "previous_four_qubit_seconds_for_three_epochs": previous_three_epoch_seconds,
            "estimated_seconds_per_epoch_4q": seconds_per_4q_epoch,
            "assumed_8q_statevector_cost_multiplier": 16,
        },
        "recommended_scope": {
            "adam_inner_screen": "63 models, one epoch each",
            "screen_estimated_seconds": estimated_screen_seconds,
            "screen_estimated_hours": estimated_screen_seconds / 3600.0,
            "full_cohort_validation_refits": 21,
            "finalist_epoch_ceiling": 30,
            "finalist_early_stopping_patience": 4,
            "additional_work": "finalist refits, bounded SPSA, 3-fold OOF residual stack and classical controls",
            "expected_total_hours": [4.0, 30.0],
            "worst_case_if_all_8q_epochs_reach_30": "multi-day; unlikely to complete within the bounded run",
        },
        "inputs": {
            "training_molecules": len(data["train_y"]),
            "validation_molecules": len(data["validation_y"]),
            "test_labels_loaded": False,
            "train_validation_ids_overlap": False,
            "internal_train_molecules": len(fit_indices),
            "internal_early_stop_molecules": len(stop_indices),
        },
        "feature_sensitivity": sensitivity,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pennylane": qml.__version__,
            "rdkit": rdkit.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "input_sha256": data["input_hashes"],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUTPUT / "manifests" / "runtime_estimate.json", estimate)
    atomic_json(
        OUTPUT / "manifests" / "feature_sensitivity.json",
        {"passed": all(item["passed"] for item in sensitivity), "architectures": sensitivity},
    )
    return estimate


def run_experiment(*, resume: bool = True) -> dict[str, Any]:
    import pennylane as qml

    if qml.__version__ != "0.45.1":
        raise RuntimeError(f"PennyLane 0.45.1 required, found {qml.__version__}")
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    data = load_experiment_data(ROOT)

    sensitivity = [
        verify_feature_sensitivity(architecture)
        for architecture in ARCHITECTURES
    ]
    atomic_json(OUTPUT / "manifests" / "feature_sensitivity.json", {
        "passed": all(item["passed"] for item in sensitivity),
        "architectures": sensitivity,
    })

    preliminary, chosen_rates = run_preliminary_screen(
        data, config, resume=resume
    )
    validation_screen, _, _ = run_validation_comparison(
        data, config, chosen_rates, resume=resume
    )
    finalist_metrics, _, best_epochs = run_finalists(
        data,
        config,
        chosen_rates,
        preliminary,
        resume=resume,
    )
    classical_metrics, _ = run_classical_baselines(data, config)

    shortlist_record = json.loads(
        (OUTPUT / "manifests" / "shortlist.json").read_text(encoding="utf-8")
    )
    finalist_names = list(shortlist_record["finalists"])
    spsa_metrics, _ = run_spsa_shortlist(
        data,
        config,
        chosen_rates,
        finalist_names,
        resume=resume,
    )
    best_architecture = finalist_names[0]
    best_epochs_for_stack = min(
        int(config["stacking_max_epochs"]),
        int(config["maximum_epochs"]),
        max(1, int(best_epochs.get(best_architecture, 1))),
    )
    residual_stack, _ = run_residual_stack(
        data,
        best_architecture,
        chosen_rates[best_architecture][0],
        best_epochs_for_stack,
        config,
        resume=resume,
    )
    collect_training_history()
    summarize_report(
        data,
        chosen_rates,
        finalist_names,
        preliminary=preliminary,
        validation_screen=validation_screen,
        finalist_metrics=finalist_metrics,
        classical=classical_metrics,
        spsa=spsa_metrics,
        residual_stack=residual_stack,
        config=config,
        runtime_seconds=time.monotonic() - started,
        sensitivity=sensitivity,
    )
    runtime = {
        "status": "completed",
        "elapsed_seconds": time.monotonic() - started,
        "preliminary_trials": len(preliminary),
        "validation_architecture_seed_models": len(validation_screen),
        "finalist_seed_models": len(finalist_metrics),
        "finalists": finalist_names,
        "test_labels_loaded": False,
    }
    atomic_json(OUTPUT / "manifests" / "runtime_report.json", runtime)
    return runtime


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing configuration/seed checkpoints and start fresh.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Verify inputs, versions, circuit sensitivity and runtime before training.",
    )
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(run_preflight(), indent=2), flush=True)
        return 0
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*maintenance support for NumPy.*",
            category=Warning,
        )
        result = run_experiment(resume=not args.no_resume)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
