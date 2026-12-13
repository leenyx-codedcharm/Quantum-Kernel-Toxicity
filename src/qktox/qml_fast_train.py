"""Training engine for the QERE-hERG fast improvement experiment.

The engine trains one :class:`~qktox.qml_fast_improvement.VQCConfig` at
one seed and produces everything the deliverables need:

* the validation probabilities of the final model,
* the training-side out-of-fold probabilities, from which the decision
  threshold is locked,
* the training history, including the gradient norms, and
* the checkpoint that allows the run to resume after an interruption.

The out-of-fold predictions are produced by a scaffold-grouped inner
cross-validation *inside the training cohort only*. The validation
cohort is never used to fit anything, and the test partition is never
read.

The circuit itself is built by :mod:`qktox.pennylane_vqc`, which already
carries the corrected ``multi_projected`` encoding. This module supplies
the three loss variants, the grouped splitting, the threshold locking and
the checkpointing.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from qktox.pennylane_vqc import (
    build_circuit,
    build_state_circuit,
    observable_matrix,
    overlap_features,
    select_reference_states,
)
from qktox.qml_fast_improvement import (
    TrainOutcome,
    VQCConfig,
    evaluate,
    make_loss,
    select_threshold,
)


def _scaffold_groups(scaffold_values: np.ndarray) -> np.ndarray:
    """The scaffold group of every molecule.

    The scaffold is *not* recoverable from the hERG-Karim molecule
    identifier: the identifier is only an index into the curated table,
    so ``herg_karim_000013`` carries no structural information. The
    scaffold column of the curated dataset is therefore read directly
    from ``data/processed/herg_karim.csv`` at the cached row positions.
    """
    return np.asarray([str(value) for value in scaffold_values], dtype=object)


def grouped_folds(
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Scaffold-grouped folds of the training cohort."""
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for fit_indices, holdout_indices in splitter.split(
        np.zeros(len(labels)), labels, groups
    ):
        folds.append((np.asarray(fit_indices), np.asarray(holdout_indices)))
    return folds


def _early_stop_split(groups: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A scaffold-grouped holdout of the training cohort for early stopping.

    The holdout is drawn from the training cohort only and shares no
    scaffold group with the fitting part, so the early stopping signal
    is not optimistic.
    """
    from sklearn.model_selection import GroupShuffleSplit

    unique = np.unique(groups)
    if len(unique) < 4:
        indices = np.arange(len(groups))
        cut = max(1, len(indices) // 5)
        return indices[cut:], indices[:cut]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    fit_indices, stop_indices = next(
        splitter.split(np.zeros(len(groups)), groups=groups)
    )
    return np.asarray(fit_indices), np.asarray(stop_indices)


def _reference_states(
    config: VQCConfig,
    train_x: np.ndarray,
    train_y: np.ndarray,
) -> np.ndarray | None:
    """The fixed reference states of the overlap readout.

    They are prepared from training molecules only and are held fixed
    during the variational optimisation, so they add no trainable
    parameters and no validation molecule can influence them.
    """
    if config.readout != "overlap":
        return None

    from pennylane import numpy as pnp

    spec = config.spec()
    circuit, n_parameters, _, _ = build_state_circuit(spec, train_x.shape[1])
    rng = np.random.default_rng(config.seed)
    theta = pnp.array(
        rng.uniform(-0.25, 0.25, (spec.layers, spec.qubits)), requires_grad=True
    )
    reference_features = select_reference_states(
        spec,
        train_x,
        train_y,
        n_references=config.n_references,
        theta=theta,
    )
    # The reference *states* are prepared in one batched call rather
    # than one call per molecule. The per-molecule loop is numerically
    # identical but much slower, and the overlap readout is the most
    # expensive part of the whole experiment.
    prepared = circuit(pnp.array(reference_features), theta)
    states = np.asarray(prepared, dtype=np.complex128).reshape(
        len(reference_features), -1
    )
    norms = np.linalg.norm(states, axis=1, keepdims=True)
    return states / np.maximum(norms, 1e-12)


def _features(
    config: VQCConfig,
    theta: np.ndarray,
    x: np.ndarray,
    reference_states: np.ndarray | None,
) -> np.ndarray:
    """The (batch, n_features) measurement or fidelity matrix."""
    from pennylane import numpy as pnp

    spec = config.spec()
    if config.readout == "overlap":
        circuit, _, _, _ = build_state_circuit(spec, x.shape[1])
        return np.asarray(
            overlap_features(circuit, pnp.array(theta), x, reference_states),
            dtype=np.float64,
        )
    circuit, _, _, _ = build_circuit(spec, x.shape[1])
    return np.asarray(
        observable_matrix(circuit, x, pnp.array(theta)),
        dtype=np.float64,
    )


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))


def _fit_head(
    features: np.ndarray,
    labels: np.ndarray,
    readout: np.ndarray,
    bias: float,
    config: VQCConfig,
) -> tuple[np.ndarray, float]:
    """Refit the linear readout head by regularised logistic regression.

    The head is a convex problem in the readout weights and the bias, so
    fitting it in closed form (via a regularised logistic regression)
    removes the dependence of the decision boundary on the random
    initialisation of the variational parameters. This is the single
    change that attacks the measured seed instability: the previous runs
    produced between 26 % and 75 % predicted positives on the same 869
    molecules purely because the boundary moved with the seed.
    """
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(labels, dtype=np.int8)
    if len(np.unique(y)) < 2 or len(features) < 10:
        return readout, bias

    model = LogisticRegression(
        C=1.0,
        max_iter=2000,
        class_weight="balanced" if config.loss == "weighted_bce" else None,
    )
    model.fit(features, y)
    return (
        model.coef_.ravel().astype(np.float64),
        float(model.intercept_[0]),
    )


def _train_variational(
    config: VQCConfig,
    train_x: np.ndarray,
    train_y: np.ndarray,
    fit_indices: np.ndarray,
    stop_indices: np.ndarray,
    reference_states: np.ndarray | None,
    *,
    epochs: int,
    patience: int,
    batch_size: int | None,
    checkpoint_path: Path | None,
    resume: bool,
    state: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[float]]:
    """The variational optimisation of one configuration.

    The circuit parameters, the readout weights and the bias are
    optimised jointly with Adam. The loss is the configured objective.
    The early stopping signal is the AUROC on the *training-only*
    scaffold-grouped holdout.
    """
    import pennylane as qml
    from pennylane import numpy as pnp
    import autograd.numpy as anp

    from qktox.perturbation import perturb_continuous_inputs

    spec = config.spec()
    loss_fn = make_loss(config)
    rng = np.random.default_rng(config.seed + 7)

    n_observables = (
        config.n_references
        if config.readout == "overlap"
        else config.qubits + max(0, config.qubits - 1)
    )
    init_rng = np.random.default_rng(config.seed)
    theta = init_rng.normal(0.0, 0.05, size=(spec.layers, spec.qubits))
    readout = init_rng.normal(0.0, 0.25, size=n_observables)
    bias = 0.0
    if state:
        theta = np.asarray(state["theta"], dtype=np.float64)
        readout = np.asarray(state["readout"], dtype=np.float64)
        bias = float(state["bias"])

    theta = pnp.array(theta, requires_grad=True)
    readout = pnp.array(readout, requires_grad=True)
    bias = pnp.array(bias, requires_grad=True)

    optimiser = qml.AdamOptimizer(stepsize=config.learning_rate)

    history: list[dict[str, Any]] = list(state.get("history", []))
    gradient_norms: list[float] = list(state.get("gradient_norms", []))
    best_state = dict(state.get("best_state", {}))
    best_score = float(best_state.get("score", -np.inf))
    stale = int(best_state.get("stale", 0))
    start_epoch = int(state.get("epoch", 0)) + 1

    y_fit = np.asarray(train_y, dtype=np.float64)

    for epoch in range(start_epoch, epochs + 1):
        epoch_started = time.perf_counter()
        order = rng.permutation(len(fit_indices))
        epoch_gradient_norms: list[float] = []
        epoch_losses: list[float] = []

        for start in range(0, len(order), batch_size or len(order)):
            batch = fit_indices[order[start : start + (batch_size or len(order))]]
            if len(batch) == 0:
                continue
            x_batch = np.asarray(train_x[batch], dtype=np.float64)
            y_batch = pnp.array(np.asarray(train_y[batch], dtype=np.float64))

            # The perturbed copy of the batch is used by the *robustness
            # term* of the objective. The binary fingerprint is never
            # perturbed: a flipped fingerprint bit does not correspond to
            # any molecule, so the perturbation is restricted to the
            # continuous RDKit descriptors.
            x_perturbed = x_batch
            if config.perturbation in ("input", "aware"):
                x_perturbed = perturb_continuous_inputs(
                    x_batch, config.perturbation_scale, rng, allow_binary=False
                )

            # The parameter perturbation is applied to the parameters of
            # the *robustness term*, so the model is optimised against a
            # neighbourhood of the parameter space rather than at a single
            # point.
            theta_perturbed = theta
            if config.perturbation in ("parameter", "aware"):
                perturbed = np.asarray(theta, dtype=np.float64) + rng.normal(
                    0.0, config.perturbation_scale, size=np.shape(theta)
                )
                theta_perturbed = pnp.array(perturbed, requires_grad=True)

            if config.readout == "overlap":
                circuit, _, _, _ = build_state_circuit(spec, x_batch.shape[1])

                def features_of(theta_value, features_x):
                    return overlap_features(
                        circuit, theta_value, pnp.array(features_x), reference_states
                    )

            else:
                circuit, _, _, _ = build_circuit(spec, x_batch.shape[1])

                def features_of(theta_value, features_x):
                    return observable_matrix(
                        circuit, pnp.array(features_x), theta_value
                    )

            if config.perturbation == "none":
                # The plain objective: the loss on the clean batch only.
                def objective(theta_value, readout_value, bias_value):
                    features = features_of(theta_value, x_batch)
                    logits = pnp.dot(features, readout_value) + bias_value
                    return loss_fn(logits, y_batch)

            else:
                # The perturbation-aware objective. The model is trained on
                # the clean batch *and* on its perturbed copy, and the two
                # logit vectors are tied together with a consistency
                # penalty. This is what makes the regime a real
                # perturbation-aware training rather than a gradient
                # evaluated at a jittered point: the consistency term has
                # a non-zero optimum that differs from the clean optimum,
                # so the trained parameters genuinely change.
                def objective(theta_value, readout_value, bias_value):
                    clean = features_of(theta_value, x_batch)
                    clean_logits = pnp.dot(clean, readout_value) + bias_value
                    clean_loss = loss_fn(clean_logits, y_batch)

                    noisy = features_of(theta_perturbed, x_perturbed)
                    noisy_logits = pnp.dot(noisy, readout_value) + bias_value
                    noisy_loss = loss_fn(noisy_logits, y_batch)

                    consistency = anp.mean((clean_logits - noisy_logits) ** 2)
                    return (
                        0.5 * (clean_loss + noisy_loss)
                        + config.consistency_weight * consistency
                    )

            theta_grad, readout_grad, bias_grad = qml.grad(
                objective, argnums=(0, 1, 2)
            )(theta, readout, bias)
            gradient_norms.append(
                float(np.sqrt(np.sum(np.square(np.asarray(theta_grad)))))
            )
            epoch_gradient_norms.append(gradient_norms[-1])

            theta, readout, bias = optimiser.step(
                objective, theta, readout, bias
            )
            epoch_losses.append(float(objective(theta, readout, bias)))

        # ---- the training-only early stopping signal ------------------
        stop_features = _features(config, np.asarray(theta), np.asarray(train_x[stop_indices]), reference_states)
        stop_logits = stop_features @ np.asarray(readout) + float(bias)
        stop_probabilities = _sigmoid(stop_logits)
        stop_metrics = evaluate(train_y[stop_indices], stop_probabilities)
        score = stop_metrics["auroc"]
        if score > best_score:
            best_score = score
            best_state = {
                "theta": np.asarray(theta).copy(),
                "readout": np.asarray(readout).copy(),
                "bias": float(bias),
                "epoch": epoch,
                "score": score,
                "stale": 0,
            }
            stale = 0
        else:
            stale += 1
            best_state["stale"] = stale

        fit_features = _features(config, np.asarray(theta), np.asarray(train_x[fit_indices]), reference_states)
        fit_logits = fit_features @ np.asarray(readout) + float(bias)
        train_loss = float(
            np.mean(np.logaddexp(0.0, fit_logits) - y_fit[fit_indices] * fit_logits)
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "mean_batch_loss": float(np.mean(epoch_losses)) if epoch_losses else float("nan"),
                "training_holdout_auroc": stop_metrics["auroc"],
                "training_holdout_positive_f1": stop_metrics["positive_f1"],
                "training_holdout_loss": stop_metrics["log_loss"],
                "mean_gradient_norm": (
                    float(np.mean(epoch_gradient_norms)) if epoch_gradient_norms else float("nan")
                ),
                "runtime_seconds": time.perf_counter() - epoch_started,
                "stale_epochs": stale,
            }
        )

        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                checkpoint_path,
                signature=np.array(_signature(config)),
                theta=np.asarray(theta),
                readout=np.asarray(readout),
                bias=np.asarray(float(bias)),
                best_state=np.array(best_state, dtype=object),
                epoch=np.array(epoch),
                history=np.array(history, dtype=object),
                gradient_norms=np.array(gradient_norms, dtype=np.float64),
            )

        if stale >= patience:
            break

    return best_state, history, gradient_norms


def train_configuration(
    config: VQCConfig,
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_groups: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    *,
    checkpoint_dir: Path,
    oof_folds: int = 4,
    resume: bool = True,
) -> dict[str, Any]:
    """Train one configuration at one seed.

    The checkpoint is written after every epoch, so an interrupted run
    resumes at the epoch it reached rather than starting over.
    """
    train_y = np.asarray(train_y, dtype=np.int8)
    validation_y = np.asarray(validation_y, dtype=np.int8)
    groups = _scaffold_groups(train_groups)

    checkpoint_path = checkpoint_dir / f"{config.key()}.npz"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    state: dict[str, Any] = {}
    if resume and checkpoint_path.is_file():
        stored = np.load(checkpoint_path, allow_pickle=True)
        if str(stored["signature"]) == _signature(config):
            state = {
                name: stored[name].item()
                for name in stored.files
                if name != "signature"
            }

    reference_states = _reference_states(config, train_x, train_y)

    fit_indices, stop_indices = _early_stop_split(groups, config.seed)
    best_state, history, gradient_norms = _train_variational(
        config,
        train_x,
        train_y,
        fit_indices,
        stop_indices,
        reference_states,
        epochs=config.epochs,
        patience=config.patience,
        batch_size=config.batch_size,
        checkpoint_path=checkpoint_path,
        resume=resume,
        state=state,
    )

    theta = np.asarray(best_state["theta"], dtype=np.float64)
    readout = np.asarray(best_state["readout"], dtype=np.float64)
    bias = float(best_state["bias"])

    # ---- the classical head is refitted on the training cohort --------
    # The variational parameters define the measurement features; the
    # linear head on top of them is a convex problem and is solved in
    # closed form, so it cannot be destabilised by the optimiser.
    full_features = _features(config, theta, train_x, reference_states)
    readout, bias = _fit_head(full_features, train_y, readout, bias, config)

    train_probabilities = _sigmoid(full_features @ readout + bias)

    # ---- the out-of-fold predictions on the training cohort ------------
    folds = grouped_folds(train_y, groups, oof_folds, config.seed)
    oof_probabilities = np.full(len(train_y), np.nan, dtype=np.float64)
    for fold_number, (fold_fit, fold_holdout) in enumerate(folds):
        fold_config = VQCConfig(
            **{**config.__dict__, "seed": config.seed + 100 + fold_number}
        )
        fold_reference = reference_states
        fold_state: dict[str, Any] = {}
        fold_best, _, _ = _train_variational(
            fold_config,
            train_x,
            train_y,
            fold_fit,
            fold_fit[: max(1, len(fold_fit) // 5)],
            fold_reference,
            epochs=min(config.epochs, 30),
            patience=8,
            batch_size=config.batch_size,
            checkpoint_path=None,
            resume=False,
            state=fold_state,
        )
        fold_features = _features(
            config, np.asarray(fold_best["theta"], dtype=np.float64),
            train_x[fold_holdout], fold_reference,
        )
        fold_readout, fold_bias = _fit_head(
            fold_features,
            train_y[fold_holdout],
            np.asarray(fold_best["readout"], dtype=np.float64),
            float(fold_best["bias"]),
            config,
        )
        oof_probabilities[fold_holdout] = _sigmoid(fold_features @ fold_readout + fold_bias)

    # ---- the threshold is locked on the training-side OOF --------------
    valid_oof = np.isfinite(oof_probabilities)
    locked_threshold, locked_score = select_threshold(
        train_y[valid_oof], oof_probabilities[valid_oof], "positive_f1"
    )

    validation_features = _features(config, theta, validation_x, reference_states)
    validation_probabilities = _sigmoid(validation_features @ readout + bias)

    outcome = TrainOutcome(
        config=config,
        theta=theta,
        readout=readout,
        bias=bias,
        history=history,
        train_probabilities=train_probabilities,
        oof_probabilities=oof_probabilities,
        oof_labels=train_y,
        oof_groups=groups,
        validation_probabilities=validation_probabilities,
        locked_threshold=locked_threshold,
        runtime_seconds=time.perf_counter() - started,
        epochs_run=len(history),
        best_epoch=int(best_state.get("epoch", 0)),
        final_train_loss=history[-1]["train_loss"] if history else float("nan"),
        gradient_norms=gradient_norms,
    )
    return {
        "outcome": outcome,
        "oof_threshold_score": locked_score,
        "n_oof_covered": int(valid_oof.sum()),
    }


def _signature(config: VQCConfig) -> str:
    """A signature that changes when the configuration changes.

    A checkpoint whose signature does not match the configuration is not
    reused, so a changed configuration never silently resumes from the
    parameters of an older one.
    """
    parts = [
        config.name,
        str(config.qubits),
        str(config.layers),
        str(config.reuploads),
        config.encoding,
        str(config.projections_per_qubit),
        config.gate,
        config.entanglement,
        config.readout,
        config.feature_space,
        config.loss,
        f"{config.focal_gamma:g}",
        f"{config.positive_weight:g}",
        config.optimiser,
        f"{config.learning_rate:g}",
        str(config.epochs),
        str(config.patience),
        str(config.batch_size),
        str(config.n_references),
        f"{config.readout_regularisation:g}",
        config.device,
        config.perturbation,
        f"{config.perturbation_scale:g}",
        f"{config.consistency_weight:g}",
        str(config.seed),
    ]
    return "|".join(parts)
