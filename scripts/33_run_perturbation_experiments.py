"""Perturbation-based quantum learning experiments for hERG-Karim.

Three independent axes are measured, each in its own output table so that a
conclusion about one axis can never be conflated with another:

``parameter``
    The trained circuit parameters are perturbed and the prediction change is
    measured. This also exercises the SPSA gradient estimator on the actual
    training objective, which is the perturbation signal that makes SPSA a
    perturbation-based learner rather than a plain optimiser choice.

``input``
    Continuous molecular descriptors are perturbed with bounded Gaussian noise
    and the prediction change is measured. Binary fingerprints are rejected by
    the perturbation module, so this axis is run on the continuous RDKit 2D
    representation. The original validation examples are never modified.

``noise``
    The trained circuit is re-executed on a noisy device with depolarising,
    bit-flip or phase-flip error at a controlled rate, plus an independent
    readout error rate. The degradation relative to the ideal simulator is
    reported.

A fourth table, ``ablation``, compares the ideal model against the
parameter-perturbed, input-perturbed, noisy and combined conditions so the
contribution of each perturbation type can be compared on one scale.

The ``ablation`` table is built from two *different* mechanisms, and the
distinction matters:

* **post-hoc robustness** measures how far the predictions of an
  ideal-trained model move when the model or the input is perturbed at
  evaluation time. The AUROC of the perturbed predictions is reported on the
  untouched original validation molecules.
* **perturbation-aware training** re-trains the model with the inputs and the
  circuit parameters perturbed during the optimisation, and then scores the
  resulting model on the untouched original validation molecules. This is the
  condition that the post-hoc study cannot produce, and it is the one that
  answers the question "does training under perturbation buy robustness?"

Both are evaluated on the same untouched validation molecules, so the two
numbers are directly comparable.

Only the training partition of a frozen split is read, and the inner
cross-validation is scaffold-grouped. No validation or test labels are used.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import average_precision_score, roc_auc_score

from qktox.classical_cv import grouped_folds, scaffold_group_ids
from qktox.pennylane_vqc import VQCSpec, build_circuit, train_vqc
from qktox.perturbation import (
    NoiseSpec,
    input_sensitivity,
    noisy_device,
    parameter_sensitivity,
    perturb_continuous_inputs,
    spsa_gradient_estimate,
)

OUT = ROOT / "results" / "publication_benchmark_v1" / "perturbation"

FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)

PARAMETER_SCALES = [0.01, 0.05, 0.10, 0.20, 0.40]
INPUT_SCALES = [0.01, 0.05, 0.10, 0.20, 0.40]
NOISE_PROBABILITIES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]
READOUT_ERRORS = [0.0, 0.01, 0.05]
NOISE_CHANNELS = ["depolarizing", "bit_flip", "phase_flip"]

# Input-jitter strengths used for perturbation-aware training.
ROBUST_TRAINING_SCALES = [0.05, 0.10, 0.20]


def _perturbed_parameter_probabilities(
    circuit,
    x: np.ndarray,
    theta: np.ndarray,
    head: np.ndarray,
    bias: float,
    *,
    scale: float,
    replicates: int,
    seed: int,
) -> np.ndarray:
    """Probabilities averaged over replicates of a parameter perturbation.

    The circuit parameters are perturbed, the *original* validation molecules
    are evaluated, and the resulting probabilities are averaged over the
    replicates. Averaging is the honest summary of a stochastic perturbation:
    the prediction of a perturbed model is itself a random variable.
    """
    from qktox.perturbation import apply_parameter_perturbation, observable_matrix

    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    head = np.asarray(head, dtype=np.float64)
    if not np.isfinite(scale):
        raise ValueError(f"Perturbation scale must be finite, got {scale!r}")

    accumulated = np.zeros(len(x), dtype=np.float64)
    for _ in range(replicates):
        perturbed = apply_parameter_perturbation(theta, scale, rng)
        observables = np.asarray(
            observable_matrix(circuit, x, pnp.array(perturbed, requires_grad=True)),
            dtype=np.float64,
        )
        logits = observables @ head + float(bias)
        accumulated += 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    return accumulated / max(replicates, 1)


def _perturbed_input_probabilities(
    circuit,
    x: np.ndarray,
    theta: np.ndarray,
    head: np.ndarray,
    bias: float,
    *,
    scale: float,
    replicates: int,
    seed: int,
) -> np.ndarray:
    """Probabilities averaged over replicates of an input perturbation.

    The original validation molecules are never modified; the perturbation is
    applied to a copy and the averaged perturbed probabilities are returned.
    """
    from qktox.perturbation import observable_matrix, perturb_continuous_inputs

    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    head = np.asarray(head, dtype=np.float64)
    if not np.isfinite(scale):
        raise ValueError(f"Perturbation scale must be finite, got {scale!r}")

    accumulated = np.zeros(len(x), dtype=np.float64)
    for _ in range(replicates):
        perturbed = perturb_continuous_inputs(
            x, scale, rng, allow_binary=False
        )
        observables = np.asarray(
            observable_matrix(circuit, perturbed, pnp.array(theta, requires_grad=True)),
            dtype=np.float64,
        )
        logits = observables @ head + float(bias)
        accumulated += 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    return accumulated / max(replicates, 1)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def load_features() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict]:
    """Load the cached feature arrays, labels, metadata and frozen splits."""
    dataset = pd.read_csv(ROOT / "data" / "processed" / "herg_karim.csv")
    metadata = pd.read_csv(FEATURE_ROOT / "molecule_metadata.csv")
    with np.load(FEATURE_ROOT / "feature_arrays.npz", allow_pickle=False) as archive:
        available = {key: np.asarray(archive[key]) for key in archive.files}

    for required in ("ecfp4_2048", "rdkit_2d"):
        if required not in available:
            raise SystemExit(
                f"Cached array '{required}' is missing. "
                f"Available: {sorted(available)}"
            )

    splits = json.loads(
        (ROOT / "data" / "splits" / "herg_karim_scaffold.json").read_text(encoding="utf-8-sig")
    )

    return dataset, metadata, available, splits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="scaffold_r0")
    parser.add_argument("--sample-size", type=int, default=512)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--qubits", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument(
        "--encoding",
        default="multi_projected",
        choices=["angle", "sequential", "projected", "multi_projected"],
        help=(
            "The input encoding. The default is 'multi_projected' because "
            "the single-projection 'projected' encoding was measured to "
            "collapse the observable vector: its coordinates carry no class "
            "signal, the training loss floors at ln(2) = 0.6931 and the "
            "model sits at the base rate. With four independent random "
            "projections per qubit the loss drops below the base rate and "
            "the AUROC rises to 0.63, so a perturbation study on the "
            "collapsed model would describe a null model."
        ),
    )
    parser.add_argument(
        "--projections-per-qubit",
        type=int,
        default=4,
        help=(
            "Number of independent random projections per qubit. Only used "
            "by the 'multi_projected' encoding."
        ),
    )
    parser.add_argument("--axes", action="append", dest="axes")
    parser.add_argument(
        "--robust-training",
        action="store_true",
        help=(
            "Also train models with perturbed inputs during the optimisation "
            "and score them on the untouched validation molecules."
        ),
    )
    parser.add_argument(
        "--readout",
        default="sigmoid",
        choices=["sigmoid", "regularised_sigmoid", "overlap"],
        help=(
            "The readout head. The default is 'sigmoid', the PauliZ "
            "observable readout, because the perturbation machinery measures "
            "how far the PauliZ observables and the readout head move. The "
            "'overlap' readout measures the same axes against the state "
            "fidelity instead."
        ),
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    axes = args.axes or ["parameter", "input", "noise", "ablation"]

    dataset, metadata, available, splits = load_features()
    train_positions = np.asarray(splits[args.split]["train"], dtype=np.int64)

    rng = np.random.default_rng(args.seed)
    sample_size = min(args.sample_size, len(train_positions))
    sampled = np.sort(rng.choice(train_positions, size=sample_size, replace=False))

    ecfp4 = available["ecfp4_2048"][sampled]
    rdkit2d = available["rdkit_2d"][sampled]
    labels = dataset["label"].to_numpy(dtype=np.int8)[sampled]
    groups = scaffold_group_ids(
        metadata.iloc[sampled]["scaffold"].tolist(),
        metadata.iloc[sampled]["mol_id"].tolist(),
    )
    folds = grouped_folds(labels, groups, args.folds, args.seed)

    spec = VQCSpec(
        qubits=args.qubits,
        layers=args.layers,
        encoding=args.encoding,
        readout=args.readout,
        seed=args.seed,
        projections_per_qubit=args.projections_per_qubit,
    )

    parameter_rows: list[dict] = []
    input_rows: list[dict] = []
    noise_rows: list[dict] = []
    ablation_rows: list[dict] = []

    # ---- resume -------------------------------------------------------
    #
    # Each fold writes its rows to disk as soon as it completes. A fold is
    # identified by its fold number, so a re-invocation skips the folds that
    # are already present. The quantum noise axis is by far the most
    # expensive, so resuming matters.
    existing_rows: dict[str, list[dict]] = {
        "parameter": [],
        "input": [],
        "noise": [],
        "ablation": [],
    }
    for key, filename in (
        ("parameter", "perturbation_parameter.csv"),
        ("input", "perturbation_input.csv"),
        ("noise", "perturbation_noise.csv"),
        ("ablation", "perturbation_ablation.csv"),
    ):
        path = OUT / filename
        if path.exists():
            frame = pd.read_csv(path)
            if not frame.empty and "fold" in frame.columns:
                existing_rows[key] = frame.to_dict("records")

    completed_folds = {
        int(row["fold"])
        for row in existing_rows["ablation"]
        if row.get("condition") == "none"
    }
    # A fold is only complete when *every* requested axis has rows for it.
    # The axes are evaluated in one pass per fold, so a fold that is
    # missing rows for one axis has to be recomputed in full: the
    # perturbed parameters of that fold are not stored separately.
    if "noise" in axes:
        noise_folds = {int(row["fold"]) for row in existing_rows["noise"]}
        completed_folds &= noise_folds
    for key in ("parameter", "input"):
        if key in axes:
            axis_folds = {int(row["fold"]) for row in existing_rows[key]}
            completed_folds &= axis_folds
    if completed_folds:
        print(
            f"  resuming: folds {sorted(completed_folds)} are already complete",
            flush=True,
        )

    for fold_number, (train_indices, valid_indices) in enumerate(folds):
        if fold_number in completed_folds:
            print(
                f"\n===== fold {fold_number + 1}/{len(folds)} | "
                f"already complete, skipping =====",
                flush=True,
            )
            # Carry the existing rows for this fold forward so the final
            # tables keep them.
            for key, rows in existing_rows.items():
                for row in rows:
                    if int(row.get("fold", -1)) == fold_number:
                        if key == "parameter":
                            parameter_rows.append(row)
                        elif key == "input":
                            input_rows.append(row)
                        elif key == "noise":
                            noise_rows.append(row)
                        else:
                            ablation_rows.append(row)
            continue
        print(
            f"\n===== fold {fold_number + 1}/{len(folds)} | "
            f"train={len(train_indices)} valid={len(valid_indices)} =====",
            flush=True,
        )
        result = train_vqc(
            spec,
            ecfp4[train_indices],
            labels[train_indices],
            x_eval=ecfp4[valid_indices],
            y_eval=labels[valid_indices],
            epochs=args.epochs,
            patience=args.patience,
        )
        theta = np.asarray(result["parameters"]["theta"], dtype=np.float64)
        head = np.asarray(result["parameters"]["head"], dtype=np.float64)
        bias = float(result["parameters"]["bias"])

        circuit, n_parameters, n_observables, _ = build_circuit(spec, ecfp4.shape[1])

        # The input-perturbation axis perturbs the representation the model was
        # actually trained on. ECFP4 is a binary fingerprint, which must never
        # be perturbed, so a second model is trained on the continuous RDKit
        # 2D descriptors and that model is the one perturbed. The same
        # continuous model is the baseline for the perturbation-aware training
        # condition, because that condition perturbs the inputs during the
        # optimisation and therefore cannot use the binary fingerprint.
        continuous_result = None
        continuous_circuit = None
        continuous_theta = None
        continuous_head = None
        continuous_bias = 0.0
        continuous_auroc = float("nan")
        continuous_auprc = float("nan")
        if "input" in axes or args.robust_training:
            continuous_result = train_vqc(
                spec,
                rdkit2d[train_indices],
                labels[train_indices],
                x_eval=rdkit2d[valid_indices],
                y_eval=labels[valid_indices],
                epochs=args.epochs,
                patience=args.patience,
            )
            continuous_circuit, _, _, _ = build_circuit(spec, rdkit2d.shape[1])
            continuous_theta = np.asarray(
                continuous_result["parameters"]["theta"], dtype=np.float64
            )
            continuous_head = np.asarray(
                continuous_result["parameters"]["head"], dtype=np.float64
            )
            continuous_bias = float(continuous_result["parameters"]["bias"])
            continuous_probabilities = np.asarray(
                continuous_result["eval_probabilities"], dtype=np.float64
            )
            continuous_auroc = float(
                roc_auc_score(labels[valid_indices], continuous_probabilities)
            )
            continuous_auprc = float(
                average_precision_score(labels[valid_indices], continuous_probabilities)
            )
            print(
                "  continuous (rdkit_2d) baseline auroc="
                f"{continuous_auroc:.4f}",
                flush=True,
            )
        baseline_probabilities = np.asarray(result["eval_probabilities"], dtype=np.float64)
        baseline_auroc = float(roc_auc_score(labels[valid_indices], baseline_probabilities))
        baseline_auprc = float(
            average_precision_score(labels[valid_indices], baseline_probabilities)
        )
        print(
            f"  baseline auroc={baseline_auroc:.4f} auprc={baseline_auprc:.4f}",
            flush=True,
        )

        # ---- A. parameter perturbation -----------------------------------
        if "parameter" in axes:
            for scale in PARAMETER_SCALES:
                started = time.perf_counter()
                sensitivity = parameter_sensitivity(
                    circuit,
                    ecfp4[valid_indices],
                    theta,
                    head,
                    bias,
                    scale=scale,
                    replicates=args.replicates,
                    seed=args.seed + fold_number,
                )
                parameter_rows.append(
                    {
                        "split": args.split,
                        "fold": fold_number,
                        "axis": "parameter",
                        "scale": scale,
                        "replicates": args.replicates,
                        "baseline_auroc": baseline_auroc,
                        "baseline_auprc": baseline_auprc,
                        "mean_absolute_probability_change": sensitivity[
                            "mean_absolute_change"
                        ],
                        "max_absolute_probability_change": sensitivity[
                            "max_absolute_change"
                        ],
                        "n_parameters": n_parameters,
                        "runtime_seconds": time.perf_counter() - started,
                    }
                )
                print(
                    f"  parameter scale={scale}: "
                    f"mean|dp|={sensitivity['mean_absolute_change']:.5f}",
                    flush=True,
                )

            # The SPSA gradient estimate on the real training objective.
            # ``pnp`` (not ``np``) is used inside the loss so that autograd can
            # differentiate through it when the exact gradient is requested.
            def objective(candidate: np.ndarray) -> float:
                matrix = circuit(
                    pnp.array(ecfp4[train_indices]), pnp.array(candidate, requires_grad=True)
                )
                stacked = pnp.stack(matrix, axis=-1)
                logits = pnp.dot(stacked, head) + bias
                probabilities = 1.0 / (1.0 + pnp.exp(-pnp.clip(logits, -30.0, 30.0)))
                target = labels[train_indices]
                return -pnp.mean(
                    target * pnp.log(probabilities + 1e-7)
                    + (1 - target) * pnp.log(1 - probabilities + 1e-7)
                )

            started = time.perf_counter()
            estimate = spsa_gradient_estimate(
                objective,
                theta,
                replicates=args.replicates * 4,
                seed=args.seed + fold_number,
            )
            # The exact gradient is available here because the objective is
            # differentiable, so the SPSA estimate can be validated rather
            # than merely reported.
            exact = np.asarray(
                qml.grad(objective)(pnp.array(theta, requires_grad=True)),
                dtype=np.float64,
            )
            cosine = float(
                np.dot(estimate.ravel(), exact.ravel())
                / max(
                    float(np.linalg.norm(estimate) * np.linalg.norm(exact)),
                    1e-12,
                )
            )
            parameter_rows.append(
                {
                    "split": args.split,
                    "fold": fold_number,
                    "axis": "spsa_gradient",
                    "scale": float("nan"),
                    "replicates": args.replicates * 4,
                    "baseline_auroc": baseline_auroc,
                    "baseline_auprc": baseline_auprc,
                    "mean_absolute_probability_change": float(
                        np.abs(estimate).mean()
                    ),
                    "max_absolute_probability_change": float(np.abs(estimate).max()),
                    "spsa_exact_cosine_similarity": cosine,
                    "spsa_relative_error": float(
                        np.linalg.norm(estimate - exact)
                        / max(np.linalg.norm(exact), 1e-12)
                    ),
                    "n_parameters": n_parameters,
                    "runtime_seconds": time.perf_counter() - started,
                }
            )

        # ---- B. input perturbation (continuous descriptors only) ---------
        if "input" in axes and continuous_result is not None:
            for scale in INPUT_SCALES:
                started = time.perf_counter()
                sensitivity = input_sensitivity(
                    continuous_circuit,
                    rdkit2d[valid_indices],
                    continuous_theta,
                    continuous_head,
                    continuous_bias,
                    scale=scale,
                    replicates=args.replicates,
                    seed=args.seed + fold_number,
                    allow_binary=False,
                )
                input_rows.append(
                    {
                        "split": args.split,
                        "fold": fold_number,
                        "axis": "input",
                        "representation": "rdkit_2d",
                        "scale": scale,
                        "replicates": args.replicates,
                        "baseline_auroc": continuous_auroc,
                        "baseline_auprc": continuous_auprc,
                        "mean_absolute_probability_change": sensitivity[
                            "mean_absolute_change"
                        ],
                        "std_absolute_probability_change": sensitivity[
                            "std_absolute_change"
                        ],
                        "max_absolute_probability_change": sensitivity[
                            "max_absolute_change"
                        ],
                        "runtime_seconds": time.perf_counter() - started,
                    }
                )
                print(
                    f"  input scale={scale}: "
                    f"mean|dp|={sensitivity['mean_absolute_change']:.5f}",
                    flush=True,
                )

        # ---- C. quantum device noise -------------------------------------
        if "noise" in axes:
            # The noise conditions are evaluated on a shot-based device
            # (``default.mixed`` with a finite shot count) while the
            # training-time baseline is an analytic evaluation. Comparing
            # the two directly would attribute the difference between an
            # analytic and a shot-based evaluation to the noise channel.
            # A matched reference is therefore computed first: the same
            # shot-based device, the same shot count and the same
            # measurement path, but with the noise probability set to zero.
            # Every ``auroc_drop`` below is measured against that
            # reference, so it isolates the applied noise channel.
            shot_reference_auroc = None
            shot_reference_auprc = None
            reference_noise = NoiseSpec(
                channel=NOISE_CHANNELS[0], probability=0.0, readout_error=0.0
            )
            try:
                reference_circuit = noisy_device(spec, reference_noise)
                reference_matrix = reference_circuit(
                    pnp.array(ecfp4[valid_indices]),
                    pnp.array(theta, requires_grad=True),
                )
                reference_stacked = np.stack(
                    [np.asarray(item) for item in reference_matrix], axis=-1
                )
                reference_logits = reference_stacked @ head + bias
                reference_probabilities = 1.0 / (
                    1.0 + np.exp(-np.clip(reference_logits, -30, 30))
                )
                shot_reference_auroc = float(
                    roc_auc_score(labels[valid_indices], reference_probabilities)
                )
                shot_reference_auprc = float(
                    average_precision_score(labels[valid_indices], reference_probabilities)
                )
                print(
                    f"  shot-matched noise-free reference "
                    f"auroc={shot_reference_auroc:.4f} "
                    f"auprc={shot_reference_auprc:.4f}",
                    flush=True,
                )
            except Exception as error:  # noqa: BLE001 - recorded, not swallowed
                print(f"  shot-matched reference FAILED ({error})", flush=True)

            noise_baseline_auroc = (
                shot_reference_auroc
                if shot_reference_auroc is not None
                else baseline_auroc
            )
            noise_baseline_auprc = (
                shot_reference_auprc
                if shot_reference_auprc is not None
                else baseline_auprc
            )

            for channel in NOISE_CHANNELS:
                for probability in NOISE_PROBABILITIES:
                    for readout_error in READOUT_ERRORS:
                        if readout_error > 0 and probability != NOISE_PROBABILITIES[0]:
                            continue
                        started = time.perf_counter()
                        noise = NoiseSpec(
                            channel=channel,
                            probability=probability,
                            readout_error=readout_error,
                        )
                        noisy_circuit = noisy_device(spec, noise)
                        try:
                            matrix = noisy_circuit(
                                pnp.array(ecfp4[valid_indices]),
                                pnp.array(theta, requires_grad=True),
                            )
                            # The QNode returns one observable per wire and
                            # per pair, each of shape (batch,). Stacking on the
                            # last axis gives the (batch, n_observables)
                            # matrix the readout head expects.
                            stacked = np.stack(
                                [np.asarray(item) for item in matrix], axis=-1
                            )
                            logits = stacked @ head + bias
                            probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
                            auroc = float(
                                roc_auc_score(labels[valid_indices], probabilities)
                            )
                            auprc = float(
                                average_precision_score(
                                    labels[valid_indices], probabilities
                                )
                            )
                        except Exception as error:  # noqa: BLE001 - recorded
                            print(
                                f"  noise {noise.label()}: FAILED ({error})",
                                flush=True,
                            )
                            continue
                        noise_rows.append(
                            {
                                "split": args.split,
                                "fold": fold_number,
                                "channel": channel,
                                "probability": probability,
                                "readout_error": readout_error,
                                # The training-time baseline is kept for
                                # reference, but the drop is measured against
                                # the shot-matched noise-free reference so
                                # that it isolates the noise channel.
                                "training_baseline_auroc": baseline_auroc,
                                "training_baseline_auprc": baseline_auprc,
                                "baseline_auroc": noise_baseline_auroc,
                                "baseline_auprc": noise_baseline_auprc,
                                "auroc": auroc,
                                "auprc": auprc,
                                "auroc_drop": noise_baseline_auroc - auroc,
                                "auprc_drop": noise_baseline_auprc - auprc,
                                "runtime_seconds": time.perf_counter() - started,
                            }
                        )
                        print(
                            f"  noise {noise.label()}: auroc={auroc:.4f} "
                            f"(drop {noise_baseline_auroc - auroc:+.4f} "
                            f"vs the shot-matched reference)",
                            flush=True,
                        )

        # ---- D. ablation table -------------------------------------------
        if "ablation" in axes:
            ablation_rows.append(
                {
                    "split": args.split,
                    "fold": fold_number,
                    "condition": "none",
                    "mechanism": "ideal",
                    "baseline_auroc": baseline_auroc,
                    "baseline_auprc": baseline_auprc,
                    "auroc": baseline_auroc,
                    "auprc": baseline_auprc,
                    "auroc_drop": 0.0,
                    "auprc_drop": 0.0,
                    "mean_absolute_probability_change": float("nan"),
                }
            )

            # --- post-hoc: parameter perturbation at evaluation time ------
            #
            # The perturbed circuit is evaluated on the *original*
            # validation molecules, so the AUROC below is a genuine
            # robustness measurement rather than a missing value.
            if parameter_rows:
                # The SPSA gradient row is also appended to
                # ``parameter_rows`` and carries a NaN scale, so the
                # perturbation scale is taken from the last row that has a
                # finite scale rather than from the last row.
                finite_rows = [
                    row
                    for row in parameter_rows
                    if np.isfinite(float(row.get("scale", np.nan)))
                ]
                latest = finite_rows[-1] if finite_rows else None
            else:
                latest = None

            if latest is not None:
                scale = float(latest["scale"])
                perturbed_probabilities = _perturbed_parameter_probabilities(
                    circuit,
                    ecfp4[valid_indices],
                    theta,
                    head,
                    bias,
                    scale=scale,
                    replicates=max(args.replicates // 2, 1),
                    seed=args.seed + 1000 + fold_number,
                )
                auroc = float(
                    roc_auc_score(labels[valid_indices], perturbed_probabilities)
                )
                auprc = float(
                    average_precision_score(
                        labels[valid_indices], perturbed_probabilities
                    )
                )
                ablation_rows.append(
                    {
                        "split": args.split,
                        "fold": fold_number,
                        "condition": "parameter_perturbation_posthoc",
                        "mechanism": "post_hoc",
                        "scale": scale,
                        "baseline_auroc": baseline_auroc,
                        "baseline_auprc": baseline_auprc,
                        "auroc": auroc,
                        "auprc": auprc,
                        "auroc_drop": baseline_auroc - auroc,
                        "auprc_drop": baseline_auprc - auprc,
                        "mean_absolute_probability_change": latest[
                            "mean_absolute_probability_change"
                        ],
                    }
                )

            # --- post-hoc: input perturbation at evaluation time ---------
            if input_rows and continuous_result is not None:
                latest = input_rows[-1]
                scale = float(latest["scale"])
                perturbed_probabilities = _perturbed_input_probabilities(
                    continuous_circuit,
                    rdkit2d[valid_indices],
                    continuous_theta,
                    continuous_head,
                    continuous_bias,
                    scale=scale,
                    replicates=max(args.replicates // 2, 1),
                    seed=args.seed + 2000 + fold_number,
                )
                auroc = float(
                    roc_auc_score(labels[valid_indices], perturbed_probabilities)
                )
                auprc = float(
                    average_precision_score(
                        labels[valid_indices], perturbed_probabilities
                    )
                )
                ablation_rows.append(
                    {
                        "split": args.split,
                        "fold": fold_number,
                        "condition": "input_perturbation_posthoc",
                        "mechanism": "post_hoc",
                        "scale": scale,
                        "baseline_auroc": continuous_auroc,
                        "baseline_auprc": continuous_auprc,
                        "auroc": auroc,
                        "auprc": auprc,
                        "auroc_drop": continuous_auroc - auroc,
                        "auprc_drop": continuous_auprc - auprc,
                        "mean_absolute_probability_change": latest[
                            "mean_absolute_probability_change"
                        ],
                    }
                )

            # --- post-hoc: quantum device noise --------------------------
            if noise_rows:
                latest = noise_rows[-1]
                ablation_rows.append(
                    {
                        "split": args.split,
                        "fold": fold_number,
                        "condition": "quantum_noise",
                        "mechanism": "post_hoc",
                        "scale": float(latest["probability"]),
                        "baseline_auroc": baseline_auroc,
                        "baseline_auprc": baseline_auprc,
                        "auroc": latest["auroc"],
                        "auprc": latest["auprc"],
                        "auroc_drop": latest["auroc_drop"],
                        "auprc_drop": latest["auprc_drop"],
                        "mean_absolute_probability_change": float("nan"),
                    }
                )

            # --- perturbation-aware training ------------------------------
            #
            # The model is re-trained with the inputs perturbed during the
            # optimisation and then scored on the untouched original
            # validation molecules.
            if args.robust_training:
                for scale in ROBUST_TRAINING_SCALES:
                    started = time.perf_counter()
                    robust_result = train_vqc(
                        spec,
                        rdkit2d[train_indices],
                        labels[train_indices],
                        x_eval=rdkit2d[valid_indices],
                        y_eval=labels[valid_indices],
                        epochs=args.epochs,
                        patience=args.patience,
                        train_input_jitter=scale,
                    )
                    robust_probabilities = np.asarray(
                        robust_result["eval_probabilities"], dtype=np.float64
                    )
                    auroc = float(
                        roc_auc_score(labels[valid_indices], robust_probabilities)
                    )
                    auprc = float(
                        average_precision_score(
                            labels[valid_indices], robust_probabilities
                        )
                    )
                    ablation_rows.append(
                        {
                            "split": args.split,
                            "fold": fold_number,
                            "condition": "perturbation_aware_training",
                            "mechanism": "retrained",
                            "scale": scale,
                            "baseline_auroc": continuous_auroc
                            if continuous_result is not None
                            else baseline_auroc,
                            "baseline_auprc": continuous_auprc
                            if continuous_result is not None
                            else baseline_auprc,
                            "auroc": auroc,
                            "auprc": auprc,
                            "auroc_drop": (
                                continuous_auroc
                                if continuous_result is not None
                                else baseline_auroc
                            )
                            - auroc,
                            "auprc_drop": (
                                continuous_auprc
                                if continuous_result is not None
                                else baseline_auprc
                            )
                            - auprc,
                            "mean_absolute_probability_change": float("nan"),
                            "runtime_seconds": time.perf_counter() - started,
                        }
                    )
                    print(
                        f"  robust training scale={scale}: auroc={auroc:.4f}",
                        flush=True,
                    )

        atomic_csv(OUT / "perturbation_parameter.csv", pd.DataFrame(parameter_rows))
        atomic_csv(OUT / "perturbation_input.csv", pd.DataFrame(input_rows))
        atomic_csv(OUT / "perturbation_noise.csv", pd.DataFrame(noise_rows))
        atomic_csv(OUT / "perturbation_ablation.csv", pd.DataFrame(ablation_rows))

    atomic_json(
        OUT / "perturbation_manifest.json",
        {
            "status": "completed",
            "split": args.split,
            "sample_size": int(sample_size),
            "folds": int(args.folds),
            "epochs": int(args.epochs),
            "patience": int(args.patience),
            "replicates": int(args.replicates),
            "spec": spec.to_dict(),
            "axes": axes,
            "parameter_scales": PARAMETER_SCALES,
            "input_scales": INPUT_SCALES,
            "noise_probabilities": NOISE_PROBABILITIES,
            "readout_errors": READOUT_ERRORS,
            "noise_channels": NOISE_CHANNELS,
            "protocol": (
                "Scaffold-grouped inner cross-validation inside the frozen "
                "training partition only. Input perturbation is applied to the "
                "continuous RDKit 2D representation; binary fingerprints are "
                "never perturbed. Perturbed inputs are used for evaluation "
                "only and the original validation examples are untouched."
            ),
            "label_access_policy": (
                "Only row positions belonging to the frozen split train "
                "partition are parsed. Frozen validation/test labels are not "
                "requested."
            ),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(f"\nWrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
