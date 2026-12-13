"""Optimised VQC core for the QERE-hERG fast improvement experiment.

The experiment reuses the locked 512/869 cohort of
``experiments/qere_herg/expanded_v1`` and improves three things that the
previous runs showed to be limiting:

* **The readout.** The PauliZ observable readout loses the similarity
  structure of the encoded states. The overlap readout reads the squared
  fidelity of the prepared state against a set of reference states drawn
  from the training molecules only, which is the quantity that makes the
  quantum fidelity kernel informative.

* **The decision rule.** The previous runs applied a fixed threshold of
  0.5 to a probability scale whose location moved with the random seed,
  so the same configuration produced between 26 % and 75 % predicted
  positives on the same 869 molecules. The threshold is therefore locked
  on *training-side* out-of-fold predictions and then applied unchanged
  to the validation set. The fixed-0.5 result is reported alongside it.

* **The objective.** Plain binary cross-entropy, class-weighted binary
  cross-entropy and focal loss are all available. The cohort is close to
  balanced (51.8 % positive in training, 50.6 % in validation), so the
  class weighting is expected to be near-neutral and is included to
  verify that rather than to assume it.

The circuit itself is the corrected ``multi_projected`` architecture that
already lives in :mod:`qktox.pennylane_vqc`; this module adds the loss
variants, the threshold-locking rule and the metric set on top of it.
The module deliberately does not touch the frozen splits: the validation
cohort is read from the locked archive and the test partition is never
read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qktox.pennylane_vqc import VQCSpec


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class VQCConfig:
    """One fully specified VQC configuration.

    The attributes mirror the axes the protocol asks to explore. A
    configuration is identified by its ``name``, which is used as the
    checkpoint key, so that a run resumes at the configuration and seed
    granularity.
    """

    name: str
    qubits: int = 4
    layers: int = 2
    reuploads: int = 1
    encoding: str = "multi_projected"
    projections_per_qubit: int = 4
    gate: str = "RY"
    entanglement: str = "linear"
    readout: str = "overlap"          # overlap | sigmoid
    feature_space: str = "anova_8d"   # anova_4d | anova_8d | ecfp4 | rdkit_2d
    loss: str = "bce"                 # bce | weighted_bce | focal
    focal_gamma: float = 2.0
    positive_weight: float = 1.0
    optimiser: str = "adam"           # adam | spsa
    learning_rate: float = 0.1
    epochs: int = 60
    patience: int = 12
    batch_size: int | None = None
    n_references: int = 16
    readout_regularisation: float = 0.0
    device: str = "default.qubit"
    perturbation: str = "none"        # none | parameter | input | aware
    perturbation_scale: float = 0.05
    consistency_weight: float = 1.0
    """Weight of the consistency penalty in the perturbation-aware objective.

    The penalty ties the clean and the perturbed logit vectors together.
    A weight of zero would leave the perturbation-aware objective
    equivalent to the plain objective on the clean batch, so the weight
    has to be non-zero for the regime to be a real one.
    """
    seed: int = 20261201

    def key(self) -> str:
        """The checkpoint key of this configuration at this seed."""
        return f"{self.name}__seed_{self.seed}"

    def spec(self) -> VQCSpec:
        """The corresponding specification of the shared VQC core."""
        return VQCSpec(
            qubits=self.qubits,
            layers=self.layers,
            reuploads=self.reuploads,
            encoding=self.encoding,  # type: ignore[arg-type]
            gate=self.gate,  # type: ignore[arg-type]
            entanglement=self.entanglement,  # type: ignore[arg-type]
            readout=self.readout,  # type: ignore[arg-type]
            optimiser=self.optimiser,  # type: ignore[arg-type]
            learning_rate=self.learning_rate,
            readout_regularisation=self.readout_regularisation,
            extra_observables=self.readout != "overlap",
            seed=self.seed,
            projections_per_qubit=self.projections_per_qubit,
            device=self.device,
        )


@dataclass
class TrainOutcome:
    """Everything a completed training run produced."""

    config: VQCConfig
    theta: np.ndarray
    readout: np.ndarray
    bias: float
    history: list[dict[str, Any]] = field(default_factory=list)
    train_probabilities: np.ndarray | None = None
    oof_probabilities: np.ndarray | None = None
    oof_labels: np.ndarray | None = None
    oof_groups: np.ndarray | None = None
    validation_probabilities: np.ndarray | None = None
    locked_threshold: float = 0.5
    runtime_seconds: float = 0.0
    epochs_run: int = 0
    best_epoch: int = 0
    final_train_loss: float = float("nan")
    gradient_norms: list[float] = field(default_factory=list)


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------
def make_loss(config: VQCConfig) -> Any:
    """Build the training objective for a configuration.

    All three objectives are written so that they are differentiable by
    PennyLane's autograd interface: the logits are used directly and the
    sigmoid is never formed inside the objective, because forming it
    explicitly makes the gradient vanish when the logits are large.

    The softplus form ``logaddexp(0, logits) - targets * logits`` is the
    numerically stable way to write the cross-entropy from logits.
    """
    import autograd.numpy as anp

    def bce(logits: Any, targets: Any) -> Any:
        return anp.mean(anp.logaddexp(0.0, logits) - targets * logits)

    def weighted_bce(logits: Any, targets: Any) -> Any:
        weight = 1.0 + (config.positive_weight - 1.0) * targets
        return anp.mean(weight * (anp.logaddexp(0.0, logits) - targets * logits))

    def focal(logits: Any, targets: Any) -> Any:
        # The focal loss down-weights the examples the model already
        # classifies confidently, so the gradient concentrates on the
        # hard molecules. It is written with ``logaddexp`` so that it
        # stays numerically stable for large logits.
        #
        # The modulating factor uses the probability of the *correct*
        # class, ``p_t = sigmoid(z * (2y - 1))``. ``autograd.numpy`` has
        # no ``sigmoid``, so it is written as the explicit logistic
        # function, which is differentiable everywhere and saturates
        # gracefully for large |z|.
        loss = anp.logaddexp(0.0, logits) - targets * logits
        margin = logits * (2.0 * targets - 1.0)
        probability = 1.0 / (1.0 + anp.exp(-margin))
        modulating = (1.0 - probability) ** config.focal_gamma
        return anp.mean(modulating * loss)

    return {"bce": bce, "weighted_bce": weighted_bce, "focal": focal}[config.loss]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def evaluate(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """The full metric set at one decision threshold."""
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        log_loss,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Labels and probabilities must be aligned and finite")
    predicted = p >= threshold
    clipped = np.clip(p, 1e-9, 1.0 - 1e-9)
    return {
        "positive_f1": float(f1_score(y, predicted, zero_division=0)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, predicted)),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, clipped, labels=[0, 1])),
        "predicted_positive_rate": float(predicted.mean()),
        "actual_positive_rate": float(y.mean()),
        "threshold": float(threshold),
    }


def select_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    objective: str = "positive_f1",
) -> tuple[float, float]:
    """Choose the decision threshold on training-side out-of-fold predictions.

    The threshold is selected on the *training* molecules only, using
    their out-of-fold predictions, and it is then applied unchanged to the
    validation set. The returned score is the objective value at the
    selected threshold.
    """
    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(probabilities, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return 0.5, float("nan")

    from sklearn.metrics import f1_score, precision_recall_curve

    if objective == "positive_f1":
        precision, recall, thresholds = precision_recall_curve(y, p)
        candidates = np.concatenate(([0.0], thresholds))
        scores = np.asarray(
            [
                f1_score(y, p >= t, zero_division=0)
                for t in candidates
            ]
        )
        best = int(np.argmax(scores))
        return float(candidates[best]), float(scores[best])

    # The fallback keeps the prevalence of the predictions rather than
    # the threshold itself, which is a label-free rule.
    prevalence = float(y.mean())
    threshold = float(np.quantile(p, max(0.0, 1.0 - prevalence)))
    return threshold, float("nan")
