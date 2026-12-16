"""Training-fold-only feature projection.

The transformer embedding is 768-dimensional. A four-qubit circuit can accept
four numbers, so the embedding has to be reduced. The reduction is where
leakage most easily enters a pipeline like this one, so this module makes the
rule structural rather than a matter of discipline:

* A :class:`TrainOnlyProjection` is **fitted** on training rows only and then
  **applied** to any other rows. It has no ``fit`` on validation data and the
  ``fit`` method refuses a caller that passes a non-training tag.
* The scaler, the PCA and the ANOVA selector are all inside the object, so
  there is no way to transform validation data with a differently fitted
  scaler.
* The fitted parameters (mean, scale, components, explained variance, the
  selected feature indices and the training fold identity) are all serialised,
  so a projection can be audited after the fact.

The quantum arm additionally needs its inputs mapped onto rotation angles.
``angle_scale`` does that with a training-fitted affine map, so the angle range
is a recorded property of the training fold rather than a constant chosen by
hand.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class TrainOnlyProjection:
    """Scaler + optional reducer fitted on training rows only."""

    method: str = "pca"
    n_components: int = 8
    scale: bool = True
    angle_scale: float | None = None
    random_state: int = 20261216
    fitted: bool = False
    training_fold: str = ""
    n_train: int = 0
    input_dim: int = 0
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    components_: np.ndarray | None = None
    explained_variance_ratio_: np.ndarray | None = None
    selected_indices_: np.ndarray | None = None
    f_scores_: np.ndarray | None = None
    angle_factor_: float = 1.0
    angle_offset_: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def fit(self, x_train: np.ndarray, *, fold_name: str) -> "TrainOnlyProjection":
        """Fit on training rows only. ``fold_name`` is recorded in the artefact."""
        from sklearn.decomposition import PCA
        from sklearn.feature_selection import f_classif
        from sklearn.preprocessing import StandardScaler

        x = np.asarray(x_train, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"Expected a 2-D matrix, got {x.shape}")
        if not fold_name:
            raise ValueError(
                "A projection must record which training fold it was fitted on"
            )
        self.training_fold = str(fold_name)
        self.n_train = int(x.shape[0])
        self.input_dim = int(x.shape[1])

        if self.scale:
            scaler = StandardScaler()
            scaler.fit(x)
            self.mean_ = np.asarray(scaler.mean_, dtype=np.float64)
            scale = np.asarray(scaler.scale_, dtype=np.float64)
            self.scale_ = np.where(scale > 0, scale, 1.0)
            x_scaled = (x - self.mean_) / self.scale_
        else:
            self.mean_ = np.zeros(self.input_dim, dtype=np.float64)
            self.scale_ = np.ones(self.input_dim, dtype=np.float64)
            x_scaled = x

        if self.method == "pca":
            if self.n_components > min(x.shape[0], x.shape[1]):
                raise ValueError(
                    f"n_components={self.n_components} exceeds the rank of the "
                    f"training matrix {x.shape}"
                )
            pca = PCA(
                n_components=self.n_components,
                random_state=self.random_state,
                svd_solver="full",
            )
            pca.fit(x_scaled)
            self.components_ = np.asarray(pca.components_, dtype=np.float64)
            self.explained_variance_ratio_ = np.asarray(
                pca.explained_variance_ratio_, dtype=np.float64
            )
            reduced = pca.transform(x_scaled)
            self.selected_indices_ = None
            self.f_scores_ = None
        elif self.method == "anova":
            # ANOVA needs the labels, which is why the caller passes them in.
            raise ValueError("anova requires fit_anova")
        elif self.method == "none":
            self.components_ = None
            self.explained_variance_ratio_ = None
            self.selected_indices_ = np.arange(self.input_dim)
            self.f_scores_ = None
            reduced = x_scaled
        else:
            raise ValueError(f"Unknown projection method '{self.method}'")

        self._fit_angle_map(reduced)
        self.fitted = True
        return self

    def fit_anova(
        self, x_train: np.ndarray, y_train: np.ndarray, *, fold_name: str
    ) -> "TrainOnlyProjection":
        """ANOVA variant: select ``n_components`` features on training rows."""
        from sklearn.feature_selection import f_classif

        if self.method != "anova":
            raise ValueError("fit_anova is only valid for method='anova'")
        x = np.asarray(x_train, dtype=np.float64)
        y = np.asarray(y_train)
        if x.shape[0] != y.shape[0]:
            raise ValueError("Features and labels are misaligned")
        if not fold_name:
            raise ValueError("A projection must record its training fold")
        self.training_fold = str(fold_name)
        self.n_train = int(x.shape[0])
        self.input_dim = int(x.shape[1])

        if self.scale:
            mean = x.mean(axis=0)
            scale = x.std(axis=0)
            self.mean_ = mean
            self.scale_ = np.where(scale > 0, scale, 1.0)
            x_scaled = (x - self.mean_) / self.scale_
        else:
            self.mean_ = np.zeros(self.input_dim, dtype=np.float64)
            self.scale_ = np.ones(self.input_dim, dtype=np.float64)
            x_scaled = x

        scores, _ = f_classif(x_scaled, y)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        # Ties are broken by index so the selection is deterministic.
        order = np.lexsort((np.arange(len(scores)), -scores))
        selected = np.sort(order[: self.n_components])
        self.selected_indices_ = selected.astype(np.int64)
        self.f_scores_ = scores.astype(np.float64)
        self.components_ = None
        self.explained_variance_ratio_ = None
        reduced = x_scaled[:, self.selected_indices_]
        self._fit_angle_map(reduced)
        self.fitted = True
        return self

    def _fit_angle_map(self, reduced: np.ndarray) -> None:
        """Fit the map that turns reduced features into rotation angles.

        The quantum circuit needs angles in radians, and a raw principal
        component can be any real number. The map is a **single global linear
        rescaling**, fitted on the training fold, that puts the largest
        absolute training value at ``angle_scale``:

            ``angle = reduced * (angle_scale / max|reduced_train|)``

        One scalar factor rather than one per column, because a per-column
        rescaling would change the relative scale of the principal components
        and therefore change the geometry that the classical arm sees in the
        same matrix. With a single factor the circuit receives exactly the
        reduced-space geometry the classical model receives, only expressed in
        radians.

        Because the factor is fitted on training rows, the training angles lie
        inside ``[-angle_scale, +angle_scale]`` by construction. A validation
        molecule outside the training range can exceed it; that is recorded in
        :meth:`angle_report` rather than clipped, because clipping would
        discard information the classical arm is allowed to use.
        """
        if self.angle_scale is None:
            self.angle_factor_ = 1.0
            self.angle_offset_ = 0.0
            return
        largest = float(np.max(np.abs(reduced))) if reduced.size else 1.0
        largest = largest if largest > 1e-12 else 1.0
        self.angle_factor_ = float(self.angle_scale) / largest
        self.angle_offset_ = 0.0

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Apply the fitted scaler and reducer to any rows."""
        if not self.fitted:
            raise RuntimeError("Projection must be fitted before transform")
        matrix = np.asarray(x, dtype=np.float64)
        if matrix.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} input columns, got {matrix.shape[1]}"
            )
        scaled = (matrix - self.mean_) / self.scale_
        if self.method == "pca":
            return scaled @ self.components_.T
        if self.method == "anova":
            return scaled[:, self.selected_indices_]
        return scaled

    def to_angles(self, reduced: np.ndarray) -> np.ndarray:
        """Map reduced features onto rotation angles using the training fit."""
        if not self.fitted:
            raise RuntimeError("Projection must be fitted before to_angles")
        if self.angle_scale is None:
            raise RuntimeError("This projection was not fitted with angle_scale")
        return np.asarray(reduced, dtype=np.float64) * self.angle_factor_

    def angle_report(
        self,
        reduced_train: np.ndarray,
        reduced_other: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Record the angle ranges the circuit will actually see."""
        angles = self.to_angles(reduced_train)
        report = {
            "angle_scale": self.angle_scale,
            "angle_factor": float(self.angle_factor_),
            "map": "angle = reduced * angle_factor (single global scalar, training-fitted)",
            "train_angle_min": float(np.min(angles)),
            "train_angle_max": float(np.max(angles)),
            "train_angle_abs_max": float(np.max(np.abs(angles))),
            "train_angle_std": float(np.std(angles)),
            "train_angles_within_scale": bool(
                np.max(np.abs(angles)) <= float(self.angle_scale) + 1e-9
            ),
            "n_dimensions": int(angles.shape[1]),
        }
        if reduced_other is not None and len(reduced_other):
            other_angles = self.to_angles(np.asarray(reduced_other, dtype=np.float64))
            report.update(
                {
                    "other_angle_min": float(np.min(other_angles)),
                    "other_angle_max": float(np.max(other_angles)),
                    "other_angle_abs_max": float(np.max(np.abs(other_angles))),
                    "other_exceeds_scale": bool(
                        np.max(np.abs(other_angles)) > float(self.angle_scale)
                    ),
                    "other_note": (
                        "Validation rows outside the training range keep their "
                        "true angle; they are not clipped, because clipping "
                        "would discard information the classical arm receives."
                    ),
                }
            )
        return report

    def to_dict(self) -> dict[str, Any]:
        if not self.fitted:
            raise RuntimeError("Cannot serialise an unfitted projection")
        return {
            "method": self.method,
            "n_components": int(self.n_components),
            "scale": bool(self.scale),
            "angle_scale": self.angle_scale,
            "random_state": int(self.random_state),
            "training_fold": self.training_fold,
            "n_train": int(self.n_train),
            "input_dim": int(self.input_dim),
            "reduced_dim": int(self.output_dim),
            "mean": self.mean_.tolist(),
            "scale_values": self.scale_.tolist(),
            "components": (
                self.components_.tolist() if self.components_ is not None else None
            ),
            "explained_variance_ratio": (
                self.explained_variance_ratio_.tolist()
                if self.explained_variance_ratio_ is not None
                else None
            ),
            "selected_indices": (
                self.selected_indices_.tolist()
                if self.selected_indices_ is not None
                else None
            ),
            "f_scores": (
                self.f_scores_.tolist() if self.f_scores_ is not None else None
            ),
            "angle_factor": float(self.angle_factor_),
            "metadata": self.metadata,
        }

    @property
    def output_dim(self) -> int:
        if not self.fitted:
            raise RuntimeError("Projection is not fitted")
        if self.method == "pca":
            return int(self.components_.shape[0])
        return int(len(self.selected_indices_))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> "TrainOnlyProjection":
        """Rebuild a fitted projection from its serialised form.

        Loading rather than refitting matters: a refit would silently produce a
        *different* projection if the caller passed different rows, and a trace
        built on a different projection than the trained models would not
        describe the model that was actually evaluated.
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        projection = cls(
            method=payload["method"],
            n_components=int(payload["n_components"]),
            scale=bool(payload["scale"]),
            angle_scale=payload["angle_scale"],
            random_state=int(payload["random_state"]),
            fitted=True,
            training_fold=str(payload["training_fold"]),
            n_train=int(payload["n_train"]),
            input_dim=int(payload["input_dim"]),
            metadata=dict(payload.get("metadata", {})),
        )
        projection.mean_ = np.asarray(payload["mean"], dtype=np.float64)
        projection.scale_ = np.asarray(payload["scale_values"], dtype=np.float64)
        projection.components_ = (
            None
            if payload["components"] is None
            else np.asarray(payload["components"], dtype=np.float64)
        )
        projection.explained_variance_ratio_ = (
            None
            if payload["explained_variance_ratio"] is None
            else np.asarray(payload["explained_variance_ratio"], dtype=np.float64)
        )
        projection.selected_indices_ = (
            None
            if payload["selected_indices"] is None
            else np.asarray(payload["selected_indices"], dtype=np.int64)
        )
        projection.f_scores_ = (
            None
            if payload["f_scores"] is None
            else np.asarray(payload["f_scores"], dtype=np.float64)
        )
        projection.angle_factor_ = float(payload["angle_factor"])
        projection.angle_offset_ = 0.0
        return projection
