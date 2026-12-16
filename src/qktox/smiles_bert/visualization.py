"""Feature-space visualisation (t-SNE and UMAP).

These plots are **inspection tools, not evidence of predictive performance**.
A 2-D projection that looks separated says nothing about whether a classifier
can generalise to unseen scaffolds, and a projection that looks mixed says
nothing about whether a kernel method can separate it in the original space.
Both are therefore generated from training data only, labelled as such, and
never used to select a model.

t-SNE has no ``transform`` method, so it can only be fitted and plotted on the
same rows. UMAP does have ``transform``, so it is fitted on the training
embeddings and validation rows are projected into the fitted manifold, which is
the honest way to look at whether validation molecules land in a region the
training data covers.

UMAP is optional: the package may not be installed in the scientific
environment, and the pipeline reports that rather than failing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def tsne_embedding(
    x: np.ndarray,
    *,
    perplexity: float = 30.0,
    random_state: int = 20261216,
    n_iter: int = 1000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """2-D t-SNE coordinates for a training matrix."""
    from sklearn.manifold import TSNE

    matrix = np.asarray(x, dtype=np.float64)
    if matrix.shape[0] < 3:
        raise ValueError("t-SNE needs at least three rows")
    effective_perplexity = float(min(perplexity, max(5.0, (matrix.shape[0] - 1) / 3.0)))
    model = TSNE(
        n_components=2,
        perplexity=effective_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
        max_iter=int(n_iter),
    )
    coordinates = np.asarray(model.fit_transform(matrix), dtype=np.float64)
    return coordinates, {
        "method": "tsne",
        "perplexity": effective_perplexity,
        "random_state": int(random_state),
        "n_iter": int(n_iter),
        "n_rows": int(matrix.shape[0]),
        "fitted_on": "training rows only",
        "has_transform": False,
    }


def umap_embedding(
    x_train: np.ndarray,
    x_other: np.ndarray | None = None,
    *,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 20261216,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]] | None:
    """Fit UMAP on training rows and optionally project other rows.

    Returns ``None`` when ``umap-learn`` is not installed.
    """
    try:
        import umap  # type: ignore
    except Exception:
        return None
    matrix = np.asarray(x_train, dtype=np.float64)
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=int(min(n_neighbors, max(2, matrix.shape[0] - 1))),
        min_dist=float(min_dist),
        random_state=int(random_state),
    )
    train_coordinates = np.asarray(reducer.fit_transform(matrix), dtype=np.float64)
    other_coordinates = None
    if x_other is not None and len(x_other):
        other_coordinates = np.asarray(
            reducer.transform(np.asarray(x_other, dtype=np.float64)), dtype=np.float64
        )
    return train_coordinates, other_coordinates, {
        "method": "umap",
        "n_neighbors": int(n_neighbors),
        "min_dist": float(min_dist),
        "random_state": int(random_state),
        "n_train_rows": int(matrix.shape[0]),
        "n_other_rows": 0 if other_coordinates is None else int(len(other_coordinates)),
        "fitted_on": "training rows only",
        "has_transform": True,
    }


def plot_feature_space(
    coordinates: np.ndarray,
    labels: Sequence[int],
    *,
    groups: Sequence[Any] | None = None,
    title: str,
    path: Path,
    subtitle: str = "",
    other_coordinates: np.ndarray | None = None,
    other_labels: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Class-coloured scatter, optionally with a second panel by scaffold."""
    plt = _matplotlib()
    coordinates = np.asarray(coordinates, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    n_panels = 2 if groups is not None else 1
    figure, axes = plt.subplots(1, n_panels, figsize=(6.5 * n_panels, 6.0))
    axes = np.atleast_1d(axes)

    axis = axes[0]
    for label, colour, name in ((0, "#3b6fb6", "non-blocker"), (1, "#c0392b", "blocker")):
        mask = labels == label
        if mask.any():
            axis.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                s=10,
                alpha=0.65,
                c=colour,
                label=f"{name} (n={int(mask.sum())})",
            )
    if other_coordinates is not None and other_labels is not None:
        other_labels = np.asarray(other_labels, dtype=np.int8)
        for label, colour in ((0, "#3b6fb6"), (1, "#c0392b")):
            mask = other_labels == label
            if mask.any():
                axis.scatter(
                    other_coordinates[mask, 0],
                    other_coordinates[mask, 1],
                    s=10,
                    alpha=0.35,
                    facecolors="none",
                    edgecolors=colour,
                    label=f"validation {label} (n={int(mask.sum())})",
                )
    axis.set_title("Coloured by hERG label")
    axis.set_xlabel("component 1")
    axis.set_ylabel("component 2")
    axis.legend(fontsize=8, loc="best")
    axis.set_xticks([])
    axis.set_yticks([])

    if groups is not None:
        axis = axes[1]
        unique = list(dict.fromkeys(str(value) for value in groups))
        palette = plt.get_cmap("tab20")
        # Only the most populated scaffolds get their own colour; the rest are
        # drawn in grey so the panel stays readable.
        counts = {value: int((np.asarray([str(g) for g in groups]) == value).sum()) for value in unique}
        top = sorted(counts, key=lambda value: (-counts[value], value))[:18]
        group_array = np.asarray([str(value) for value in groups])
        for index, value in enumerate(top):
            mask = group_array == value
            axis.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                s=10,
                alpha=0.7,
                color=palette(index % 20),
                label=f"{value[:24]} (n={counts[value]})",
            )
        rest = ~np.isin(group_array, top)
        if rest.any():
            axis.scatter(
                coordinates[rest, 0],
                coordinates[rest, 1],
                s=6,
                alpha=0.25,
                color="#999999",
                label=f"other scaffolds (n={int(rest.sum())})",
            )
        axis.set_title("Coloured by Murcko scaffold (18 largest)")
        axis.set_xlabel("component 1")
        axis.set_ylabel("component 2")
        axis.legend(fontsize=6, loc="best", ncol=2)
        axis.set_xticks([])
        axis.set_yticks([])

    figure.suptitle(title, fontsize=12)
    if subtitle:
        figure.text(
            0.5,
            0.01,
            subtitle,
            ha="center",
            fontsize=8,
            style="italic",
        )
    figure.tight_layout(rect=(0, 0.04, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return {"path": str(path), "n_points": int(coordinates.shape[0])}


def separability_summary(
    coordinates: np.ndarray, labels: Sequence[int]
) -> dict[str, Any]:
    """A training-side separability summary of a 2-D projection.

    This is a descriptive statistic of the picture, not a performance measure.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    y = np.asarray(labels, dtype=np.int8)
    x = np.asarray(coordinates, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return {"note": "single class; no separability summary"}
    # An honest summary needs cross-validation: a score computed on the same
    # rows the projection was fitted on would be optimistic by construction.
    folds = min(5, int(np.min(np.bincount(y))))
    if folds < 2:
        return {"note": "too few molecules per class for a CV summary"}
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=20261216)
    scores = []
    for train_indices, validation_indices in splitter.split(x, y):
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=20261216)),
            ]
        )
        model.fit(x[train_indices], y[train_indices])
        probabilities = model.predict_proba(x[validation_indices])[:, 1]
        scores.append(float(roc_auc_score(y[validation_indices], probabilities)))
    return {
        "cv_auroc_of_2d_projection": float(np.mean(scores)),
        "cv_auroc_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "n_folds": int(folds),
        "caveat": (
            "This is the cross-validated AUROC of a linear model on the 2-D "
            "picture itself. It describes how separable the picture is, not "
            "how well any model generalises, and it must never be used to "
            "choose a model."
        ),
    }
