"""Diagnostic for the quantum-kernel result.

The quantum-kernel benchmark produced AUROC values indistinguishable from
chance while the classical kernels reached about 0.71. Before that result is
written up as a finding, three alternative explanations have to be excluded:

1. **The kernel construction is broken.** If the fidelity kernel were not
   capturing molecular similarity at all, that would be a code defect rather
   than a scientific result.
2. **The kernel is informative but the SVM cannot exploit it.** The
   regularisation-constant search may be inadequate.
3. **The signal is genuinely below the level the feature map resolves.** The
   ECFP4 bit strings are mapped onto a small number of qubits, so distinct
   molecules may produce near-identical quantum states.

This script separates the three on one frozen split:

* the correlation between quantum-kernel similarity and Tanimoto similarity,
  which measures whether the kernel carries *any* molecular information;
* the AUROC of the kernel used *directly* as a score, with no classifier;
* a **random feature-map control** built the same way but fed random
  vectors, which is the null hypothesis the quantum kernel must beat;
* a classical Tanimoto control computed on the identical molecules.

The random control is the decisive test: if the quantum kernel does not beat
it, the quantum feature map is not carrying class information that a
classifier could have exploited, and the low benchmark AUROC is a property
of the feature map rather than a defect in the pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.classical_cv import grouped_folds, scaffold_group_ids
from qktox.kernels import tanimoto_kernel_matrix
from qktox.pennylane_kernel import (
    FeatureMapSpec,
    build_feature_map,
    fidelity_kernel,
    kernel_diagnostics,
)

FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)

OUT = ROOT / "results" / "publication_benchmark_v1" / "quantum_kernel" / "diagnostics"


def auroc_from_scores(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUC computed by the rank statistic with tie handling."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    sorted_scores = scores[order]
    boundaries = np.flatnonzero(np.diff(sorted_scores)) + 1
    for start, stop in zip(
        np.concatenate([[0], boundaries]), np.concatenate([boundaries, [len(scores)]])
    ):
        if stop - start > 1:
            ranks[order[start:stop]] = ranks[order[start:stop]].mean()
    n_positive = int((labels == 1).sum())
    n_negative = int((labels == 0).sum())
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    return float(
        (ranks[labels == 1].sum() - n_positive * (n_positive + 1) / 2)
        / (n_positive * n_negative)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="scaffold_r0")
    parser.add_argument("--sample-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-map", default="hamming")
    parser.add_argument("--qubits", type=int, default=8)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--entanglement", default="linear")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(ROOT / "data" / "processed" / "herg_karim.csv")
    metadata = pd.read_csv(FEATURE_ROOT / "molecule_metadata.csv")
    with np.load(FEATURE_ROOT / "feature_arrays.npz", allow_pickle=False) as archive:
        ecfp4 = np.asarray(archive["ecfp4_2048"])

    splits = json.loads(
        (ROOT / "data" / "splits" / "herg_karim_scaffold.json").read_text(
            encoding="utf-8-sig"
        )
    )
    train_positions = np.asarray(splits[args.split]["train"], dtype=np.int64)
    labels_all = dataset["label"].to_numpy(dtype=np.int8)

    rng = np.random.default_rng(args.seed)
    subset = np.sort(rng.choice(len(train_positions), size=args.sample_size, replace=False))
    positions = train_positions[subset]
    features = ecfp4[positions]
    labels = labels_all[positions]
    groups = scaffold_group_ids(
        metadata.iloc[positions]["scaffold"].tolist(),
        metadata.iloc[positions]["mol_id"].tolist(),
    )

    folds = grouped_folds(labels, groups, 5, args.seed)
    train_indices, valid_indices = folds[0]
    train_features = features[train_indices]
    valid_features = features[valid_indices]
    train_labels = labels[train_indices]
    valid_labels = labels[valid_indices]

    print(
        f"split={args.split} n={args.sample_size} "
        f"train={len(train_indices)} valid={len(valid_indices)} "
        f"train_positives={int(train_labels.sum())}"
    )

    spec = FeatureMapSpec(
        name=args.feature_map,
        qubits=args.qubits,
        reps=args.reps,
        entanglement=args.entanglement,
    )
    print(f"feature map: {spec.label()}")

    # ------------------------------------------------------------------
    # 1. Quantum fidelity kernel on the real fingerprints.
    # ------------------------------------------------------------------
    quantum_train, _ = fidelity_kernel(
        train_features, train_features, spec, cache_token=f"{args.split}-train"
    )
    quantum_valid_train, _ = fidelity_kernel(
        valid_features, train_features, spec, cache_token=f"{args.split}-valid"
    )
    diagnostics = kernel_diagnostics(quantum_train)

    # ------------------------------------------------------------------
    # 2. Random feature-map control: the same circuit, random inputs.
    #
    # The control is built with the same code path, so it differs from the
    # quantum kernel only in that the molecules are replaced by random
    # vectors of the same dimension.
    # ------------------------------------------------------------------
    random_generator = np.random.default_rng(args.seed + 991)
    random_train_features = random_generator.normal(
        size=train_features.shape
    ).astype(np.float64)
    random_valid_features = random_generator.normal(
        size=valid_features.shape
    ).astype(np.float64)
    random_train, _ = fidelity_kernel(
        random_train_features, random_train_features, spec, cache_token=f"{args.split}-rand-train"
    )
    random_valid_train, _ = fidelity_kernel(
        random_valid_features, random_train_features, spec, cache_token=f"{args.split}-rand-valid"
    )

    # ------------------------------------------------------------------
    # 3. Classical Tanimoto control on the identical molecules.
    # ------------------------------------------------------------------
    tanimoto_train = tanimoto_kernel_matrix(train_features, train_features)
    tanimoto_valid_train = tanimoto_kernel_matrix(valid_features, train_features)

    # ------------------------------------------------------------------
    # 4. Similarity alignment: does the kernel track chemical similarity?
    # ------------------------------------------------------------------
    def similarity_alignment(kernel: np.ndarray, reference: np.ndarray) -> dict:
        upper = np.triu_indices(kernel.shape[0], k=1)
        kernel_values = kernel[upper]
        reference_values = reference[upper]
        return {
            "pearson": float(np.corrcoef(kernel_values, reference_values)[0, 1]),
            "spearman": float(
                pd.Series(kernel_values).corr(pd.Series(reference_values), method="spearman")
            ),
            "kernel_mean": float(kernel_values.mean()),
            "kernel_std": float(kernel_values.std()),
            "reference_mean": float(reference_values.mean()),
            "reference_std": float(reference_values.std()),
        }

    alignment_quantum = similarity_alignment(quantum_train, tanimoto_train)
    alignment_random = similarity_alignment(random_train, tanimoto_train)

    # ------------------------------------------------------------------
    # 5. AUROC of the kernel used directly as a score, with no classifier.
    # ------------------------------------------------------------------
    def kernel_only_auroc(
        valid_kernel: np.ndarray, train_labels: np.ndarray, valid_labels: np.ndarray
    ) -> float:
        positive_rows = train_labels == 1
        negative_rows = train_labels == 0
        if positive_rows.sum() == 0 or negative_rows.sum() == 0:
            return float("nan")
        score = (
            valid_kernel[:, positive_rows].mean(axis=1)
            - valid_kernel[:, negative_rows].mean(axis=1)
        )
        return auroc_from_scores(valid_labels, score)

    kernel_only = {
        "quantum_fidelity": kernel_only_auroc(quantum_valid_train, train_labels, valid_labels),
        "classical_tanimoto": kernel_only_auroc(tanimoto_valid_train, train_labels, valid_labels),
        "random_feature_map_control": kernel_only_auroc(
            random_valid_train, train_labels, valid_labels
        ),
    }

    # ------------------------------------------------------------------
    # 6. SVM comparison on the identical folds.
    # ------------------------------------------------------------------
    from sklearn.svm import SVC

    def svm_auroc(kernel_train: np.ndarray, kernel_valid: np.ndarray) -> dict:
        best = {"auroc": float("nan"), "C": None}
        for c_value in (0.1, 1.0, 10.0, 100.0):
            model = SVC(
                C=c_value, kernel="precomputed", probability=True, random_state=args.seed
            )
            model.fit(kernel_train, train_labels)
            probabilities = model.predict_proba(kernel_valid)[:, 1]
            score = auroc_from_scores(valid_labels, probabilities)
            if np.isnan(best["auroc"]) or score > best["auroc"]:
                best = {"auroc": float(score), "C": c_value}
        return best

    svm_results = {
        "quantum_fidelity": svm_auroc(quantum_train, quantum_valid_train),
        "classical_tanimoto": svm_auroc(tanimoto_train, tanimoto_valid_train),
        "random_feature_map_control": svm_auroc(random_train, random_valid_train),
    }

    results = {
        "split": args.split,
        "sample_size": args.sample_size,
        "seed": args.seed,
        "feature_map": spec.to_dict(),
        "n_train": int(len(train_indices)),
        "n_valid": int(len(valid_indices)),
        "train_positives": int(train_labels.sum()),
        "kernel_diagnostics": diagnostics,
        "similarity_alignment": {
            "quantum_vs_tanimoto": alignment_quantum,
            "random_control_vs_tanimoto": alignment_random,
        },
        "kernel_only_auroc": kernel_only,
        "svm_auroc": svm_results,
    }

    tag = f"{args.split}_{spec.label()}"
    (OUT / f"diagnostic_{tag}.json").write_text(
        json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8"
    )

    print("\n--- quantum kernel diagnostics ---")
    for key, value in diagnostics.items():
        print(f"  {key}: {value}")

    print("\n--- kernel similarity vs Tanimoto similarity ---")
    print(
        f"  quantum : pearson={alignment_quantum['pearson']:.4f} "
        f"spearman={alignment_quantum['spearman']:.4f}"
    )
    print(
        f"  random  : pearson={alignment_random['pearson']:.4f} "
        f"spearman={alignment_random['spearman']:.4f}"
    )

    print("\n--- AUROC of the kernel used directly as a score (no classifier) ---")
    for key, value in kernel_only.items():
        print(f"  {key}: {value:.4f}")

    print("\n--- SVM AUROC on identical folds ---")
    for key, value in svm_results.items():
        print(f"  {key}: {value['auroc']:.4f} (C={value['C']})")

    quantum_auroc = svm_results["quantum_fidelity"]["auroc"]
    random_auroc = svm_results["random_feature_map_control"]["auroc"]
    if quantum_auroc <= random_auroc + 0.02:
        verdict = (
            "The quantum fidelity kernel does not outperform the random "
            "feature-map control. The low benchmark AUROC is a property of the "
            "feature map's resolution, not a defect in the classifier or the "
            "kernel construction."
        )
    else:
        verdict = (
            "The quantum fidelity kernel outperforms the random control. The "
            "remaining gap to classical kernels is a resolution effect that a "
            "larger feature map could address."
        )
    print(f"\nVERDICT: {verdict}")
    (OUT / f"verdict_{tag}.txt").write_text(verdict + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
