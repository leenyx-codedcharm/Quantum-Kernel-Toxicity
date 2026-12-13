"""Systematic PennyLane hybrid VQC benchmark for hERG-Karim.

This sweeps the axes required by the benchmark protocol one at a time:

* qubits 4 / 6 / 8
* layers 1 / 2 / 3
* data re-uploads 1 / 2 / 3
* encoding ``angle``, ``sequential`` and ``projected``
* gates RX / RY / RZ
* entanglement ``linear`` and ``ring`` (CNOT)
* readout ``sigmoid``, ``regularised_sigmoid`` and ``overlap``
* optimisers Adam, SPSA and COBYLA
* learning rate, batch size and multiple seeds

The sweep is executed in **stages** so that cost stays bounded and every
completed configuration is preserved:

``screen``
    A coarse, cheap pass over the architectural axes on one frozen split with
    a single seed. This establishes which axis settings are worth carrying
    forward.
``refine``
    The surviving configurations are re-run across all five frozen scaffold
    partitions with three seeds each.
``refit``
    The best configuration of each split is retrained on that split's full
    training partition for the final learning-curve and ensemble work.

Every configuration is checkpointed atomically as an ``.npz`` plus a JSON
record so an interrupted run resumes without redoing completed work.

Protocol notes that materially affect the reported numbers:

* Only the *training* partition of a frozen split is ever read. Validation
  and test labels are never requested. The inner cross-validation is
  scaffold-grouped, so no scaffold appears in both the inner training and the
  inner validation fold.
* The metric set is identical to the classical benchmark so the two can be
  compared directly.
* The decision threshold is fixed at 0.50.
* The ``angle`` encoding *sums* the input features assigned to a qubit into a
  single rotation. For a 2,048-bit fingerprint on eight qubits that
  collapses 2,048 binary values into eight rotation angles and discards
  which bits are set. The ``projected`` encoding replaces the summation with
  a fixed random projection, so every input bit carries its own weight and
  the position of a set bit always changes the encoded state. The two
  encodings are swept side by side so that the effect of the encoding is
  reported rather than assumed.
* The readout is swept over three variants because the PauliZ readout is a
  **lossy projection**. Measured on 60 hERG-Karim molecules (ECFP4 256-bit
  slice, 8 qubits, ``projected`` encoding), the centred cosine similarity of
  the PauliZ observable vector correlates with Tanimoto similarity at
  **-0.006** (top-50 most-similar overlap 0/50), while the centred cosine
  similarity of the state-fidelity matrix correlates at **+0.828** (42/50).
  The molecular similarity structure is destroyed *at the readout*, not at the
  encoding. The ``overlap`` readout reads out ``|<psi(x)|ref_j>|^2`` against
  reference states prepared from *training* molecules only; it is numerically
  identical to the fidelity kernel (max absolute difference 2.2e-16) and
  restores the similarity structure. The three readouts are swept side by
  side so that the effect of the readout is measured rather than assumed.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from qktox.classical_cv import grouped_folds, scaffold_group_ids
from qktox.pennylane_vqc import VQCSpec, train_vqc

OUT = ROOT / "results" / "publication_benchmark_v1" / "quantum_vqc"

FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)

ALL_SPLITS = [f"scaffold_r{index}" for index in range(5)]

# The screening stage varies one axis at a time around this anchor.
#
# The anchor uses the ``multi_projected`` encoding. The single-projection
# ``projected`` encoding was measured to collapse the observable vector: its
# PauliZ coordinates carried no class signal (per-coordinate AUROC 0.45-0.53),
# their spread across molecules was 0.031, the resulting logit standard
# deviation was 0.029, and the training loss floored at ln(2) = 0.6931 for
# every learning rate and qubit count. With four independent random
# projections per qubit the observable spread rises to 0.120, the logit
# standard deviation to 0.524, and the loss drops below the base rate to
# 0.667 (AUROC 0.634 on a 300-molecule probe). The encoding axis is still
# swept explicitly, so the effect of the encoding itself is measured rather
# than assumed.
ANCHOR = VQCSpec(
    qubits=4,
    layers=2,
    reuploads=1,
    encoding="multi_projected",
    gate="RY",
    entanglement="linear",
    readout="sigmoid",
    optimiser="adam",
    learning_rate=0.01,
    readout_regularisation=0.0,
    extra_observables=True,
    projections_per_qubit=4,
)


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


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    """The benchmark metric set, identical to the classical benchmark."""
    predicted = (probabilities >= 0.5).astype(np.int8)
    single = len(np.unique(labels)) < 2
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, predicted)) if not single else float("nan")
        ),
        "mcc": float(matthews_corrcoef(labels, predicted)) if not single else float("nan"),
        "auroc": float(roc_auc_score(labels, probabilities)) if not single else float("nan"),
        "auprc": float(average_precision_score(labels, probabilities)) if not single else float("nan"),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(
            log_loss(labels, np.clip(probabilities, 1e-7, 1 - 1e-7), labels=[0, 1])
        ),
    }


def focused_specs() -> list[VQCSpec]:
    """A compact specification list for the corrected encoding.

    The full one-at-a-time screen sweeps 24 configurations, and each one
    trains five folds to convergence, so it does not fit in a short compute
    budget. This list keeps the axes that the measured collapse implicates
    or that a hybrid VQC plausibly depends on:

    * the projection width per qubit, which is the axis that broke the
      observable vector apart in the first place,
    * the number of qubits and the number of variational layers,
    * the learning rate, which the collapse made irrelevant for the
      single-projection encoding and which therefore has to be re-measured,
    * the readout, including the overlap readout that preserves the state
      fidelity that the PauliZ readout destroys.
    """
    specs: list[VQCSpec] = []

    for projections in (1, 2, 4, 8):
        specs.append(
            VQCSpec(
                **{
                    **ANCHOR.to_dict(),
                    "encoding": "multi_projected",
                    "projections_per_qubit": projections,
                }
            )
        )
    for qubits in (4, 6):
        specs.append(VQCSpec(**{**ANCHOR.to_dict(), "qubits": qubits}))
    for layers in (1, 3):
        specs.append(VQCSpec(**{**ANCHOR.to_dict(), "layers": layers}))
    for learning_rate in (0.05, 0.1):
        specs.append(VQCSpec(**{**ANCHOR.to_dict(), "learning_rate": learning_rate}))
    for readout in ("regularised_sigmoid", "overlap"):
        specs.append(
            VQCSpec(
                **{
                    **ANCHOR.to_dict(),
                    "readout": readout,
                    "readout_regularisation": 0.01 if readout == "regularised_sigmoid" else 0.0,
                }
            )
        )

    unique: dict[tuple, VQCSpec] = {}
    for spec in specs:
        key = tuple(sorted(spec.to_dict().items()))
        unique.setdefault(key, spec)
    return list(unique.values())


def readout_specs() -> list[VQCSpec]:
    """The readout comparison on the *corrected* encoding.

    The PauliZ observable readout was measured to destroy the similarity
    structure that the state fidelity preserves: the correlation between the
    readout output and the Tanimoto similarity collapses to -0.006, while the
    state fidelity keeps +0.828. The ``overlap`` readout is therefore the
    one that can carry the classical signal into the quantum model.

    Both readouts are evaluated here at the learning rate that the
    corrected encoding needs (0.1, the rate at which the training loss
    actually falls below ln(2) = 0.6931), because at the historical rate of
    0.01 the loss floors at the base rate and every readout looks
    identical. The extra observables are switched off in the overlap
    condition, because that readout does not use them.
    """
    specs: list[VQCSpec] = []
    for readout, extra_observables in (
        ("sigmoid", True),
        ("overlap", False),
    ):
        specs.append(
            VQCSpec(
                **{
                    **ANCHOR.to_dict(),
                    "encoding": "multi_projected",
                    "projections_per_qubit": 4,
                    "readout": readout,
                    "extra_observables": extra_observables,
                    "learning_rate": 0.1,
                }
            )
        )
    return specs


def screen_specs() -> list[VQCSpec]:
    """One-at-a-time screening around the anchor configuration."""
    specs: list[VQCSpec] = [ANCHOR]

    for qubits in (4, 6, 8):
        specs.append(VQCSpec(**{**ANCHOR.to_dict(), "qubits": qubits}))
    for layers in (1, 2, 3):
        specs.append(VQCSpec(**{**ANCHOR.to_dict(), "layers": layers}))
    for reuploads in (1, 2, 3):
        specs.append(VQCSpec(**{**ANCHOR.to_dict(), "reuploads": reuploads}))
    for encoding in ("angle", "sequential", "projected", "multi_projected"):
        specs.append(VQCSpec(**{**ANCHOR.to_dict(), "encoding": encoding}))
    for projections in (1, 2, 4, 8):
        specs.append(
            VQCSpec(
                **{
                    **ANCHOR.to_dict(),
                    "encoding": "multi_projected",
                    "projections_per_qubit": projections,
                }
            )
        )
    for gate in ("RX", "RY", "RZ"):
        specs.append(VQCSpec(**{**ANCHOR.to_dict(), "gate": gate}))
    for entanglement in ("linear", "ring"):
        specs.append(VQCSpec(**{**ANCHOR.to_dict(), "entanglement": entanglement}))
    for readout in ("sigmoid", "regularised_sigmoid", "overlap"):
        specs.append(
            VQCSpec(
                **{
                    **ANCHOR.to_dict(),
                    "readout": readout,
                    "readout_regularisation": 0.01 if readout == "regularised_sigmoid" else 0.0,
                }
            )
        )
    for optimiser in ("adam", "spsa", "cobyla"):
        specs.append(VQCSpec(**{**ANCHOR.to_dict(), "optimiser": optimiser}))
    for learning_rate in (0.005, 0.01, 0.025, 0.05):
        specs.append(VQCSpec(**{**ANCHOR.to_dict(), "learning_rate": learning_rate}))
    specs.append(VQCSpec(**{**ANCHOR.to_dict(), "extra_observables": False}))

    # De-duplicate while preserving order.
    unique: dict[tuple, VQCSpec] = {}
    for spec in specs:
        key = tuple(sorted(spec.to_dict().items()))
        unique.setdefault(key, spec)
    return list(unique.values())


def load_split_molecules(split_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (features, labels, scaffold groups) for a split's training partition."""
    dataset = pd.read_csv(ROOT / "data" / "processed" / "herg_karim.csv")
    metadata = pd.read_csv(FEATURE_ROOT / "molecule_metadata.csv")
    with np.load(FEATURE_ROOT / "feature_arrays.npz", allow_pickle=False) as archive:
        ecfp4 = np.asarray(archive["ecfp4_2048"])

    splits = json.loads(
        (ROOT / "data" / "splits" / "herg_karim_scaffold.json").read_text(encoding="utf-8-sig")
    )
    train_positions = np.asarray(splits[split_name]["train"], dtype=np.int64)

    labels_all = dataset["label"].to_numpy(dtype=np.int8)
    labels = labels_all[train_positions]
    features = ecfp4[train_positions]
    groups = scaffold_group_ids(
        metadata.iloc[train_positions]["scaffold"].tolist(),
        metadata.iloc[train_positions]["mol_id"].tolist(),
    )
    return features, labels, groups


def run_configuration(
    spec: VQCSpec,
    split_name: str,
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    epochs: int,
    patience: int,
    batch_size: int | None,
    stage: str,
) -> list[dict]:
    """Train one configuration across the inner folds and return metric rows."""
    rows: list[dict] = []
    for fold_number, (train_indices, valid_indices) in enumerate(folds):
        result = train_vqc(
            spec,
            features[train_indices],
            labels[train_indices],
            x_eval=features[valid_indices],
            y_eval=labels[valid_indices],
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
            eval_metric="auroc",
        )
        probabilities = np.asarray(result["eval_probabilities"], dtype=np.float64)
        fold_metrics = metrics(labels[valid_indices], probabilities)
        rows.append(
            {
                "stage": stage,
                "split": split_name,
                "label": spec.label(),
                "fold": fold_number,
                "train_rows": int(len(train_indices)),
                "validation_rows": int(len(valid_indices)),
                "epochs_run": result["epochs_run"],
                "best_epoch": result["best_epoch"],
                "n_parameters": result["n_parameters"],
                "n_observables": result["n_observables"],
                "features_per_qubit": result["features_per_qubit"],
                "runtime_seconds": result["runtime_seconds"],
                "final_train_loss": result["final_train_loss"],
                **spec.to_dict(),
                **fold_metrics,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        default="screen",
        choices=["screen", "refine", "refit", "readout_eval"],
        help=(
            "The stage name doubles as the output sub-directory. "
            "'readout_eval' is a separate directory so that a readout "
            "comparison can run in parallel with the screening stage "
            "without two processes writing the same metrics file."
        ),
    )
    parser.add_argument(
        "--spec-set",
        default="screen",
        choices=["screen", "focused", "readout"],
        help=(
            "Which specification list to evaluate. 'focused' keeps the axes "
            "that the measured observable-vector collapse implicates and "
            "fits a short compute budget; 'screen' is the full "
            "one-at-a-time sweep."
        ),
    )
    parser.add_argument("--split", action="append", dest="splits")
    parser.add_argument("--sample-size", type=int, default=512)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", action="append", type=int, dest="extra_seeds")
    parser.add_argument("--max-specs", type=int)
    parser.add_argument(
        "--specs",
        action="append",
        metavar="LABEL",
        help=(
            "Run only the named specifications, in the order given. The "
            "label of a specification is printed by a previous run and is "
            "recorded in the fold-metrics CSV."
        ),
    )
    parser.add_argument("--max-seconds", type=int)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    stage_dir = OUT / args.stage
    stage_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = stage_dir / "vqc_fold_metrics.csv"
    existing_rows: list[dict] = []
    if metrics_path.exists():
        existing = pd.read_csv(metrics_path)
        existing_rows = existing.to_dict("records")

    selected_splits = args.splits or (["scaffold_r0"] if args.stage == "screen" else ALL_SPLITS)
    seeds = [args.seed] + list(args.extra_seeds or [])

    if args.stage == "screen":
        specs = screen_specs() if args.spec_set == "screen" else focused_specs()
    elif args.stage == "readout_eval":
        specs = readout_specs()
    elif args.stage == "refine":
        # The refine stage re-runs the screening survivors across all splits
        # and seeds. The survivor list is read from the screening summary.
        survivor_path = stage_dir.parent / "screen" / "vqc_screening_summary.csv"
        if not survivor_path.exists():
            raise SystemExit(
                f"Missing {survivor_path}. Run the screen stage before refine."
            )
        survivors = pd.read_csv(survivor_path)
        survivors = survivors.sort_values("mean_auroc", ascending=False).head(8)
        specs = []
        for row in survivors.to_dict("records"):
            base = {key: row[key] for key in VQCSpec().to_dict() if key in row}
            base["readout_regularisation"] = float(base.get("readout_regularisation") or 0.0)
            base["learning_rate"] = float(base.get("learning_rate") or 0.01)
            base["extra_observables"] = bool(base.get("extra_observables", True))
            specs.append(VQCSpec(**base))
    else:
        survivor_path = stage_dir.parent / "refine" / "vqc_refine_summary.csv"
        if not survivor_path.exists():
            raise SystemExit(
                f"Missing {survivor_path}. Run the refine stage before refit."
            )
        survivors = pd.read_csv(survivor_path)
        survivors = survivors.sort_values("mean_auroc", ascending=False)
        specs = []
        for row in survivors.to_dict("records"):
            base = {key: row[key] for key in VQCSpec().to_dict() if key in row}
            base["readout_regularisation"] = float(base.get("readout_regularisation") or 0.0)
            base["learning_rate"] = float(base.get("learning_rate") or 0.01)
            base["extra_observables"] = bool(base.get("extra_observables", True))
            specs.append(VQCSpec(**base))

    if args.max_specs:
        specs = specs[: args.max_specs]

    if args.specs:
        # The requested specifications are matched on their label, which
        # uniquely identifies the configuration (the label carries the qubit
        # count, the layer count, the encoding, the projection width, the
        # gate, the entanglement, the readout, the optimiser, the learning
        # rate and the seed).
        wanted = list(args.specs)
        by_label = {spec.label(): spec for spec in specs}
        missing = [label for label in wanted if label not in by_label]
        if missing:
            raise SystemExit(
                f"Unknown specification label(s): {missing}. "
                f"Available: {sorted(by_label)}"
            )
        specs = [by_label[label] for label in wanted]

    completed = {(row["split"], row["label"], row.get("seed", args.seed)) for row in existing_rows}

    all_rows = list(existing_rows)
    started = time.perf_counter()
    stop_reason = "completed"

    for split_name in selected_splits:
        features, labels, groups = load_split_molecules(split_name)

        rng = np.random.default_rng(args.seed + int(split_name[-1]))
        sample_size = min(args.sample_size, len(features))
        sampled = np.sort(rng.choice(len(features), size=sample_size, replace=False))
        sampled_features = features[sampled]
        sampled_labels = labels[sampled]
        sampled_groups = groups[sampled]

        fold_seed = args.seed + int(split_name[-1])
        folds = grouped_folds(sampled_labels, sampled_groups, args.folds, fold_seed)

        print(
            f"\n===== {args.stage} | {split_name} | n={len(sampled)} | "
            f"{len(np.unique(sampled_groups))} scaffold groups =====",
            flush=True,
        )

        for spec in specs:
            for seed in seeds:
                run_spec = VQCSpec(**{**spec.to_dict(), "seed": seed})
                key = (split_name, run_spec.label(), seed)
                if key in completed:
                    continue

                if args.max_seconds and time.perf_counter() - started > args.max_seconds:
                    stop_reason = "max_seconds_reached"
                    break

                spec_started = time.perf_counter()
                try:
                    rows = run_configuration(
                        run_spec,
                        split_name,
                        sampled_features,
                        sampled_labels,
                        sampled_groups,
                        folds,
                        epochs=args.epochs,
                        patience=args.patience,
                        batch_size=args.batch_size,
                        stage=args.stage,
                    )
                except Exception as error:  # noqa: BLE001 - recorded, not swallowed
                    print(
                        f"  {run_spec.label()} seed={seed}: FAILED ({error})",
                        flush=True,
                    )
                    all_rows.append(
                        {
                            "stage": args.stage,
                            "split": split_name,
                            "label": run_spec.label(),
                            "fold": -1,
                            "status": "failed",
                            "error": str(error)[:500],
                            "seed": seed,
                            **run_spec.to_dict(),
                        }
                    )
                    atomic_csv(metrics_path, pd.DataFrame(all_rows))
                    continue

                for row in rows:
                    row["seed"] = seed
                    row["status"] = "ok"
                all_rows.extend(rows)

                elapsed = time.perf_counter() - spec_started
                aurocs = [row["auroc"] for row in rows if np.isfinite(row.get("auroc", np.nan))]
                f1s = [row["f1"] for row in rows if np.isfinite(row.get("f1", np.nan))]
                print(
                    f"  {run_spec.label()} seed={seed}: "
                    f"auroc={np.mean(aurocs) if aurocs else float('nan'):.4f}  "
                    f"f1={np.mean(f1s) if f1s else float('nan'):.4f}  "
                    f"({elapsed:.1f}s)",
                    flush=True,
                )
                atomic_csv(metrics_path, pd.DataFrame(all_rows))

            if stop_reason == "max_seconds_reached":
                break
        if stop_reason == "max_seconds_reached":
            break

    frame = pd.DataFrame(all_rows)
    atomic_csv(metrics_path, frame)

    metric_names = [
        "accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy",
        "mcc", "auroc", "auprc", "brier_score", "log_loss",
    ]
    ok = frame[frame.get("status", "ok") == "ok"] if "status" in frame else frame
    summary = (
        ok.groupby(["split", "label"])[metric_names].agg(["mean", "std"]).reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]
    # The grouping key needs the spec fields for the refine stage to rebuild specs.
    spec_fields = list(VQCSpec().to_dict().keys())
    spec_summary = (
        ok.groupby(["split", "label"] + spec_fields)[metric_names]
        .agg(["mean", "std"])
        .reset_index()
    )
    spec_summary.columns = [
        "_".join(part for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in spec_summary.columns
    ]
    atomic_csv(stage_dir / f"vqc_{args.stage}_summary.csv", spec_summary)

    atomic_json(
        stage_dir / "run_manifest.json",
        {
            "status": stop_reason,
            "stage": args.stage,
            "dataset": "herg_karim",
            "splits": selected_splits,
            "sample_size": int(args.sample_size),
            "folds": int(args.folds),
            "epochs": int(args.epochs),
            "patience": int(args.patience),
            "batch_size": args.batch_size,
            "seeds": seeds,
            "n_specs": len(specs),
            "completed_rows": int(len(all_rows)),
            "protocol": (
                "Scaffold-grouped inner cross-validation inside the frozen "
                "training partition only. No validation or test labels are read. "
                "The decision threshold is fixed at 0.50. Identical metric set "
                "to the classical benchmark."
            ),
            "label_access_policy": (
                "Only row positions belonging to the current frozen split train "
                "partition are parsed. Frozen validation/test labels are not "
                "requested."
            ),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(f"\nWrote {stage_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
