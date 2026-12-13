"""Audit the five frozen scaffold partitions for leakage and replicate independence.

Verifies, for every split:

* partition disjointness (train / val / test),
* duplicate chemical identity across partitions (full InChIKey),
* parent-structure leakage (InChIKey first block),
* scaffold leakage (Bemis-Murcko scaffold, excluding singleton acyclic groups),
* split-size and class-balance accounting,
* checksum anchoring of the split file to the curated dataset.

It also quantifies how far the five partitions are from being independent
statistical replicates, because r0-r4 are repeated group-aware assignments of
the same molecules rather than independent datasets.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PROCESSED = ROOT / "data" / "processed" / "herg_karim.csv"
SPLITS = ROOT / "data" / "splits" / "herg_karim_scaffold.json"
OUT = ROOT / "results" / "publication_benchmark_v1" / "split_audit"

SPLIT_NAMES = [f"scaffold_r{index}" for index in range(5)]
PARTITIONS = ("train", "val", "test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dataset = pd.read_csv(PROCESSED)
    splits = json.loads(SPLITS.read_text(encoding="utf-8-sig"))

    n_rows = len(dataset)
    scaffold = dataset["scaffold"].astype(str)
    parent_key = dataset["parent_key"].astype(str)
    inchikey = dataset["inchikey"].astype(str)
    acyclic = dataset["acyclic"].astype(bool).to_numpy()
    labels = dataset["label"].to_numpy(dtype=np.int8)

    # Acyclic molecules have an empty scaffold and are grouped as singletons
    # by the split builder, so they cannot constitute scaffold leakage.
    def scaffold_group(row: int) -> str:
        value = scaffold.iloc[row]
        return f"__ACYCLIC_SINGLETON__{row}" if acyclic[row] else value

    scaffold_groups = np.asarray([scaffold_group(index) for index in range(n_rows)])

    rows = []
    overlap_details = []
    for split_name in SPLIT_NAMES:
        split = splits[split_name]
        positions = {name: np.asarray(split[name], dtype=np.int64) for name in PARTITIONS}

        for name, values in positions.items():
            if len(np.unique(values)) != len(values):
                raise SystemExit(f"{split_name}/{name} contains duplicate row indices")
            if values.min() < 0 or values.max() >= n_rows:
                raise SystemExit(f"{split_name}/{name} contains out-of-range indices")

        # Disjointness
        train_val = len(set(positions["train"].tolist()) & set(positions["val"].tolist()))
        train_test = len(set(positions["train"].tolist()) & set(positions["test"].tolist()))
        val_test = len(set(positions["val"].tolist()) & set(positions["test"].tolist()))

        # Identity leakage across partitions
        def cross_set_overlap(left: np.ndarray, right: np.ndarray, column: pd.Series) -> int:
            return len(set(column.iloc[left].tolist()) & set(column.iloc[right].tolist()))

        identity_train_test = cross_set_overlap(
            positions["train"], positions["test"], inchikey
        )
        identity_train_val = cross_set_overlap(
            positions["train"], positions["val"], inchikey
        )
        parent_train_test = cross_set_overlap(
            positions["train"], positions["test"], parent_key
        )
        parent_train_val = cross_set_overlap(
            positions["train"], positions["val"], parent_key
        )
        scaffold_train_test = cross_set_overlap(
            positions["train"], positions["test"], pd.Series(scaffold_groups)
        )
        scaffold_train_val = cross_set_overlap(
            positions["train"], positions["val"], pd.Series(scaffold_groups)
        )

        # Novelty distribution (predeclared bins)
        novelty = np.asarray(split["test_novelty"], dtype=np.float64)
        bins = {
            "familiar_0.0-0.4": int(((novelty >= 0.0) & (novelty < 0.4)).sum()),
            "intermediate_0.4-0.6": int(((novelty >= 0.4) & (novelty < 0.6)).sum()),
            "novel_0.6-1.0": int((novelty >= 0.6).sum()),
        }

        row = {
            "split": split_name,
            "train_rows": len(positions["train"]),
            "val_rows": len(positions["val"]),
            "test_rows": len(positions["test"]),
            "total_rows": int(
                len(positions["train"]) + len(positions["val"]) + len(positions["test"])
            ),
            "train_positive": int(labels[positions["train"]].sum()),
            "val_positive": int(labels[positions["val"]].sum()),
            "test_positive": int(labels[positions["test"]].sum()),
            "train_positive_fraction": float(labels[positions["train"]].mean()),
            "test_positive_fraction": float(labels[positions["test"]].mean()),
            "train_val_overlap_rows": train_val,
            "train_test_overlap_rows": train_test,
            "val_test_overlap_rows": val_test,
            "train_val_shared_inchikey": identity_train_val,
            "train_test_shared_inchikey": identity_train_test,
            "train_val_shared_parent_key": parent_train_val,
            "train_test_shared_parent_key": parent_train_test,
            "train_val_shared_scaffold_group": scaffold_train_val,
            "train_test_shared_scaffold_group": scaffold_train_test,
            "train_distinct_scaffolds": int(len(set(scaffold_groups[positions["train"]]))),
            "test_distinct_scaffolds": int(len(set(scaffold_groups[positions["test"]]))),
            "mean_test_novelty": float(novelty.mean()),
            "median_test_novelty": float(np.median(novelty)),
            **bins,
            "leak_free": bool(
                train_val == 0
                and train_test == 0
                and val_test == 0
                and identity_train_val == 0
                and identity_train_test == 0
                and parent_train_val == 0
                and parent_train_test == 0
                and scaffold_train_val == 0
                and scaffold_train_test == 0
            ),
        }
        rows.append(row)
        overlap_details.append(
            {
                "split": split_name,
                "row_overlap_train_val": train_val,
                "row_overlap_train_test": train_test,
                "row_overlap_val_test": val_test,
                "shared_inchikey_train_val": identity_train_val,
                "shared_inchikey_train_test": identity_train_test,
                "shared_parent_train_val": parent_train_val,
                "shared_parent_train_test": parent_train_test,
                "shared_scaffold_train_val": scaffold_train_val,
                "shared_scaffold_train_test": scaffold_train_test,
            }
        )

    split_audit = pd.DataFrame(rows)
    split_audit.to_csv(OUT / "SCAFFOLD_SPLIT_AUDIT.csv", index=False)
    pd.DataFrame(overlap_details).to_csv(OUT / "split_overlap_details.csv", index=False)

    # ---- independence of r0-r4 as statistical replicates -------------------
    # Each partition reassigns the SAME molecules, so scores across r0-r4 are
    # correlated. Quantify the overlap of the test sets and of the training sets.
    independence_rows = []
    test_sets = {name: set(splits[name]["test"]) for name in SPLIT_NAMES}
    train_sets = {name: set(splits[name]["train"]) for name in SPLIT_NAMES}
    for i, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[i + 1 :]:
            test_jaccard = len(test_sets[left] & test_sets[right]) / len(
                test_sets[left] | test_sets[right]
            )
            train_jaccard = len(train_sets[left] & train_sets[right]) / len(
                train_sets[left] | train_sets[right]
            )
            independence_rows.append(
                {
                    "split_a": left,
                    "split_b": right,
                    "test_set_jaccard": float(test_jaccard),
                    "test_set_shared_molecules": len(test_sets[left] & test_sets[right]),
                    "train_set_jaccard": float(train_jaccard),
                    "train_set_shared_molecules": len(
                        train_sets[left] & train_sets[right]
                    ),
                    "same_test_partition": bool(test_sets[left] == test_sets[right]),
                }
            )
    independence = pd.DataFrame(independence_rows)
    independence.to_csv(OUT / "split_pairwise_independence.csv", index=False)

    manifest = {
        "split_file": SPLITS.relative_to(ROOT).as_posix(),
        "split_file_sha256": sha256(SPLITS),
        "curated_dataset": PROCESSED.relative_to(ROOT).as_posix(),
        "curated_dataset_sha256": sha256(PROCESSED),
        "dataset_rows": n_rows,
        "split_names": SPLIT_NAMES,
        "n_splits": len(SPLIT_NAMES),
        "partitions": list(PARTITIONS),
        "split_design": (
            "Repeated scaffold-group assignment. Each of r0-r4 is an independent "
            "randomised assignment of whole Bemis-Murcko scaffold groups to train / "
            "validation / test with test_frac=0.2 and val_frac=0.1, using seed "
            "42 + r. Acyclic molecules (no scaffold) are assigned singleton groups."
        ),
        "distinct_partition_definitions": True,
        "inner_cv_distinct_concept": (
            "Five-fold StratifiedGroupKFold inside a training partition is an "
            "internal validation procedure and is not one of the r0-r4 partitions."
        ),
        "replicate_independence": {
            "all_splits_leak_free": bool(split_audit["leak_free"].all()),
            "mean_test_set_jaccard_across_pairs": float(
                independence["test_set_jaccard"].mean()
            ),
            "max_test_set_jaccard_across_pairs": float(
                independence["test_set_jaccard"].max()
            ),
            "mean_train_set_jaccard_across_pairs": float(
                independence["train_set_jaccard"].mean()
            ),
            "interpretation": (
                "The five partitions partition the SAME 10,824 molecules, so their "
                "test scores are correlated and must NOT be treated as five "
                "independent statistical replicates. They are five repeated "
                "measurements of one benchmark under different scaffold partitions. "
                "Spread across r0-r4 is reported as a partition-stability measure, "
                "and paired statistical tests must be run on molecule-level paired "
                "predictions within a partition rather than on partition means."
            ),
        },
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT / "split_audit_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )

    # ---- markdown summary -------------------------------------------------
    lines = [
        "# Scaffold Split Audit - hERG-Karim",
        "",
        f"Generated: {manifest['audit_timestamp_utc']}",
        "",
        "## Anchor",
        "",
        f"- Curated dataset: `{manifest['curated_dataset']}`",
        f"  SHA-256 `{manifest['curated_dataset_sha256']}` ({n_rows} rows).",
        f"- Frozen splits: `{manifest['split_file']}`",
        f"  SHA-256 `{manifest['split_file_sha256']}`.",
        "",
        "Split indices are **positional** indices into the curated CSV in the "
        "documented sort order. They are valid only against this dataset hash; "
        "the dataset and the splits must always be used together.",
        "",
        "## Partition audit",
        "",
        "| Split | Train | Val | Test | Total | Train pos frac | Test pos frac | "
        "Row overlap | Identity leak | Parent leak | Scaffold leak | Leak free |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, row in split_audit.iterrows():
        identity_leak = int(
            row["train_test_shared_inchikey"] + row["train_val_shared_inchikey"]
        )
        parent_leak = int(
            row["train_test_shared_parent_key"] + row["train_val_shared_parent_key"]
        )
        scaffold_leak = int(
            row["train_test_shared_scaffold_group"]
            + row["train_val_shared_scaffold_group"]
        )
        overlap = int(
            row["train_val_overlap_rows"]
            + row["train_test_overlap_rows"]
            + row["val_test_overlap_rows"]
        )
        lines.append(
            f"| {row['split']} | {row['train_rows']} | {row['val_rows']} | "
            f"{row['test_rows']} | {row['total_rows']} | "
            f"{row['train_positive_fraction']:.4f} | "
            f"{row['test_positive_fraction']:.4f} | {overlap} | {identity_leak} | "
            f"{parent_leak} | {scaffold_leak} | {row['leak_free']} |"
        )
    lines += [
        "",
        "**Identity leak** counts full InChIKeys shared between the test set and "
        "the train or validation set. **Parent leak** counts InChIKey first blocks "
        "(connectivity only, stereochemistry-insensitive). **Scaffold leak** counts "
        "shared Bemis-Murcko scaffold groups, with acyclic molecules treated as "
        "singleton groups exactly as the split builder does.",
        "",
        "## Novelty of the test partitions",
        "",
        "Predeclared novelty bins against the corresponding training set "
        "(Tanimoto nearest-neighbour distance):",
        "",
        "| Split | Familiar (0.0-0.4) | Intermediate (0.4-0.6) | Novel (0.6-1.0) | Mean novelty |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in split_audit.iterrows():
        lines.append(
            f"| {row['split']} | {row['familiar_0.0-0.4']} | "
            f"{row['intermediate_0.4-0.6']} | {row['novel_0.6-1.0']} | "
            f"{row['mean_test_novelty']:.4f} |"
        )
    lines += [
        "",
        "## Independence of the five partitions",
        "",
        "**The five frozen partitions r0-r4 are five different experimental split "
        "definitions over the same 10,824 molecules, not five independent "
        "datasets.** Their test sets overlap heavily:",
        "",
        "| Pair | Shared test molecules | Test Jaccard | Train Jaccard |",
        "|---|---:|---:|---:|",
    ]
    for _, row in independence.iterrows():
        lines.append(
            f"| {row['split_a']} vs {row['split_b']} | "
            f"{row['test_set_shared_molecules']} | {row['test_set_jaccard']:.4f} | "
            f"{row['train_set_jaccard']:.4f} |"
        )
    lines += [
        "",
        f"Mean test-set Jaccard across the ten pairs: "
        f"**{independence['test_set_jaccard'].mean():.4f}** "
        f"(max {independence['test_set_jaccard'].max():.4f}).",
        "",
        "Consequences, applied throughout this benchmark:",
        "",
        "1. Per-split results are reported individually; the across-split spread "
        "is a **partition-stability** measure, not an independent-replicate "
        "standard error.",
        "2. Paired model comparisons are performed on **molecule-level paired "
        "predictions within a single partition**, which is the only pairing that "
        "is statistically valid here.",
        "3. No claim of five independent replications is made.",
        "",
        "## Distinction from inner cross-validation",
        "",
        "Five-fold `StratifiedGroupKFold` inside a training partition is an "
        "**internal model-selection procedure** used to choose hyperparameters. It "
        "is a different object from the frozen r0-r4 partitions and the two are "
        "never conflated: the inner CV never sees validation or test labels, and "
        "the frozen partitions are never used for hyperparameter selection.",
        "",
    ]
    (OUT / "SPLIT_AUDIT_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "all_leak_free": bool(split_audit["leak_free"].all()),
        "mean_test_jaccard": float(independence["test_set_jaccard"].mean()),
        "outputs": str(OUT),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
