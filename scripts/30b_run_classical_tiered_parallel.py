"""Run a classical tier with one worker process per frozen partition.

The tiered runner (``30_run_classical_tiered.py``) processes the five frozen
partitions sequentially, which leaves most of the machine idle: the dominant
model families (Gradient Boosting, the RBF SVM, the MLP) fit on a single
thread each, so one worker uses about one of the machine's twelve logical
processors.

This driver launches one worker per partition into its own output
directory, so the per-partition metric CSV files never race, and then merges
the per-partition results back into the tier directory.

The scientific protocol is unchanged: every partition still receives the full
configured candidate budget, the same scaffold-grouped inner folds, and the
same estimator construction. Only the *order* in which the partitions are
computed changes.

Each worker writes its own ``candidate_fold_metrics.csv`` and its own
checkpoints. The merge step concatenates the metric rows, rebuilds the
candidate summaries and the out-of-fold prediction tables from the merged
rows, and re-runs the tier's report writer. Checkpoints are copied into the
merged tier directory so that a later resume of the merged tier does not
recompute the finished folds.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from qktox.classical_v2 import MODEL_NAMES

ALL_SPLITS = [f"scaffold_r{index}" for index in range(5)]
PACKAGE = ROOT / "results" / "publication_benchmark_v1"


def tier_directory(tier_name: str) -> Path:
    return PACKAGE / "classical" / "tiers" / tier_name


def run_worker(
    tier: str,
    split: str,
    n_jobs: int,
    log_dir: Path,
    candidate_indices: dict[str, list[int]] | None = None,
    max_seconds: int | None = None,
    models: list[str] | None = None,
    representations: list[str] | None = None,
) -> int:
    """Run one partition of one tier in its own output directory.

    The worker directory is seeded with the checkpoints that already exist in
    the merged tier directory for this partition, so that the work a previous
    sequential run already completed is not repeated.
    """
    tier_dir = tier_directory(tier)
    worker_dir = tier_dir / "workers" / split
    worker_dir.mkdir(parents=True, exist_ok=True)
    seed_source = tier_dir / "checkpoints" / split
    if seed_source.is_dir():
        shutil.copytree(seed_source, worker_dir / "checkpoints", dirs_exist_ok=True)
    seed_metrics = tier_dir / "candidate_fold_metrics.csv"
    worker_metrics = worker_dir / "candidate_fold_metrics.csv"
    if seed_metrics.is_file() and not worker_metrics.is_file():
        frame = pd.read_csv(seed_metrics)
        frame = frame[frame["split"].astype(str) == split]
        if not frame.empty:
            frame.to_csv(worker_metrics, index=False)

    log_path = log_dir / f"{tier}_{split}.log"
    command = [
        str(ROOT / ".venv" / "Scripts" / "python.exe"),
        str(ROOT / "scripts" / "30_run_classical_tiered.py"),
        "--tier",
        tier,
        "--split",
        split,
        "--output-dir",
        str(worker_dir),
        "--n-jobs",
        str(n_jobs),
    ]
    for model_name, indices in (candidate_indices or {}).items():
        command += ["--candidate-indices", f"{model_name}={','.join(map(str, indices))}"]
    for model_name in models or []:
        command += ["--model", model_name]
    for representation in representations or []:
        command += ["--representation", representation]
    if max_seconds is not None:
        command += ["--max-seconds", str(max_seconds)]
    with log_path.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
    return process.pid


def merge(tier: str, splits: list[str]) -> dict:
    """Merge the per-partition worker outputs into the tier directory."""
    import numpy as np

    from qktox.classical_v2 import (
        _atomic_csv,
        _ensemble_outputs,
        _load_inputs,
        _selected_oof_predictions,
        _summary_frame,
        _threshold_frame,
        _write_report,
    )
    import yaml

    tier_dir = tier_directory(tier)
    worker_root = tier_dir / "workers"
    frames = []
    for split in splits:
        path = worker_root / split / "candidate_fold_metrics.csv"
        if path.is_file():
            frames.append(pd.read_csv(path))
    if not frames:
        raise SystemExit(f"No worker produced metrics for tier {tier}")
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(
        ["split", "model", "representation", "candidate_index", "fold"],
        kind="stable",
    ).reset_index(drop=True)
    _atomic_csv(tier_dir / "candidate_fold_metrics.csv", merged)

    # The checkpoints of the finished partitions are copied into the merged
    # tier directory so that a later resume of the merged tier picks them up
    # instead of recomputing them.
    #
    # The canonical checkpoint layout is
    # ``<output>/checkpoints/<split>/<model>__<representation>/candidate_NN/fold_M.npz``
    # (see ``qktox.classical_v2._checkpoint_path``). A worker directory can
    # additionally hold *stale* directories from an older layout that lacked
    # the split level; those are skipped rather than copied, because copying
    # them would place the checkpoints at a path the runner never reads.
    for split in splits:
        source = worker_root / split / "checkpoints"
        if not source.is_dir():
            continue
        for checkpoint in sorted(source.glob("*/*/*/*.npz")):
            parts = checkpoint.relative_to(source).parts
            if len(parts) != 4:
                continue
            destination = tier_dir / "checkpoints" / Path(*parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copy2(checkpoint, destination)

    config = yaml.safe_load(
        (ROOT / "configs" / "classical_benchmark_v2.yaml").read_text(encoding="utf-8")
    )
    metadata, _features, _coverage, _provenance = _load_inputs(ROOT, config)
    summary = _summary_frame(merged, 12)
    oof = _selected_oof_predictions(tier_dir, summary, metadata)
    ensemble_metrics, ensemble_oof = _ensemble_outputs(oof)
    thresholds = _threshold_frame(oof)

    manifest_path = tier_dir / "run_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"status": "merged", "scope": {}}
    )
    manifest["status"] = "merged"
    manifest["merged_from_workers"] = splits
    manifest["completed_candidate_folds"] = int(len(merged))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    _atomic_csv(tier_dir / "candidate_summary.csv", summary)
    _atomic_csv(tier_dir / "selected_oof_predictions.csv", oof)
    _atomic_csv(tier_dir / "oof_threshold_analysis.csv", thresholds)
    if not ensemble_metrics.empty:
        _atomic_csv(tier_dir / "ensemble_fold_metrics.csv", ensemble_metrics)
    if not ensemble_oof.empty:
        _atomic_csv(tier_dir / "ensemble_oof_predictions.csv", ensemble_oof)
    _write_report(tier_dir, manifest, summary, oof, ensemble_metrics)
    return {
        "tier": tier,
        "merged_rows": int(len(merged)),
        "splits": sorted(merged["split"].astype(str).unique().tolist()),
        "candidates": int(
            merged.groupby(["split", "model", "representation", "candidate_index"])
            .ngroups
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", required=True)
    parser.add_argument("--split", action="append", dest="splits")
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--log-dir", default=str(PACKAGE / "logs"))
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Skip launching workers and merge whatever the workers produced.",
    )
    parser.add_argument(
        "--candidate-indices",
        action="append",
        metavar="MODEL=0,2,4",
        help=(
            "Explicit non-contiguous candidate selection, forwarded to every "
            "worker. Used to narrow an expensive model family to the "
            "candidates that fit inside the remaining compute budget."
        ),
    )
    parser.add_argument(
        "--max-seconds",
        type=int,
        help="Per-worker wall-clock budget for the fits.",
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help="Restrict the workers to these model families.",
    )
    parser.add_argument(
        "--representation",
        action="append",
        dest="representations",
        help="Restrict the workers to these representations.",
    )
    args = parser.parse_args()

    candidate_indices: dict[str, list[int]] = {}
    for item in args.candidate_indices or []:
        if "=" not in item:
            raise SystemExit(f"--candidate-indices needs MODEL=0,2,4, got {item!r}")
        model_name, raw = item.split("=", 1)
        try:
            candidate_indices[model_name.strip()] = [
                int(part) for part in raw.split(",") if part.strip()
            ]
        except ValueError as error:
            raise SystemExit(f"Could not parse --candidate-indices {item!r}") from error

    splits = args.splits or ALL_SPLITS
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    if not args.merge_only:
        pids = []
        for split in splits:
            pid = run_worker(
                args.tier,
                split,
                args.n_jobs,
                log_dir,
                candidate_indices=candidate_indices or None,
                max_seconds=args.max_seconds,
                models=args.models,
                representations=args.representations,
            )
            pids.append((split, pid))
            print(f"launched {args.tier}/{split} pid={pid}", flush=True)
        # Wait for every worker, reporting as each finishes.
        pending = dict(pids)
        while pending:
            time.sleep(5)
            for split, pid in list(pending.items()):
                # The worker is a child of this process only while it runs;
                # check for the process through the subprocess list.
                still_running = subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     f"(Get-Process -Id {pid} -ErrorAction SilentlyContinue) -ne $null"],
                    capture_output=True,
                    text=True,
                ).stdout.strip().lower() == "true"
                if not still_running:
                    print(f"finished {args.tier}/{split} pid={pid}", flush=True)
                    del pending[split]
        print("all workers finished", flush=True)

    outcome = merge(args.tier, splits)
    print(json.dumps(outcome, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
