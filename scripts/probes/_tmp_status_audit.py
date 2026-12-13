"""One-off audit of what checkpoints exist per tier/worker/model/candidate.

Used after the laptop restart to decide exactly which candidate-folds are
already done and must not be repeated.
"""
import collections
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIERS = ROOT / "results" / "publication_benchmark_v1" / "classical" / "tiers"

for tier in ("tier1_trees", "tier2_fast", "tier3_kernels"):
    tier_dir = TIERS / tier
    print(f"\n{'=' * 70}\n{tier}\n{'=' * 70}")

    # merged tier checkpoints
    merged = tier_dir / "checkpoints"
    if merged.is_dir():
        counts = collections.Counter()
        for path in merged.glob("*/*/*/*.npz"):
            parts = path.relative_to(merged).parts
            counts[(parts[0], parts[1], parts[2])] += 1
        for key in sorted(counts):
            print(f"  merged  {key[0]:<45} {key[1]} c{key[2][-2:]}  {counts[key]} folds")

    # worker checkpoints
    workers = tier_dir / "workers"
    if workers.is_dir():
        for worker in sorted(workers.iterdir()):
            counts = collections.Counter()
            for path in worker.glob("checkpoints/*/*/*/*.npz"):
                parts = path.relative_to(worker / "checkpoints").parts
                counts[(parts[0], parts[1], parts[2])] += 1
            if not counts:
                continue
            print(f"  -- worker {worker.name}")
            for key in sorted(counts):
                print(
                    f"     {key[0]:<43} {key[1]} c{key[2][-2:]}  {counts[key]} folds"
                )

    metrics = tier_dir / "candidate_fold_metrics.csv"
    if metrics.is_file():
        import pandas as pd

        frame = pd.read_csv(metrics)
        print(f"  metrics rows={len(frame)}")
        grouped = frame.groupby(["model", "representation", "split"]).size()
        for key, value in grouped.items():
            print(f"     {key[0]:<28} {key[1]:<22} {key[2]:<14} {value}")
