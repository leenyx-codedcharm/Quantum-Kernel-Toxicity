"""Stage A of the publication classical benchmark.

Completes every model family on the primary representation across the five
frozen scaffold partitions, resuming from the existing partial Random Forest
checkpoints instead of restarting them.

Stage A answers the core question of the benchmark: which classical model
family performs best on a scaffold-separated hERG split. Feature-representation
ablation is handled separately by Stage B.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.classical_v2 import MODEL_NAMES, run_v2

PRIMARY_REPRESENTATION = "ecfp4_rdkit_2d_14"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", action="append", dest="splits")
    parser.add_argument("--model", action="append", dest="models", choices=MODEL_NAMES)
    parser.add_argument("--representation", default=PRIMARY_REPRESENTATION)
    parser.add_argument("--max-candidates", type=int, default=12)
    parser.add_argument("--max-seconds", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else ROOT
        / "results"
        / "publication_benchmark_v1"
        / "classical"
        / "stage_a_model_families"
    )

    results = run_v2(
        ROOT,
        ROOT / "configs" / "classical_benchmark_v2.yaml",
        output_dir=output_dir,
        split_names=args.splits,
        model_names=args.models,
        representations=[args.representation],
        max_candidates=args.max_candidates,
        sample_size=None,
        max_seconds=args.max_seconds,
    )
    manifest = results["manifest"]
    print(json.dumps({
        "status": manifest["status"],
        "output_dir": str(results["output_dir"]),
        "completed_candidate_folds": manifest.get("completed_candidate_folds"),
        "updated_at_utc": manifest.get("updated_at_utc"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
