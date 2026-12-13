"""Run the isolated, cached-feature grouped-CV classical benchmark v2."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.classical_v2 import MODEL_NAMES, run_v2


def main() -> int:
    root = ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Run a bounded cached-feature timing pilot")
    parser.add_argument("--split", action="append", dest="splits")
    parser.add_argument("--model", action="append", dest="models", choices=MODEL_NAMES)
    parser.add_argument("--representation", action="append", dest="representations")
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--max-seconds", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    config_path = root / "configs" / "classical_benchmark_v2.yaml"
    split_names = args.splits
    representations = args.representations
    max_candidates = args.max_candidates
    sample_size = args.sample_size
    max_seconds = args.max_seconds

    if args.pilot:
        split_names = split_names or ["scaffold_r0"]
        representations = representations or ["ecfp4_2048"]
        max_candidates = max_candidates or 1
        sample_size = sample_size or 1024
        max_seconds = max_seconds or 300
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir = Path(args.output_dir) if args.output_dir else (
            root / "results" / "paper_replication" / "classical_v2" / "timing_pilot" / stamp
        )
    else:
        output_dir = Path(args.output_dir) if args.output_dir else (
            root
            / "results"
            / "paper_replication"
            / "classical_v2"
            / "grouped_cv"
            / "herg_karim"
        )

    if not output_dir.is_absolute():
        output_dir = root / output_dir
    results = run_v2(
        root,
        config_path,
        output_dir=output_dir,
        split_names=split_names,
        model_names=args.models,
        representations=representations,
        max_candidates=max_candidates,
        sample_size=sample_size,
        max_seconds=max_seconds,
    )
    print(f"Status: {results['manifest']['status']}")
    print(f"Output: {results['output_dir']}")
    print(f"Completed candidate/fold metrics: {len(results['fold_metrics'])}")
    if args.pilot:
        print(
            "Pilot scope is limited; rerun with the same --output-dir to resume "
            "or a different output directory for a new pilot."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
