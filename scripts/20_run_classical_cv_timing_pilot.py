"""Run the bounded, training-only grouped-CV classical timing pilot."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.classical_cv import run_grouped_cv_timing_pilot


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    root = Path(__file__).resolve().parents[1]
    result = run_grouped_cv_timing_pilot(root)
    manifest = result["manifest"]
    print(f"Status: {manifest['status']}")
    print(f"Elapsed seconds: {manifest['elapsed_seconds']:.1f}")
    print(f"Completed model candidates: {manifest['completed_model_candidates']}")
    print(f"Results: {result['output_dir']}")
    return 0 if manifest["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
