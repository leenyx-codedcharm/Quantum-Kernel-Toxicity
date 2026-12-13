"""Run approved grouped-CV selection for the secondary hERG and DILI datasets."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.classical_secondary import run_secondary_grouped_cv


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("herg", "dili"), required=True)
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = run_secondary_grouped_cv(root, arguments.dataset)
    print(f"Status: {result['manifest']['status']}")
    print(f"Completed candidates: {result['manifest']['completed_candidates']}")
    print(f"Results: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
