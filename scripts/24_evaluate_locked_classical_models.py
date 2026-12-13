"""Evaluate locked hERG_Karim classical models on frozen test sets."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.classical_evaluation import evaluate_locked_tests


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=("herg_karim", "herg", "dili"),
        default="herg_karim",
    )
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = evaluate_locked_tests(root, arguments.dataset)
    print(f"Status: {result['manifest']['status']}")
    print(f"Predictions: {result['manifest']['prediction_count']}")
    print(f"Results: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
