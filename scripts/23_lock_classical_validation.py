"""Fit CV-selected hERG_Karim models and lock validation calibration settings."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.classical_locking import lock_validation_models


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=("herg_karim", "herg", "dili"),
        default="herg_karim",
    )
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = lock_validation_models(root, arguments.dataset)
    print(f"Status: {result['lock']['status']}")
    print(f"Locked models: {len(result['lock']['entries'])}")
    print(f"Results: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
