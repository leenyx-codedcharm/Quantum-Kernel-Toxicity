"""Select hERG_Karim classical settings using training-only scaffold CV."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.classical_benchmark import run_grouped_cv_selection


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    result = run_grouped_cv_selection(root)
    print(f"Status: {result['manifest']['status']}")
    print(f"Completed candidates: {result['manifest']['completed_candidates']}")
    print(f"Results: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
