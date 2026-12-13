"""Prepare separate expanded QERE-hERG scaffold-r0 feature cohorts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.qere_expanded import prepare_expanded_features


def main() -> int:
    result = prepare_expanded_features(ROOT)
    manifest = result["manifest"]
    print(f"Status: {manifest['status']}")
    print(f"Molecules verified: {manifest['molecule_count_verified']}")
    print(f"Cohorts: {', '.join(manifest['cohorts'])}")
    print(f"Manifest: {result['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
