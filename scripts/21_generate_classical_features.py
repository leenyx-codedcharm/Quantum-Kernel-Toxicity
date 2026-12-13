"""Generate isolated ECFP4, RDKit 2D descriptor, and MACCS features."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.classical_features import generate_classical_features


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    result = generate_classical_features(root)
    manifest = result["manifest"]
    print(f"Feature output: {result['output_dir']}")
    print(f"Rows: {manifest['row_count']}")
    print(f"RDKit descriptors: {len(manifest['representations']['rdkit_2d']['descriptor_names'])}")
    print(f"Reused existing verified output: {result['reused']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
