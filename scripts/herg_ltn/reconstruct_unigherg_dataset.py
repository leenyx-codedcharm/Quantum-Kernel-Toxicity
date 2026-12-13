"""Create a row-preserving working table from the authors' processed data card file."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from audit_utils import DATA_ROOT, RESULTS_ROOT, map_published_labels, write_json


def reconstruct(input_path: Path, output_path: Path) -> dict[str, object]:
    source = pd.read_csv(input_path, dtype={"id": "string", "std_smiles": "string", "classes": "string"})
    required = {"id", "std_smiles", "classes"}
    missing = required.difference(source.columns)
    if missing:
        raise ValueError(f"Processed source table is missing required columns: {sorted(missing)}")
    if source["std_smiles"].isna().any() or source["std_smiles"].str.strip().eq("").any():
        raise ValueError("Processed source table contains missing molecular structures")

    labels = map_published_labels(source["classes"])
    reconstructed = pd.DataFrame(
        {
            "mol_id": [f"unigherg_{index:06d}" for index in range(len(source))],
            "source_id": source["id"],
            "smiles": source["std_smiles"],
            "source_class": source["classes"],
            "label": labels,
            "source_attribution": "not_recorded_per_molecule",
        }
    )
    if reconstructed["mol_id"].duplicated().any():
        raise ValueError("Generated molecule IDs are not unique")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reconstructed.to_csv(output_path, index=False)
    return {
        "source_file": str(input_path),
        "output_file": str(output_path),
        "rows": len(reconstructed),
        "unique_mol_ids": int(reconstructed["mol_id"].nunique()),
        "class_counts": {str(key): int(value) for key, value in labels.value_counts().sort_index().items()},
        "source_id_missing": int(source["id"].isna().sum()),
        "molecular_standardization_applied": False,
        "ic50_recomputed": False,
        "source_attribution_recovered": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_ROOT / "raw" / "final-herg.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_ROOT / "processed" / "unigherg_db_reconstructed.csv",
    )
    args = parser.parse_args()
    summary = reconstruct(args.input, args.output)
    write_json(RESULTS_ROOT / "dataset_audit" / "reconstruction_summary.json", summary)
    print(f"Reconstructed {summary['rows']} row-preserving records to {args.output}")


if __name__ == "__main__":
    main()
