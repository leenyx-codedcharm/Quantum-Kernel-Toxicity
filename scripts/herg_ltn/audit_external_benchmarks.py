"""Audit the published External Test-1 and hERG-70 source and feature artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from audit_utils import DATA_ROOT, RESULTS_ROOT, compare_metadata, inspect_parquet, morgan_fingerprints, write_json


def _read_feature(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _audit_fingerprint_pair(
    data_root: Path,
    raw: pd.DataFrame,
    smiles_column: str,
    labels: list[int],
    benchmark_name: str,
    results: list[dict[str, object]],
) -> None:
    for family, dimensions in (("Morgan", 2048), ("CDK", 1024)):
        path = data_root / "external" / f"{family}-{benchmark_name}.csv"
        features = _read_feature(path)
        matrix = features.iloc[:, 1:].to_numpy()
        exact_morgan = None
        if family == "Morgan":
            exact_morgan = bool(
                np.array_equal(
                    morgan_fingerprints(raw[smiles_column].astype(str).tolist()),
                    matrix.astype(np.uint8),
                )
            )
        observed_labels = features.iloc[:, 0].astype(int).tolist()
        results.append(
            {
                "file": path.name,
                "benchmark": benchmark_name,
                "rows": len(features),
                "feature_dimensions": matrix.shape[1],
                "expected_dimensions": dimensions,
                "label_rows_match": observed_labels == labels,
                "binary_features": bool(pd.DataFrame(matrix).isin([0, 1]).all().all()),
                "exact_morgan_values_match_source_smiles": exact_morgan,
            }
        )


def _audit_embedding_parquet(
    path: Path,
    expected: pd.DataFrame,
    field_pairs: list[tuple[str, str]],
) -> dict[str, object]:
    details = inspect_parquet(path)
    metadata_fields = [left for left, _ in field_pairs]
    actual = pq.read_table(path, columns=metadata_fields).to_pandas()
    metadata_match = compare_metadata(actual, expected, field_pairs)
    return {
        "file": path.name,
        "rows": details["rows"],
        "vector_column": details["vector_column"],
        "vector_dimension": details["vector_dimension"],
        "vector_nulls": details["vector_nulls"],
        "vector_value_nulls": details["vector_value_nulls"],
        "finite_vectors": details["finite_vectors"],
        "metadata_alignment": metadata_match,
    }


def run_audit(data_root: Path = DATA_ROOT, results_root: Path = RESULTS_ROOT) -> dict[str, object]:
    external_path = data_root / "external" / "external_test_set_pos.csv"
    h70_path = data_root / "external" / "eval_set_herg_70.csv"
    external = pd.read_csv(external_path)
    h70 = pd.read_csv(h70_path)
    external_labels = external["ACTIVITY"].astype(int).tolist()
    h70_code_labels = (h70["pIC50"] >= 5).astype(int).tolist()
    h70_paper_labels = (h70["pIC50"] > 5).astype(int).tolist()

    fingerprint_audits: list[dict[str, object]] = []
    _audit_fingerprint_pair(
        data_root, external, "smiles", external_labels, "external_test_set_pos", fingerprint_audits
    )
    _audit_fingerprint_pair(
        data_root, h70, "SMILES", h70_code_labels, "herg70", fingerprint_audits
    )

    embedding_audits = []
    for stem in ("deepseek-qwen1_5b", "gemini", "llama"):
        path = data_root / "external" / f"pos-uniherg_db-{stem}-embedding.parquet"
        embedding_audits.append(
            _audit_embedding_parquet(
                path,
                external,
                [("ACTIVITY", "ACTIVITY"), ("smiles", "smiles")],
            )
        )
    h70_field_pairs = [
        ("InChl Key", "InChl Key"),
        ("SMILES", "SMILES"),
        ("Source", "Source"),
        ("PubChem CID", "PubChem CID"),
        ("pIC50", "pIC50"),
    ]
    for stem in ("deepseek-qwen1_5b", "gemini", "llama"):
        path = data_root / "external" / f"h70-uniherg_db-{stem}-embedding.parquet"
        embedding_audits.append(_audit_embedding_parquet(path, h70, h70_field_pairs))

    reported = [
        {
            "benchmark": "External Test-1",
            "raw_rows": len(external),
            "raw_positive": int((external["ACTIVITY"] == 1).sum()),
            "raw_negative": int((external["ACTIVITY"] == 0).sum()),
            "missing_smiles": int(external["smiles"].isna().sum()),
            "unique_smiles": int(external["smiles"].nunique()),
            "raw_label_source": "ACTIVITY field in external_test_set_pos.csv",
            "paper_threshold_recomputed": False,
        },
        {
            "benchmark": "hERG-70",
            "raw_rows": len(h70),
            "raw_positive": int((h70["pIC50"] > 5).sum()),
            "raw_negative": int((h70["pIC50"] <= 5).sum()),
            "missing_smiles": int(h70["SMILES"].isna().sum()),
            "unique_smiles": int(h70["SMILES"].nunique()),
            "raw_label_source": "pIC50, paper rule pIC50 > 5 (IC50 < 10 uM)",
            "paper_threshold_recomputed": True,
        },
    ]
    results_root.mkdir(parents=True, exist_ok=True)
    benchmark_dir = results_root / "benchmark_audit"
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(reported).to_csv(benchmark_dir / "benchmark_counts.csv", index=False)
    h70_source_counts = (
        h70.assign(paper_label=(h70["pIC50"] > 5).astype(int))
        .groupby("Source", dropna=False)
        .agg(
            rows=("pIC50", "size"),
            paper_blockers=("paper_label", "sum"),
            notebook_blockers=("pIC50", lambda values: int((values >= 5).sum())),
        )
        .reset_index()
    )
    h70_source_counts["paper_non_blockers"] = (
        h70_source_counts["rows"] - h70_source_counts["paper_blockers"]
    )
    h70_source_counts.to_csv(benchmark_dir / "h70_source_counts.csv", index=False)
    pd.DataFrame(fingerprint_audits).to_csv(benchmark_dir / "fingerprint_audit.csv", index=False)
    pd.DataFrame(embedding_audits).to_csv(benchmark_dir / "embedding_audit.csv", index=False)

    summary = {
        "benchmarks": reported,
        "h70_source_counts": h70_source_counts.to_dict(orient="records"),
        "h70_equal_pIC50_5": int(h70["pIC50"].eq(5).sum()),
        "h70_code_positive_at_gte_5": int((h70["pIC50"] >= 5).sum()),
        "h70_paper_positive_at_gt_5": int((h70["pIC50"] > 5).sum()),
        "h70_threshold_boundary_discrepancy_rows": int(h70["pIC50"].eq(5).sum()),
        "h70_feature_labels_match_notebook_threshold": {
            family: pd.read_csv(data_root / "external" / f"{family}-herg70.csv")
            .iloc[:, 0]
            .astype(int)
            .tolist()
            == h70_code_labels
            for family in ("Morgan", "CDK")
        },
        "external_feature_labels_match_raw_activity": {
            family: pd.read_csv(data_root / "external" / f"{family}-external_test_set_pos.csv")
            .iloc[:, 0]
            .astype(int)
            .tolist()
            == external_labels
            for family in ("Morgan", "CDK")
        },
        "fingerprint_audits": fingerprint_audits,
        "embedding_audits": embedding_audits,
        "model_evaluation_performed": False,
    }
    write_json(benchmark_dir / "benchmark_audit.json", summary)
    return summary


def main() -> None:
    summary = run_audit()
    for benchmark in summary["benchmarks"]:
        print(
            f"{benchmark['benchmark']}: {benchmark['raw_rows']} rows "
            f"({benchmark['raw_positive']} positive, {benchmark['raw_negative']} negative)"
        )
    print(
        "hERG-70 exact pIC50=5 boundary rows: "
        f"{summary['h70_threshold_boundary_discrepancy_rows']}"
    )


if __name__ == "__main__":
    main()
