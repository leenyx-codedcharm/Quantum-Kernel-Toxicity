"""Audit exact and connectivity-key identity overlap without model evaluation."""

from __future__ import annotations

import pandas as pd

from audit_utils import (
    DATA_ROOT,
    REPO_ROOT,
    RESULTS_ROOT,
    map_published_labels,
    molecule_identity,
    sha256_file,
    write_json,
)


def _identities(
    frame: pd.DataFrame,
    dataset: str,
    smiles_column: str,
    labels: list[int],
    source_ids: list[str] | None = None,
    split_values: list[int] | None = None,
) -> pd.DataFrame:
    rows = []
    for index, smiles in enumerate(frame[smiles_column].tolist()):
        identity = molecule_identity(smiles)
        rows.append(
            {
                "dataset": dataset,
                "row_index": index,
                "mol_id": f"{dataset}_{index:06d}",
                "source_id": source_ids[index] if source_ids else "",
                "split_value": split_values[index] if split_values is not None else None,
                "label": labels[index],
                "valid": identity["valid"],
                "canonical_smiles": identity["canonical_smiles"],
                "inchikey": identity["inchikey"],
                "parent_key": identity["parent_key"],
            }
        )
    return pd.DataFrame(rows)


def _pair_matches(
    left: pd.DataFrame,
    right: pd.DataFrame,
    identity_level: str,
    benchmark: str,
) -> list[dict[str, object]]:
    left_groups = {
        key: group
        for key, group in left.dropna(subset=[identity_level]).groupby(identity_level)
    }
    matches = []
    for _, right_row in right.dropna(subset=[identity_level]).iterrows():
        for _, left_row in left_groups.get(right_row[identity_level], pd.DataFrame()).iterrows():
            matches.append(
                {
                    "benchmark": benchmark,
                    "identity_level": identity_level,
                    "benchmark_mol_id": right_row["mol_id"],
                    "unigherg_mol_id": left_row["mol_id"],
                    "unigherg_source_id": left_row["source_id"],
                    "split_value": left_row["split_value"],
                    "identity_key": right_row[identity_level],
                    "unigherg_label": int(left_row["label"]),
                    "benchmark_label": int(right_row["label"]),
                    "label_agrees": int(left_row["label"]) == int(right_row["label"]),
                    "notebook_label": right_row.get("notebook_label"),
                    "notebook_label_agrees": (
                        int(left_row["label"]) == int(right_row["notebook_label"])
                        if pd.notna(right_row.get("notebook_label"))
                        else None
                    ),
                }
            )
    return matches


def run_audit(data_root=DATA_ROOT, results_root=RESULTS_ROOT) -> dict[str, object]:
    primary = pd.read_csv(data_root / "raw" / "final-herg.csv", dtype={"id": "string"})
    split = pd.read_csv(data_root / "raw" / "final-herg-split.csv")
    external = pd.read_csv(data_root / "external" / "external_test_set_pos.csv")
    h70 = pd.read_csv(data_root / "external" / "eval_set_herg_70.csv")

    primary_ids = _identities(
        primary,
        "unigherg_db",
        "std_smiles",
        split["classes"].astype(int).tolist(),
        primary["id"].fillna("").astype(str).tolist(),
        split["train_test_split"].astype(int).tolist(),
    )
    external_ids = _identities(
        external,
        "external_test1",
        "smiles",
        external["ACTIVITY"].astype(int).tolist(),
    )
    h70_ids = _identities(
        h70,
        "herg70",
        "SMILES",
        (h70["pIC50"] > 5).astype(int).tolist(),
    )
    h70_ids["notebook_label"] = (h70["pIC50"] >= 5).astype(int).tolist()
    identity_tables = {
        "unigherg_db": primary_ids,
        "external_test1": external_ids,
        "herg70": h70_ids,
    }
    local_tdc_path = REPO_ROOT / "data" / "raw" / "herg_karim.csv"
    local_tdc_summary: dict[str, object] = {"available": local_tdc_path.is_file()}
    local_tdc_matches = pd.DataFrame()
    if local_tdc_path.is_file():
        local_tdc = pd.read_csv(local_tdc_path)
        local_tdc_ids = _identities(
            local_tdc,
            "local_raw_tdc_herg_karim",
            "Drug",
            local_tdc["Y"].astype(int).tolist(),
            local_tdc["Drug_ID"].astype(str).tolist(),
        )
        local_tdc_columns = [
            "benchmark",
            "identity_level",
            "benchmark_mol_id",
            "unigherg_mol_id",
            "unigherg_source_id",
            "split_value",
            "identity_key",
            "unigherg_label",
            "benchmark_label",
            "label_agrees",
            "notebook_label",
            "notebook_label_agrees",
        ]
        local_tdc_matches = pd.DataFrame(
            _pair_matches(
                primary_ids,
                local_tdc_ids,
                "inchikey",
                "local_raw_tdc_herg_karim",
            ),
            columns=local_tdc_columns,
        )
        matched_primary_rows = set(local_tdc_matches["unigherg_mol_id"])
        matched_tdc_rows = set(local_tdc_matches["benchmark_mol_id"])
        matched_primary = primary_ids[primary_ids["mol_id"].isin(matched_primary_rows)]
        recorded_ids = matched_primary["source_id"]
        chemb240_rows = int(recorded_ids.eq("CHEMBL240").sum())
        missing_recorded_id_rows = int(recorded_ids.eq("").sum())
        local_tdc_summary = {
            "available": True,
            "file": local_tdc_path.relative_to(REPO_ROOT).as_posix(),
            "bytes": local_tdc_path.stat().st_size,
            "sha256": sha256_file(local_tdc_path),
            "rows": len(local_tdc),
            "blockers": int((local_tdc["Y"] == 1).sum()),
            "non_blockers": int((local_tdc["Y"] == 0).sum()),
            "valid_smiles": int(local_tdc_ids["valid"].sum()),
            "unique_inchikeys": int(local_tdc_ids["inchikey"].nunique()),
            "matched_local_rows": len(matched_tdc_rows),
            "unmatched_local_rows": len(local_tdc) - len(matched_tdc_rows),
            "matched_unigherg_rows": len(matched_primary_rows),
            "exact_inchikey_row_pairs": len(local_tdc_matches),
            "label_disagreeing_pairs": int((~local_tdc_matches["label_agrees"]).sum()),
            "distinct_keys_with_label_disagreement": int(
                local_tdc_matches.loc[
                    ~local_tdc_matches["label_agrees"], "identity_key"
                ].nunique()
            ),
            "matched_unigherg_rows_by_recorded_id": {
                "CHEMBL240": chemb240_rows,
                "other_non_missing_ids": len(matched_primary)
                - chemb240_rows
                - missing_recorded_id_rows,
                "missing_id": missing_recorded_id_rows,
            },
            "interpretation": (
                "Independent identity cross-check only; the local TDC table is not "
                "the published 5,097-row hERG-Karim cohort and does not establish "
                "per-row UnihERG source attribution."
            ),
        }

    overlaps = []
    for benchmark_name, benchmark_ids in (
        ("external_test1", external_ids),
        ("herg70", h70_ids),
    ):
        for key_name in ("inchikey", "parent_key"):
            overlaps.extend(_pair_matches(primary_ids, benchmark_ids, key_name, benchmark_name))

    partition_overlaps = []
    split0 = primary_ids[primary_ids["split_value"] == 0]
    split1 = primary_ids[primary_ids["split_value"] == 1]
    for identity_level in ("inchikey", "parent_key"):
        partition_overlaps.extend(
            _pair_matches(
                split0.assign(split_value=0),
                split1.assign(split_value=1),
                identity_level,
                f"split0_vs_split1_{identity_level}",
            )
        )

    overlap_frame = pd.DataFrame(overlaps)
    partition_frame = pd.DataFrame(partition_overlaps)
    overlap_summary = []
    for benchmark_name in ("external_test1", "herg70"):
        for identity_level in ("inchikey", "parent_key"):
            matches = overlap_frame[
                (overlap_frame["benchmark"] == benchmark_name)
                & (overlap_frame["identity_level"] == identity_level)
            ]
            overlap_summary.append(
                {
                    "benchmark": benchmark_name,
                    "identity_level": identity_level,
                    "benchmark_molecules_with_match": int(matches["benchmark_mol_id"].nunique()),
                    "unigherg_rows_with_match": int(matches["unigherg_mol_id"].nunique()),
                    "matched_pairs": len(matches),
                    "label_agreeing_pairs": int(matches["label_agrees"].sum()),
                    "split0_pairs": int((matches["split_value"] == 0).sum()),
                    "split1_pairs": int((matches["split_value"] == 1).sum()),
                }
            )

    grouped = primary_ids.dropna(subset=["inchikey"]).groupby("inchikey")
    duplicate_groups = grouped.filter(lambda group: len(group) > 1)
    cross_partition_keys = grouped["split_value"].nunique()
    fold_memberships = (
        primary_ids.assign(cv_fold=split["cv_fold"].astype(int).to_numpy())
        .dropna(subset=["inchikey"])
        .groupby("inchikey")["cv_fold"]
        .nunique()
    )
    cross_fold_keys = set(fold_memberships[fold_memberships > 1].index.tolist())

    output_dir = results_root / "benchmark_audit"
    dataset_output_dir = results_root / "dataset_audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(identity_tables.values(), ignore_index=True).to_csv(
        output_dir / "molecule_identity_audit.csv", index=False
    )
    overlap_frame.to_csv(output_dir / "identity_overlaps.csv", index=False)
    partition_frame.to_csv(output_dir / "split_identity_overlaps.csv", index=False)
    local_tdc_matches.to_csv(
        dataset_output_dir / "local_tdc_herg_karim_identity_overlaps.csv",
        index=False,
    )
    write_json(
        dataset_output_dir / "local_tdc_herg_karim_crosscheck.json",
        local_tdc_summary,
    )
    pd.DataFrame(overlap_summary).to_csv(
        output_dir / "identity_overlap_summary.csv", index=False
    )

    label_conflicts = (
        primary_ids.dropna(subset=["inchikey"])
        .groupby("inchikey")["label"]
        .nunique()
        .gt(1)
    )
    summary = {
        "valid_smiles": {
            name: int(frame["valid"].sum()) for name, frame in identity_tables.items()
        },
        "invalid_smiles": {
            name: int((~frame["valid"]).sum()) for name, frame in identity_tables.items()
        },
        "unique_canonical_structures": {
            name: int(frame["canonical_smiles"].nunique()) for name, frame in identity_tables.items()
        },
        "unigherg_unique_inchikeys": int(primary_ids["inchikey"].nunique()),
        "unigherg_duplicate_inchikey_groups": int(
            duplicate_groups["inchikey"].nunique()
        ),
        "unigherg_rows_in_duplicate_inchikey_groups": len(duplicate_groups),
        "unigherg_inchikey_label_conflict_groups": int(label_conflicts.sum()),
        "split0_vs_split1_exact_inchikey_pairs": int(
            (partition_frame["identity_level"] == "inchikey").sum()
        ),
        "split0_vs_split1_exact_inchikey_keys": int(
            partition_frame.loc[
                partition_frame["identity_level"] == "inchikey", "identity_key"
            ].nunique()
        ),
        "split0_vs_split1_parent_key_pairs": int(
            (partition_frame["identity_level"] == "parent_key").sum()
        ),
        "inchikeys_represented_in_multiple_cv_folds": len(cross_fold_keys),
        "benchmark_overlap_summary": overlap_summary,
        "local_raw_tdc_herg_karim_crosscheck": local_tdc_summary,
        "benchmark_evaluation_performed": False,
        "split_semantics": "Reported as values 0 and 1; semantic mapping is not documented in the artifact.",
        "identity_rule": "RDKit canonical InChIKey exact match; first block as connectivity-only screen",
    }
    write_json(output_dir / "molecule_identity_summary.json", summary)
    return summary


def main() -> None:
    summary = run_audit()
    print(
        "Identity audit: "
        f"{summary['invalid_smiles']['unigherg_db']} invalid UnihERG_DB SMILES; "
        f"{summary['split0_vs_split1_exact_inchikey_keys']} InChIKeys cross split values 0/1"
    )
    print(f"Benchmark overlaps: {summary['benchmark_overlap_summary']}")
    print(
        "Local raw TDC hERG-Karim cross-check: "
        f"{summary['local_raw_tdc_herg_karim_crosscheck']}"
    )


if __name__ == "__main__":
    main()
