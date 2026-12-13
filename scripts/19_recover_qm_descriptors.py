"""Recover only failed xTB descriptors using deterministic alternative conformers."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import qktox.qm_descriptor_recovery as recovery_core
from qktox.qm_descriptor_recovery import (
    MAX_EMBED_ITERATIONS,
    MAX_FORCE_FIELD_ITERATIONS,
    MIN_NONBONDED_GRAPH_DISTANCE,
    NONBONDED_VDW_OVERLAP_ANGSTROM,
    QM_DESCRIPTOR_COLUMNS,
    RANDOM_COORDINATE_MAX_ITERATIONS,
    RECOVERY_STRATEGY_VERSION,
    SEEDS_PER_FALLBACK,
    XTB_START_OVERLAP_ALLOWANCE_ANGSTROM,
    RecoveryAttemptsError,
    audit_failed_molecules,
    consolidate_descriptors,
    recover_molecule,
    read_recovery_cache,
    recovery_cache_identity,
    recovery_cache_key,
    write_recovery_cache,
)
from qktox.qm_descriptors import (
    QMCalculationError,
    XTBRunSettings,
    get_xtb_version,
    sha256_file,
)


IDENTITY_COLUMNS = (
    "mol_id",
    "row_index",
    "smiles_sha256",
    "partition_memberships",
)
RECOVERED_COLUMNS = (
    *IDENTITY_COLUMNS,
    "status",
    "cache_hit",
    "calculation_seconds",
    "formal_charge",
    "heavy_atom_count",
    "atom_count_with_hydrogens",
    *QM_DESCRIPTOR_COLUMNS,
    "geometry_method",
    "geometry_seed",
    "optimized_geometry_sha256",
    "recovery_strategy",
    "recovery_attempt_count",
    "recovery_attempts",
    "force_field",
    "optimized_stereochemistry_verified",
    "optimized_geometry_quality",
)
FAILURE_COLUMNS = (
    "mol_id",
    "row_index",
    "smiles_sha256",
    "formal_charge",
    "elapsed_seconds",
    "error",
    "attempts",
)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return config


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def _verify_source_artifacts(
    source_dir: Path,
    processed_path: Path,
    split_path: Path,
    executable: Path,
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, pd.DataFrame]:
    failure_path = source_dir / "failure_log.csv"
    descriptor_path = source_dir / "qm_descriptors.csv"
    plan_path = source_dir / "coverage_plan.json"
    manifest_path = source_dir / "experiment_manifest.json"
    required = (
        failure_path,
        descriptor_path,
        plan_path,
        manifest_path,
        processed_path,
        split_path,
        executable,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("required recovery input is missing: " + ", ".join(missing))

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    plan_state = json.loads(plan_path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != "herg_karim":
        raise ValueError("source descriptor manifest is not for herg_karim")
    if int(manifest.get("requested_molecules", -1)) != 9780:
        raise ValueError("source descriptor manifest has an unexpected requested count")
    if int(manifest.get("successful_or_cached", -1)) != 9736:
        raise ValueError("source descriptor manifest has an unexpected success count")
    if int(manifest.get("failures", -1)) != 44:
        raise ValueError("source descriptor manifest has an unexpected failure count")

    input_checksums = manifest.get("input_checksums", {})
    if sha256_file(split_path) != input_checksums.get("frozen_splits"):
        raise ValueError("frozen scaffold splits do not match the original run")
    if sha256_file(executable) != input_checksums.get("xtb_executable"):
        raise ValueError("xTB executable does not match the original run")
    parameter_path = executable.parent.parent / "share" / "xtb" / "param_gfn2-xtb.txt"
    if sha256_file(parameter_path) != input_checksums.get("gfn2_parameters"):
        raise ValueError("GFN2-xTB parameter file does not match the original run")
    artifact_checksums = manifest.get("artifact_checksums", {})
    for name, path in (
        ("failure_log.csv", failure_path),
        ("qm_descriptors.csv", descriptor_path),
        ("coverage_plan.json", plan_path),
    ):
        if sha256_file(path) != artifact_checksums.get(name):
            raise ValueError(f"authoritative {name} checksum does not match its manifest")
    if plan_state.get("frozen_split_sha256") != sha256_file(split_path):
        raise ValueError("coverage plan does not match the frozen scaffold splits")

    failures = pd.read_csv(failure_path, dtype={"mol_id": str, "smiles_sha256": str})
    original = pd.read_csv(descriptor_path, dtype={"mol_id": str, "smiles_sha256": str})
    if len(failures) != 44 or failures["mol_id"].nunique() != 44:
        raise ValueError("original failure log must contain exactly 44 unique molecules")
    if len(original) != 9736 or original["mol_id"].nunique() != 9736:
        raise ValueError("original descriptor table must contain exactly 9,736 unique molecules")
    if set(failures["mol_id"]) & set(original["mol_id"]):
        raise ValueError("original failure IDs overlap the successful descriptor table")
    return manifest, plan_state, original, failures


def _row_from_result(
    inventory_row: dict[str, Any],
    result: dict[str, Any],
    cache_hit: bool,
) -> dict[str, Any]:
    row = {
        "mol_id": inventory_row["mol_id"],
        "row_index": inventory_row["row_index"],
        "smiles_sha256": inventory_row["smiles_sha256"],
        "partition_memberships": inventory_row["coverage_memberships"],
        "status": "recovered",
        "cache_hit": cache_hit,
        "calculation_seconds": result["calculation_seconds"],
        "formal_charge": result["formal_charge"],
        "heavy_atom_count": result["heavy_atom_count"],
        "atom_count_with_hydrogens": result["atom_count_with_hydrogens"],
        **result["descriptors"],
        "geometry_method": result["geometry_method"],
        "geometry_seed": result["geometry_seed"],
        "optimized_geometry_sha256": result["optimized_geometry_sha256"],
        "recovery_strategy": result["recovery_strategy"],
        "recovery_attempt_count": result["recovery_attempt_count"],
        "recovery_attempts": json.dumps(result["recovery_attempts"], sort_keys=True),
        "force_field": json.dumps(result["force_field"], sort_keys=True),
        "optimized_stereochemistry_verified": result[
            "optimized_stereochemistry_verified"
        ],
        "optimized_geometry_quality": result["optimized_geometry_quality"],
    }
    if int(row["formal_charge"]) != int(inventory_row["formal_charge"]):
        raise ValueError(f"{row['mol_id']}: recovered formal charge mismatch")
    if result["input_smiles_sha256"] != inventory_row["smiles_sha256"]:
        raise ValueError(f"{row['mol_id']}: recovered structure checksum mismatch")
    return row


def _write_report(
    output_dir: Path,
    inventory: pd.DataFrame,
    recovered: pd.DataFrame,
    failures: pd.DataFrame,
    coverage: pd.DataFrame,
    runtime_seconds: float,
) -> None:
    missing = coverage[coverage["missing_count"] > 0]
    lines = [
        "# QM descriptor recovery report",
        "",
        "Recovery targets were restricted to IDs in the original failure log and frozen coverage plan. "
        "The original successful descriptor table, failure log, coverage plan, manifest, and frozen "
        "splits were read-only inputs.",
        "",
        "## Recovery method",
        "",
        "- Preserve curated isomeric SMILES, connectivity, stereochemistry, and formal charge.",
        f"- Try original ETKDGv3 parameters first, followed by ETKDGv3 with "
        f"{MAX_EMBED_ITERATIONS} iterations, ETKDGv3 random-coordinate starts with "
        "post-embedding stereochemistry checks, and ETKDGv2. Fallback stages use "
        f"{SEEDS_PER_FALLBACK} stable seed per stage.",
        "- Reject failed embeddings, changed specified stereochemistry, non-finite coordinates, "
        f"and severe nonbonded heavy-atom overlaps. The overlap screen uses a "
        f"{NONBONDED_VDW_OVERLAP_ANGSTROM} Å allowance "
        "against summed van der Waals radii after optimization and a "
        f"{XTB_START_OVERLAP_ALLOWANCE_ANGSTROM} Å starting-geometry allowance before xTB, "
        f"excluding atom pairs fewer than {MIN_NONBONDED_GRAPH_DISTANCE} graph bonds apart.",
        "- Minimize with MMFF94s only when all parameters are supported; otherwise try UFF only "
        "when all UFF atom types are supported. Record non-convergence/unsupported types; a "
        "collision-free geometry may still proceed to xTB.",
        "- Run GFN2-xTB using the original version, parameters, `--opt` setting, and curated "
        "formal charge. Verify optimized atom order, charge, stereochemistry, geometry, and descriptors.",
        "",
        "## Results",
        "",
        f"- Audited failure records: {len(inventory)}",
        f"- Recovered descriptors: {len(recovered)}",
        f"- Unresolved recovery failures: {len(failures)}",
        f"- Cumulative recovery runtime: {runtime_seconds:.2f} seconds",
        f"- Full required coverage: {'yes' if missing.empty else 'no'}",
        "",
        "## Coverage by frozen split and partition",
        "",
        "| Split | Partition | Required | Covered | Missing | Complete |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in coverage.itertuples(index=False):
        lines.append(
            f"| {row.split} | {row.partition} | {row.required_molecules} | "
            f"{row.covered_molecules} | {row.missing_count} | "
            f"{'yes' if row.complete else 'no'} |"
        )
    if not missing.empty:
        lines.extend(["", "## Exact unresolved molecule IDs", ""])
        for row in missing.itertuples(index=False):
            ids = json.loads(row.missing_mol_ids)
            lines.append(f"- `{row.split}/{row.partition}`: {', '.join(ids)}")
    lines.append("")
    (output_dir / "recovery_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def run(config_path: Path, *, resume: bool = False) -> Path:
    config_path = config_path.resolve()
    config = _read_yaml(config_path)
    if config.get("dataset_key") != "herg_karim":
        raise ValueError("QM descriptor recovery only supports herg_karim")

    source_dir = ROOT / config["source_dir"]
    processed_path = ROOT / config["processed_dataset"]
    split_path = ROOT / config["frozen_split_file"]
    executable = (ROOT / config["xtb_executable"]).resolve()
    parameter_path = executable.parent.parent / "share" / "xtb" / "param_gfn2-xtb.txt"
    original_manifest, plan_state, original_descriptors, original_failures = (
        _verify_source_artifacts(
            source_dir,
            processed_path,
            split_path,
            executable,
        )
    )
    settings = XTBRunSettings(
        executable=executable,
        seed=int(config["geometry_seed"]),
        optimization_level=str(config["optimization_level"]),
        timeout_seconds=int(config["timeout_seconds"]),
        xtb_version=get_xtb_version(executable),
        executable_sha256=sha256_file(executable),
        gfn2_parameters_sha256=sha256_file(parameter_path),
    )
    if settings.xtb_version != original_manifest["method"]["version"]:
        raise ValueError("xTB version differs from the original descriptor run")
    if settings.seed != int(original_manifest["geometry_seed"]):
        raise ValueError("recovery seed must match the original geometry seed")
    if settings.optimization_level != original_manifest["method"]["optimization_level"]:
        raise ValueError("xTB optimization level differs from the original run")

    output_dir = ROOT / config["output_dir"]
    identity = {
        "config_sha256": sha256_file(config_path),
        "recovery_script_sha256": sha256_file(Path(__file__)),
        "recovery_implementation_sha256": sha256_file(Path(recovery_core.__file__)),
        "recovery_strategy_version": RECOVERY_STRATEGY_VERSION,
        "max_embed_iterations": MAX_EMBED_ITERATIONS,
        "random_coordinate_max_iterations": RANDOM_COORDINATE_MAX_ITERATIONS,
        "seeds_per_fallback": SEEDS_PER_FALLBACK,
        "max_force_field_iterations": MAX_FORCE_FIELD_ITERATIONS,
        "nonbonded_vdw_overlap_angstrom": NONBONDED_VDW_OVERLAP_ANGSTROM,
        "xtb_start_overlap_allowance_angstrom": XTB_START_OVERLAP_ALLOWANCE_ANGSTROM,
        "minimum_nonbonded_graph_distance": MIN_NONBONDED_GRAPH_DISTANCE,
        "processed_dataset_sha256": sha256_file(processed_path),
        "frozen_split_sha256": sha256_file(split_path),
        "source_descriptor_sha256": sha256_file(source_dir / "qm_descriptors.csv"),
        "source_failure_log_sha256": sha256_file(source_dir / "failure_log.csv"),
        "source_coverage_plan_sha256": sha256_file(source_dir / "coverage_plan.json"),
        "source_manifest_sha256": sha256_file(source_dir / "experiment_manifest.json"),
        "xtb_executable_sha256": settings.executable_sha256,
        "gfn2_parameters_sha256": settings.gfn2_parameters_sha256,
        "xtb_version": settings.xtb_version,
        "optimization_level": settings.optimization_level,
        "geometry_seed": settings.seed,
    }
    identity_path = output_dir / "recovery_run_identity.json"
    progress_path = output_dir / "recovery_progress.json"
    cache_dir = output_dir / "cache"
    if output_dir.exists():
        if not resume:
            raise FileExistsError(
                f"Recovery output exists; pass --resume to continue: {output_dir}"
            )
        if not identity_path.is_file():
            raise FileNotFoundError(f"Cannot resume without recovery identity: {identity_path}")
        previous_identity = json.loads(identity_path.read_text(encoding="utf-8"))
        if previous_identity != identity:
            previous_progress = (
                json.loads(progress_path.read_text(encoding="utf-8"))
                if progress_path.is_file()
                else {}
            )
            has_cached_results = (
                any(cache_dir.glob("*.json")) if cache_dir.is_dir() else False
            )
            if has_cached_results:
                raise ValueError("Cannot resume: recovery input identity differs")
            if int(previous_progress.get("processed", 0)) > 0:
                history_path = output_dir / "recovery_attempt_history.json"
                history = (
                    json.loads(history_path.read_text(encoding="utf-8"))
                    if history_path.is_file()
                    else []
                )
                previous_failures_path = output_dir / "recovery_failures.csv"
                previous_failures = (
                    pd.read_csv(previous_failures_path).to_dict(orient="records")
                    if previous_failures_path.is_file()
                    else []
                )
                history.append(
                    {
                        "recorded_utc": datetime.now(timezone.utc).isoformat(),
                        "run_identity": previous_identity,
                        "progress": previous_progress,
                        "failure_records": previous_failures,
                    }
                )
                _write_json(history_path, history)
            _write_json(identity_path, identity)
    elif resume:
        raise FileNotFoundError(f"Cannot resume missing recovery output: {output_dir}")
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        _write_json(identity_path, identity)
    cache_dir.mkdir(exist_ok=True)

    inventory = audit_failed_molecules(
        processed_path,
        source_dir / "failure_log.csv",
        source_dir / "coverage_plan.json",
    )
    invalid_inventory = [
        row
        for row in inventory
        if not row["checksum_matches"]
        or not row["rdkit_sanitized"]
        or json.loads(row["chemistry_problems"])
        or row["formal_charge"] is None
        or row["original_failure_stage"] != "conformer_generation"
    ]
    if invalid_inventory:
        raise ValueError(
            "failure audit found invalid or non-conformer records: "
            + ", ".join(row["mol_id"] for row in invalid_inventory)
        )

    plan = plan_state["coverage_plan"]
    successful_ids = set(original_descriptors["mol_id"].astype(str))
    failure_ids = set(original_failures["mol_id"].astype(str))
    plan_ids = set(plan["unique_molecule_ids"])
    if not failure_ids.issubset(plan_ids):
        raise ValueError("failure log contains molecules outside the frozen coverage plan")
    if successful_ids & failure_ids:
        raise ValueError("original successes and failure IDs overlap")
    target_ids = failure_ids & plan_ids - successful_ids
    if target_ids != failure_ids:
        raise ValueError("recovery targets are not exactly the original unresolved failures")

    processed = pd.read_csv(processed_path, dtype={"smiles": str})
    inventory_by_id = {row["mol_id"]: row for row in inventory}
    for entry in inventory:
        entry["recovery_status"] = "pending"
    inventory_frame = pd.DataFrame(inventory)
    recovered_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    _write_csv(output_dir / "recovery_inventory.csv", inventory_frame)
    _write_csv(
        output_dir / "recovered_descriptors.csv",
        pd.DataFrame(columns=RECOVERED_COLUMNS),
    )
    _write_csv(
        output_dir / "recovery_failures.csv",
        pd.DataFrame(columns=FAILURE_COLUMNS),
    )
    previous_runtime = 0.0
    if progress_path.is_file():
        previous_progress = json.loads(progress_path.read_text(encoding="utf-8"))
        previous_runtime = float(previous_progress.get("cumulative_runtime_seconds", 0.0))
    started = time.perf_counter()

    for offset, molecule_id in enumerate(sorted(target_ids), start=1):
        inventory_row = inventory_by_id[molecule_id]
        identity_for_molecule = recovery_cache_identity(
            molecule_id,
            inventory_row["original_smiles"],
            settings,
            settings.seed,
        )
        cache_key = recovery_cache_key(identity_for_molecule)
        cache_path = cache_dir / f"{molecule_id}_{cache_key}.json"
        molecule_started = time.perf_counter()
        try:
            cached_result = read_recovery_cache(cache_path, identity_for_molecule)
            cache_hit = cached_result is not None
            result = (
                cached_result
                if cached_result is not None
                else recover_molecule(
                    molecule_id,
                    inventory_row["original_smiles"],
                    settings,
                    settings.seed,
                )
            )
            row = _row_from_result(inventory_row, result, cache_hit)
            if not cache_hit:
                write_recovery_cache(cache_path, identity_for_molecule, result)
            recovered_rows.append(row)
            inventory_row["recovery_status"] = "recovered"
            inventory_row["recovery_strategy"] = result["recovery_strategy"]
            inventory_row["recovery_attempt_count"] = result["recovery_attempt_count"]
            inventory_row["force_field"] = json.dumps(
                result["force_field"],
                sort_keys=True,
            )
        except (QMCalculationError, OSError, ValueError) as exc:
            attempts = exc.attempts if isinstance(exc, RecoveryAttemptsError) else []
            failure_rows.append(
                {
                    "mol_id": molecule_id,
                    "row_index": inventory_row["row_index"],
                    "smiles_sha256": inventory_row["smiles_sha256"],
                    "formal_charge": inventory_row["formal_charge"],
                    "elapsed_seconds": time.perf_counter() - molecule_started,
                    "error": f"{type(exc).__name__}: {exc}",
                    "attempts": json.dumps(attempts, sort_keys=True),
                }
            )
            inventory_row["recovery_status"] = "failed"
            inventory_row["recovery_attempt_count"] = len(attempts)
            inventory_row["recovery_error"] = f"{type(exc).__name__}: {exc}"
        _write_csv(
            output_dir / "recovery_inventory.csv",
            pd.DataFrame(inventory),
        )
        _write_csv(
            output_dir / "recovered_descriptors.csv",
            pd.DataFrame(recovered_rows, columns=RECOVERED_COLUMNS),
        )
        _write_csv(
            output_dir / "recovery_failures.csv",
            pd.DataFrame(failure_rows, columns=FAILURE_COLUMNS),
        )
        elapsed = time.perf_counter() - started
        _write_json(
            progress_path,
            {
                "processed": offset,
                "requested": len(target_ids),
                "recovered_this_run": len(recovered_rows),
                "failed_this_run": len(failure_rows),
                "cumulative_runtime_seconds": previous_runtime + elapsed,
            },
        )
        print(
            f"QM recovery: {offset}/{len(target_ids)}; "
            f"recovered={len(recovered_rows)} failed={len(failure_rows)}",
            flush=True,
        )

    runtime_seconds = previous_runtime + time.perf_counter() - started
    recovered_frame = pd.DataFrame(recovered_rows, columns=RECOVERED_COLUMNS)
    failures_frame = pd.DataFrame(failure_rows, columns=FAILURE_COLUMNS)
    inventory_frame = pd.DataFrame(inventory)
    candidate, coverage = consolidate_descriptors(
        original_descriptors,
        recovered_frame,
        processed,
        plan_state,
    )
    _write_csv(output_dir / "recovery_inventory.csv", inventory_frame)
    _write_csv(output_dir / "recovered_descriptors.csv", recovered_frame)
    _write_csv(output_dir / "recovery_failures.csv", failures_frame)
    _write_csv(output_dir / "consolidated_candidate.csv", candidate)
    _write_csv(output_dir / "consolidated_coverage.csv", coverage)
    _write_report(
        output_dir,
        inventory_frame,
        recovered_frame,
        failures_frame,
        coverage,
        runtime_seconds,
    )

    status = "complete" if failures_frame.empty else "completed_with_failures"
    manifest = {
        "status": status,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "herg_karim",
        "experiment": "targeted recovery of original ETKDGv3 failures",
        "labels_loaded": False,
        "original_successes_recalculated": 0,
        "requested_recovery_molecules": len(target_ids),
        "recovered_molecules": len(recovered_frame),
        "unresolved_molecules": len(failures_frame),
        "recovered_molecule_ids": recovered_frame["mol_id"].tolist(),
        "unresolved_molecule_ids": failures_frame["mol_id"].tolist(),
        "coverage_complete": bool(coverage["complete"].all()),
        "runtime_seconds": runtime_seconds,
        "method": {
            "geometry_generation": [
                "ETKDGv3 original parameters",
                "ETKDGv3 increased maximum iterations",
                (
                    "ETKDGv3 random-coordinate starts with chirality enforcement "
                    "disabled during embedding and exact specified-stereochemistry "
                    "validation after embedding"
                ),
                "ETKDGv2 alternative embedding parameters",
            ],
            "random_coordinate_max_iterations": RANDOM_COORDINATE_MAX_ITERATIONS,
            "fallback_seeds_per_stage": SEEDS_PER_FALLBACK,
            "stereochemistry": "specified input stereochemistry preserved and verified before/after xTB",
            "formal_charge": "preserved from curated isomeric SMILES and passed as xTB --chrg",
            "force_field": "MMFF94s when parameterized; otherwise supported UFF; failures recorded",
            "force_field_max_iterations": MAX_FORCE_FIELD_ITERATIONS,
            "geometry_quality_screen": (
                "finite coordinates and no severe nonbonded heavy-atom overlaps; "
                f"{NONBONDED_VDW_OVERLAP_ANGSTROM} angstrom van der Waals overlap "
                "allowance for optimized geometries; pre-xTB start allowance "
                f"{XTB_START_OVERLAP_ALLOWANCE_ANGSTROM} angstrom; ignore graph distances "
                f"below {MIN_NONBONDED_GRAPH_DISTANCE}"
            ),
            "xTB": {
                "software": "GFN2-xTB",
                "version": settings.xtb_version,
                "optimization_level": settings.optimization_level,
                "timeout_seconds": settings.timeout_seconds,
                "single_threaded": True,
            },
        },
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "rdkit": rdBase.rdkitVersion,
            "numpy": importlib.metadata.version("numpy"),
            "pandas": importlib.metadata.version("pandas"),
        },
        "input_checksums": identity,
        "outputs": {
            "inventory": "recovery_inventory.csv",
            "recovered_descriptors": "recovered_descriptors.csv",
            "failures": "recovery_failures.csv",
            "consolidated_candidate": "consolidated_candidate.csv",
            "coverage": "consolidated_coverage.csv",
            "report": "recovery_report.md",
        },
    }
    manifest["artifact_checksums"] = {
        str(path.relative_to(output_dir)): sha256_file(path)
        for path in sorted(output_dir.rglob("*"))
        if path.is_file() and path.name != "recovery_manifest.json"
    }
    _write_json(output_dir / "recovery_manifest.json", manifest)
    print(
        f"QM recovery {status}: {len(recovered_frame)}/{len(target_ids)} recovered; "
        f"runtime={runtime_seconds:.1f}s; output={output_dir}",
        flush=True,
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "qm_descriptor_recovery.yaml",
    )
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    config_path = arguments.config
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    output_dir = run(config_path.resolve(), resume=arguments.resume)
    manifest = json.loads(
        (output_dir / "recovery_manifest.json").read_text(encoding="utf-8")
    )
    if not manifest["coverage_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
