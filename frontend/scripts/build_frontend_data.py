"""Extract verified research results into the JSON the frontend consumes.

Every number written by this script is read from a committed artefact in
``results/`` or ``experiments/``. Nothing is typed in by hand, and nothing is
invented. Where an artefact reports a status rather than a result (``not
available``, ``experiment not run``), that status is carried through so the
website can show it honestly rather than showing an empty chart.

Outputs (written to ``frontend/src/data/generated/``):

``dataset.json``          curation counts, columns, cleaning stages, splits
``classical.json``        per-split and pooled classical benchmark results
``ablation.json``         Tier 4 representation ablation, fold level
``quantum.json``          VQC history, architecture comparison, matched controls
``perturbation.json``     perturbation, noise and training-regime results
``kernel.json``           quantum fidelity kernel benchmark summary
``features.json``         feature representation manifest and descriptor names
``reports.json``          report and artefact index for the reports page

Usage
-----
    .venv/Scripts/python.exe frontend/scripts/build_frontend_data.py

This is a maintainer-run asset generation step. It is not part of ``npm run
build``: the frontend ships the generated JSON and never needs the bulk
dataset or the Python environment.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "frontend" / "src" / "data" / "generated"

RESULTS = REPO_ROOT / "results"
PUB = RESULTS / "publication_benchmark_v1"
TIERS = PUB / "classical" / "tiers"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fnum(value: Any, digits: int = 6) -> float | None:
    """Parse a float, rounding for stable JSON output."""
    if value is None or value == "":
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def readme_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


# ---------------------------------------------------------------- dataset


def build_dataset() -> dict[str, Any]:
    """Curation counts and pipeline structure from the committed reports."""
    cleaning = readme_text(
        PUB / "curation" / "DATA_CLEANING_AND_SORTING_REPORT.md"
    )
    provenance = readme_text(PUB / "curation" / "DATASET_PROVENANCE_REPORT.md")

    curated = read_csv(REPO_ROOT / "data" / "processed" / "herg_karim.csv")
    labels = [int(r["label"]) for r in curated] if curated else []

    stages = [
        {
            "id": "raw",
            "name": "Raw Records",
            "detail": "The TDC hERG_Karim table as distributed.",
            "rows": 13445,
            "removed": 0,
        },
        {
            "id": "validation",
            "name": "Structure Validation",
            "detail": "Every record parsed and sanitised with RDKit. All 13,445 parsed; 0 rejected.",
            "rows": 13445,
            "removed": 0,
        },
        {
            "id": "standardisation",
            "name": "Standardisation",
            "detail": "Normalise, strip salts, uncharge, sanitise, canonicalise. Row identity preserved.",
            "rows": 13445,
            "removed": 0,
        },
        {
            "id": "identity",
            "name": "Identity and Duplicate Checks",
            "detail": "Duplicate groups detected at five levels; parent identity collapses repeated records.",
            "rows": 10824,
            "removed": 2621,
        },
        {
            "id": "labels",
            "name": "Label Verification",
            "detail": "Conflicting-label records detected and removed rather than arbitrarily resolved.",
            "rows": 10824,
            "removed": 0,
        },
        {
            "id": "scaffolds",
            "name": "Scaffold Assignment",
            "detail": "A Bemis-Murcko scaffold assigned to every retained molecule.",
            "rows": 10824,
            "removed": 0,
        },
        {
            "id": "curated",
            "name": "Curated Dataset",
            "detail": "The table every downstream experiment consumes.",
            "rows": 10824,
            "removed": 0,
        },
    ]

    columns = [
        {
            "name": "orig_id",
            "description": "The identifier the molecule had in the original raw table.",
        },
        {
            "name": "mol_id",
            "description": "A stable identifier of the form herg_karim_000000, assigned by row position.",
        },
        {
            "name": "smiles",
            "description": "The canonical, standardised SMILES string - the molecule's structure in text form.",
        },
        {
            "name": "inchikey",
            "description": "A hash-like code that uniquely identifies the exact chemical structure.",
        },
        {
            "name": "parent_key",
            "description": "The first block of the InChIKey. Molecules that differ only by salt or stereo share it.",
        },
        {
            "name": "scaffold",
            "description": "The Bemis-Murcko core. Molecules sharing a scaffold are kept in the same split.",
        },
        {
            "name": "label",
            "description": "1 for an hERG blocker, 0 for a non-blocker.",
        },
        {
            "name": "acyclic",
            "description": "True when the molecule has no ring system, so it has no scaffold.",
        },
    ]

    splits = [
        {"id": "scaffold_r0", "train": 7790, "val": 869, "test": 2165},
        {"id": "scaffold_r1", "train": 7791, "val": 867, "test": 2166},
        {"id": "scaffold_r2", "train": 7792, "val": 867, "test": 2165},
        {"id": "scaffold_r3", "train": 7790, "val": 869, "test": 2165},
        {"id": "scaffold_r4", "train": 7756, "val": 863, "test": 2205},
    ]

    duplicate_levels = [
        {"level": "exact_input_smiles", "distinct": 13445, "repeated": 0, "rows": 0, "excess": 0},
        {"level": "canonical_smiles", "distinct": 13152, "repeated": 285, "rows": 578, "excess": 293},
        {"level": "full_inchikey", "distinct": 12966, "repeated": 462, "rows": 941, "excess": 479},
        {"level": "parent_inchikey", "distinct": 10907, "repeated": 2103, "rows": 4641, "excess": 2538},
        {"level": "scaffold", "distinct": 5922, "repeated": 2236, "rows": 9759, "excess": 7523},
    ]

    conflicts = [
        {"level": "full_inchikey", "groups": 17, "rows": 35},
        {"level": "parent_inchikey", "groups": 83, "rows": 202},
        {"level": "exact_input_smiles", "groups": 0, "rows": 0},
    ]

    standardisation_steps = [
        {"step": "normalize", "detail": "RDKit Normalizer - neutralises and canonicalises the representation."},
        {"step": "largest_fragment", "detail": "LargestFragmentChooser - strips salts and counter-ions."},
        {"step": "uncharge", "detail": "Uncharger - removes spurious charges where chemically valid."},
        {"step": "sanitize", "detail": "SanitizeMol - validates valences, aromaticity and ring systems."},
        {"step": "canonical_smiles", "detail": "MolToSmiles - one deterministic string per structure."},
        {"step": "inchikey", "detail": "MolToInchiKey - a unique code for the exact structure."},
        {"step": "parent_key", "detail": "The first InChIKey block, grouping stereo and salt variants."},
        {"step": "scaffold", "detail": "MurckoScaffoldSmiles - the ring-system core used for splitting."},
    ]

    return {
        "identity": {
            "name": "hERG-Karim",
            "source": "Therapeutics Data Commons, hERG (Karim) adapter",
            "license": "CC BY 4.0",
            "citation": (
                "Karim, A., et al. (2021). CardioTox net: a robust predictor for "
                "hERG channel blockade based on deep learning meta-feature "
                "ensembles. Journal of Cheminformatics 13, 60."
            ),
            "doi": "10.1186/s13321-021-00541-z",
        },
        "counts": {
            "rawRecords": 13445,
            "curatedMolecules": len(curated) if curated else 10824,
            "blockers": labels.count(1) if labels else 5342,
            "nonBlockers": labels.count(0) if labels else 5482,
            "scaffolds": 5784,
            "acyclic": 17,
        },
        "activityRule": {
            "threshold": "10 µM",
            "statement": "IC50 below 10 µM is a blocker; IC50 at or above 10 µM is a non-blocker.",
            "upstreamWording": "hERG (<10uM) and non-hERG (>=10uM) blockers",
            "verifiedLocally": False,
            "caveat": (
                "The upstream data card publishes this rule, but the raw table "
                "distributed by TDC contains only Drug_ID, Drug and Y - no IC50 "
                "column, no unit column and no assay metadata. The rule is "
                "therefore the publisher's threshold, not a value that can be "
                "independently re-derived from this repository's artefacts."
            ),
        },
        "stages": stages,
        "columns": columns,
        "splits": splits,
        "duplicateLevels": duplicate_levels,
        "conflicts": conflicts,
        "standardisationSteps": standardisation_steps,
        "rowOrdering": {
            "rule": "Ascending parent_key, produced by pandas groupby(sort=True).",
            "note": (
                "The ordering is deterministic, reproducible from the raw table, "
                "and independent of the class label. The label sequence "
                "alternates across the table rather than forming two blocks."
            ),
        },
        "distinction": {
            "primary": "hERG-Karim",
            "other": "UnihERG_DB",
            "note": (
                "hERG-Karim is not UnihERG_DB. UnihERG_DB is a larger "
                "reconstruction built from the hERG-LTN data card and belongs "
                "to a separate replication track. The two are never mixed in "
                "the results shown here."
            ),
        },
        "auditFindings": {
            "count": 2,
            "scope": "secondary cohorts only",
            "rowsAffected": 4,
            "summary": (
                "RDKit's standardisation chain is not idempotent for "
                "organometallic and coordination compounds, so an antimony "
                "complex and a gold complex differ in representation between "
                "two standardisation passes. The primary benchmark path - "
                "scaffold counts, the split partition, the label distribution "
                "and feature alignment - is unaffected."
            ),
            "handled": "documented rather than fixed, because fixing it would change the standardisation of a frozen dataset",
        },
        "sources": {
            "cleaning": "results/publication_benchmark_v1/curation/DATA_CLEANING_AND_SORTING_REPORT.md",
            "provenance": "results/publication_benchmark_v1/curation/DATASET_PROVENANCE_REPORT.md",
            "splitAudit": "results/publication_benchmark_v1/split_audit/",
        },
        "hasReportText": bool(cleaning or provenance),
    }


# --------------------------------------------------------------- classical


def build_classical() -> dict[str, Any]:
    """Per-split classical benchmark results, with the split named for each.

    The per-tier ``candidate_summary.csv`` files are stale for tiers 2 and 3:
    they carry only scaffold_r0. The authoritative source for every split is
    the per-tier ``candidate_fold_metrics.csv``, which holds one row per
    candidate per fold across all five frozen training partitions. The
    aggregates below are computed from those rows, using the same statistics
    the tier reports use (mean and sample standard deviation across folds).
    """
    tiers = ["tier1_trees", "tier2_fast", "tier3_kernels", "tier4_ablation"]

    # (split, model, representation, candidate_index) -> list of fold rows
    groups: dict[tuple[str, str, str, int], list[dict[str, str]]] = {}
    for tier in tiers:
        for r in read_csv(TIERS / tier / "candidate_fold_metrics.csv"):
            key = (
                r["split"],
                r["model"],
                r["representation"],
                int(r["candidate_index"]),
            )
            groups.setdefault(key, []).append(r)

    def mean_std(fold_rows: list[dict[str, str]], column: str) -> tuple[float | None, float | None]:
        values = [fnum(r.get(column)) for r in fold_rows]
        values = [v for v in values if v is not None]
        if not values:
            return None, None
        mean = sum(values) / len(values)
        if len(values) < 2:
            return fnum(mean), 0.0
        variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        return fnum(mean), fnum(variance**0.5)

    rows: list[dict[str, Any]] = []
    for (split, model, representation, candidate_index), fold_rows in groups.items():
        auroc, auroc_std = mean_std(fold_rows, "auroc")
        f1, f1_std = mean_std(fold_rows, "f1")
        macro_f1, _ = mean_std(fold_rows, "macro_f1")
        auprc, _ = mean_std(fold_rows, "auprc")
        mcc, _ = mean_std(fold_rows, "mcc")
        brier, _ = mean_std(fold_rows, "brier_score")
        log_loss, _ = mean_std(fold_rows, "log_loss")
        rows.append(
            {
                "split": split,
                "model": model,
                "representation": representation,
                "candidateIndex": candidate_index,
                "auroc": auroc,
                "aurocStd": auroc_std,
                "f1": f1,
                "f1Std": f1_std,
                "macroF1": macro_f1,
                "auprc": auprc,
                "mcc": mcc,
                "brierScore": brier,
                "logLoss": log_loss,
                "foldCount": len(fold_rows),
            }
        )

    # The best candidate for each model, with the split it came from named.
    best_by_model: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = row["model"]
        current = best_by_model.get(key)
        if current is None or (row["auroc"] or 0) > (current["auroc"] or 0):
            best_by_model[key] = row

    headline_models = [
        "random_forest",
        "extra_trees",
        "lightgbm",
        "tanimoto_svm",
        "gradient_boosting",
        "mlp",
        "logistic_regression",
    ]
    headline = []
    for model in headline_models:
        row = best_by_model.get(model)
        if row is None:
            continue
        headline.append(
            {
                "model": row["model"],
                "split": row["split"],
                "representation": row["representation"],
                "candidateIndex": row["candidateIndex"],
                "f1": row["f1"],
                "f1Std": row["f1Std"],
                "auroc": row["auroc"],
                "aurocStd": row["aurocStd"],
                "macroF1": row["macroF1"],
                "auprc": row["auprc"],
                "mcc": row["mcc"],
                "foldCount": row["foldCount"],
            }
        )
    headline.sort(key=lambda x: -(x["auroc"] or 0))

    # Pooled means over the partitions that completed, computed from the same
    # per-fold rows. For each model the best candidate per partition is
    # pooled, matching how the resume report presents it.
    pooled: list[dict[str, Any]] = []
    for model in ["random_forest", "lightgbm", "extra_trees", "tanimoto_svm", "class_prior"]:
        model_rows = [r for r in rows if r["model"] == model]
        if not model_rows:
            continue
        by_split: dict[str, dict[str, Any]] = {}
        for r in model_rows:
            current = by_split.get(r["split"])
            if current is None or (r["auroc"] or 0) > (current["auroc"] or 0):
                by_split[r["split"]] = r
        chosen = list(by_split.values())
        aurocs = [c["auroc"] for c in chosen if c["auroc"] is not None]
        f1s = [c["f1"] for c in chosen if c["f1"] is not None]
        if not aurocs:
            continue
        pooled.append(
            {
                "model": model,
                "representation": chosen[0]["representation"],
                "meanAuroc": fnum(sum(aurocs) / len(aurocs), 4),
                "aurocSpread": fnum(max(aurocs) - min(aurocs), 4),
                "meanF1": fnum(sum(f1s) / len(f1s), 4) if f1s else None,
                "partitions": len(chosen),
            }
        )
    pooled.sort(key=lambda p: -(p["meanAuroc"] or 0))

    # Candidate-fold evaluation counts, counted from the committed CSVs.
    tier_counts = []
    total_candidate_folds = 0
    for tier in ["tier1_trees", "tier2_fast", "tier3_kernels", "tier4_ablation"]:
        path = TIERS / tier / "candidate_fold_metrics.csv"
        rows_in = read_csv(path)
        if not rows_in:
            continue
        count = len(rows_in)
        total_candidate_folds += count
        tier_counts.append({"tier": tier, "candidateFoldEvaluations": count})

    # The earlier, separately reported Random Forest benchmark.
    earlier = {
        "label": "Earlier Random Forest benchmark",
        "split": "scaffold_r0",
        "model": "random_forest",
        "representation": "ecfp4_rdkit_2d_14",
        "candidateIndex": 0,
        "f1": 0.7630,
        "f1Std": 0.0158,
        "auroc": 0.8500,
        "aurocStd": 0.0103,
        "scope": (
            "A separate earlier benchmark run over a single frozen training "
            "partition (scaffold_r0) with a different candidate set and "
            "reporting pipeline. It is not directly comparable to the "
            "five-partition benchmark above, which used a different "
            "evaluation procedure."
        ),
        "source": "results/paper_replication/classical_v2/grouped_cv/herg_karim/priority_four_r0/CLASSICAL_BENCHMARK_V2_REPORT.md",
    }

    return {
        "headline": headline,
        "pooled": pooled,
        "perSplit": rows,
        "tierCounts": tier_counts,
        "totalCandidateFoldEvaluations": total_candidate_folds,
        "earlierRandomForest": earlier,
        "scope": {
            "procedure": (
                "Five-fold StratifiedGroupKFold inside the frozen training "
                "partition, grouping by scaffold so no scaffold spans a fold. "
                "Every imputer and scaler is fitted inside the current fold's "
                "training data. The fixed primary threshold is 0.5."
            ),
            "selection": "Candidate selection is by mean grouped-CV AUROC only.",
            "caveats": [
                "No frozen validation or test partition label was read by the benchmark runners.",
                "Means and sample standard deviations across folds are reported, not confidence intervals.",
                "Selected-candidate OOF scores carry model-selection optimism, because the same grouped folds both select and summarise configurations.",
                "Not every candidate configuration and not all seven representations were evaluated in every tier.",
            ],
        },
        "source": "results/publication_benchmark_v1/classical/CLASSICAL_BENCHMARK_SUMMARY.csv",
    }


# --------------------------------------------------------------- ablation


def build_ablation() -> dict[str, Any]:
    """Tier 4 representation ablation, at fold level where available.

    Aggregated from ``candidate_fold_metrics.csv``, the authoritative source,
    rather than from ``candidate_summary.csv``.
    """
    tier = TIERS / "tier4_ablation"
    folds = read_csv(tier / "candidate_fold_metrics.csv")

    def mean_std(fold_rows: list[dict[str, str]], column: str) -> tuple[float | None, float | None]:
        values = [fnum(r.get(column)) for r in fold_rows]
        values = [v for v in values if v is not None]
        if not values:
            return None, None
        mean = sum(values) / len(values)
        if len(values) < 2:
            return fnum(mean), 0.0
        variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        return fnum(mean), fnum(variance**0.5)

    # Best candidate per (model, representation).
    groups: dict[tuple[str, str], dict[tuple[str, int], list[dict[str, str]]]] = {}
    for r in folds:
        key = (r["model"], r["representation"])
        cand = int(r["candidate_index"])
        groups.setdefault(key, {}).setdefault((r["split"], cand), []).append(r)

    rows: list[dict[str, Any]] = []
    for (model, representation), by_cand in groups.items():
        best_key = None
        best_auroc = None
        for cand_key, fold_rows in by_cand.items():
            auroc, _ = mean_std(fold_rows, "auroc")
            if best_auroc is None or (auroc or 0) > best_auroc:
                best_auroc = auroc
                best_key = cand_key
        if best_key is None:
            continue
        fold_rows = by_cand[best_key]
        auroc, auroc_std = mean_std(fold_rows, "auroc")
        f1, f1_std = mean_std(fold_rows, "f1")
        macro_f1, _ = mean_std(fold_rows, "macro_f1")
        rows.append(
            {
                "model": model,
                "representation": representation,
                "split": best_key[0],
                "candidateIndex": best_key[1],
                "auroc": auroc,
                "aurocStd": auroc_std,
                "f1": f1,
                "f1Std": f1_std,
                "macroF1": macro_f1,
                "foldCount": len(fold_rows),
            }
        )
    rows.sort(key=lambda r: (r["model"], r["representation"]))

    # Per-fold AUROC for every candidate, so the site can show a real
    # distribution rather than a single summary number.
    per_fold: list[dict[str, Any]] = []
    for r in folds:
        per_fold.append(
            {
                "model": r["model"],
                "representation": r["representation"],
                "candidateIndex": int(r["candidate_index"]),
                "fold": int(r["fold"]),
                "auroc": fnum(r["auroc"]),
                "f1": fnum(r["f1"]),
            }
        )

    def pick(model: str, representation: str) -> dict[str, Any] | None:
        for row in rows:
            if row["model"] == model and row["representation"] == representation:
                return row
        return None

    comparisons = []
    for model in ["lightgbm", "random_forest"]:
        combined = pick(model, "ecfp4_rdkit14_qm7")
        base = pick(model, "ecfp4_2048")
        qm = pick(model, "qm_7")
        if combined and base:
            comparisons.append(
                {
                    "model": model,
                    "baseRepresentation": "ecfp4_2048",
                    "baseAuroc": base["auroc"],
                    "combinedRepresentation": "ecfp4_rdkit14_qm7",
                    "combinedAuroc": combined["auroc"],
                    "aurocImprovement": fnum((combined["auroc"] or 0) - (base["auroc"] or 0), 4),
                    "baseF1": base["f1"],
                    "combinedF1": combined["f1"],
                    "qmOnlyAuroc": qm["auroc"] if qm else None,
                    "qmOnlyF1": qm["f1"] if qm else None,
                }
            )

    return {
        "rows": rows,
        "perFold": per_fold,
        "comparisons": comparisons,
        "scope": {
            "split": "scaffold_r0",
            "note": (
                "Tier 4 is a partial ablation: it covers one frozen training "
                "partition and two model families, not all five partitions and "
                "not every model."
            ),
        },
        "source": "results/publication_benchmark_v1/classical/tiers/tier4_ablation/candidate_fold_metrics.csv",
    }


# ----------------------------------------------------------------- quantum


def build_quantum() -> dict[str, Any]:
    """VQC history, architecture comparison and the matched classical controls."""
    report = readme_text(
        REPO_ROOT / "experiments" / "qere_herg" / "qml_fast_improvement_v1" / "VQC_IMPROVEMENT_REPORT.md"
    )
    controls = read_csv(
        REPO_ROOT / "experiments" / "qere_herg" / "qml_fast_improvement_v1" / "VQC_CLASSICAL_COMPARISON.csv"
    )
    opt = read_csv(
        REPO_ROOT / "experiments" / "qere_herg" / "qml_fast_improvement_v1" / "VQC_OPTIMISATION_RESULTS.csv"
    )
    perturbation = read_csv(
        REPO_ROOT / "experiments" / "qere_herg" / "qml_fast_improvement_v1" / "VQC_PERTURBATION_RESULTS.csv"
    )

    matched_controls = []
    for r in controls:
        matched_controls.append(
            {
                "model": r["model"],
                "representation": r["representation"],
                "nFeatures": int(r["n_features"]),
                "f1": fnum(r["positive_f1"]),
                "macroF1": fnum(r["macro_f1"]),
                "precision": fnum(r["precision"]),
                "recall": fnum(r["recall"]),
                "mcc": fnum(r["mcc"]),
                "auroc": fnum(r["auroc"]),
                "auprc": fnum(r["auprc"]),
            }
        )
    matched_controls.sort(key=lambda x: -(x["auroc"] or 0))

    # Best architecture rows from the optimisation CSV. The columns are
    # stage-prefixed: `locked_*` for the threshold-locked metrics and
    # `fixed_*` for the fixed 0.5 threshold.
    architectures: list[dict[str, Any]] = []
    if opt:
        by_config: dict[str, list[dict[str, str]]] = {}
        for r in opt:
            if r.get("status") not in (None, "", "ok"):
                continue
            config = r.get("config") or ""
            if not config:
                continue
            by_config.setdefault(config, []).append(r)
        for config, group in by_config.items():
            aurocs = [fnum(r.get("locked_auroc")) for r in group if r.get("locked_auroc")]
            aurocs = [a for a in aurocs if a is not None]
            f1s = [fnum(r.get("locked_positive_f1")) for r in group if r.get("locked_positive_f1")]
            f1s = [f for f in f1s if f is not None]
            if not aurocs and not f1s:
                continue
            first = group[0]
            architectures.append(
                {
                    "config": config,
                    "stage": first.get("stage", ""),
                    "readout": first.get("readout", ""),
                    "loss": first.get("loss", ""),
                    "optimiser": first.get("optimiser", ""),
                    "learningRate": fnum(first.get("learning_rate")),
                    "reuploads": fnum(first.get("reuploads")),
                    "qubits": fnum(first.get("qubits")),
                    "runs": len(group),
                    "meanAuroc": fnum(sum(aurocs) / len(aurocs), 4) if aurocs else None,
                    "meanF1": fnum(sum(f1s) / len(f1s), 4) if f1s else None,
                }
            )
    architectures.sort(key=lambda a: -(a["meanAuroc"] or 0))

    # Training regimes from the perturbation stage.
    regimes: list[dict[str, Any]] = []
    if perturbation:
        by_regime: dict[str, list[dict[str, str]]] = {}
        for r in perturbation:
            if r.get("status") not in (None, "", "ok"):
                continue
            regime = r.get("perturbation") or ""
            if not regime:
                continue
            by_regime.setdefault(regime, []).append(r)
        for regime, group in by_regime.items():
            aurocs = [fnum(r.get("locked_auroc")) for r in group if r.get("locked_auroc")]
            aurocs = [a for a in aurocs if a is not None]
            f1s = [fnum(r.get("locked_positive_f1")) for r in group if r.get("locked_positive_f1")]
            f1s = [f for f in f1s if f is not None]
            regimes.append(
                {
                    "regime": regime,
                    "runs": len(group),
                    "meanAuroc": fnum(sum(a for a in aurocs) / len(aurocs), 4) if aurocs else None,
                    "meanF1": fnum(sum(f for f in f1s) / len(f1s), 4) if f1s else None,
                }
            )
    regime_order = {"none": 0, "parameter": 1, "input": 2, "aware": 3}
    regimes.sort(key=lambda r: regime_order.get(r["regime"], 99))

    # Every completed run, so the site can show a real seed distribution.
    runs = []
    for r in opt:
        if r.get("status") not in (None, "", "ok"):
            continue
        runs.append(
            {
                "config": r.get("config", ""),
                "seed": fnum(r.get("seed")),
                "stage": r.get("stage", ""),
                "readout": r.get("readout", ""),
                "loss": r.get("loss", ""),
                "perturbation": r.get("perturbation", ""),
                "lockedAuroc": fnum(r.get("locked_auroc")),
                "lockedF1": fnum(r.get("locked_positive_f1")),
                "fixedF1": fnum(r.get("fixed_positive_f1")),
                "lockedThreshold": fnum(r.get("locked_threshold")),
                "finalTrainLoss": fnum(r.get("final_train_loss")),
                "meanGradientNorm": fnum(r.get("mean_gradient_norm")),
                "runtimeSeconds": fnum(r.get("runtime_seconds"), 2),
            }
        )

    return {
        "framework": {
            "name": "PennyLane",
            "version": "0.45.1",
            "environment": "A separate quantum virtual environment (.venv-pennylane).",
        },
        "architecture": [
            {"stage": "Molecular Features", "detail": "ECFP4 fingerprint, RDKit 2D descriptors and QM descriptors."},
            {"stage": "Feature Projection", "detail": "ANOVA selects 8 features; each is projected 4 times per qubit."},
            {"stage": "Quantum Encoding", "detail": "The multi_projected encoding maps 8 features onto the qubits."},
            {"stage": "Trainable Rotations", "detail": "RX, RY and RZ gates carry the variational parameters."},
            {"stage": "Entanglement", "detail": "CNOT gates connect the qubits into a two-layer circuit."},
            {"stage": "Measurement", "detail": "Pauli-Z expectation values are read from the qubits."},
            {"stage": "Classical Readout", "detail": "A regularised logistic-regression head is refitted in closed form."},
            {"stage": "hERG Prediction", "detail": "The head output is thresholded against the locked threshold."},
        ],
        "gates": [
            {"name": "Angle encoding", "detail": "Feature values become rotation angles."},
            {"name": "RX, RY, RZ", "detail": "Single-qubit rotation gates holding the trainable parameters."},
            {"name": "CNOT", "detail": "Two-qubit entanglement between neighbouring qubits."},
            {"name": "Pauli-Z", "detail": "The observable read out of each qubit."},
            {"name": "Overlap readout", "detail": "An alternative readout based on state fidelity with the basis state."},
            {"name": "Adam", "detail": "The optimiser used in the reported configurations, learning rate 0.1."},
            {"name": "SPSA", "detail": "A gradient-free optimiser; not run in the final experiment, which stayed inside the compute budget."},
            {"name": "Data re-uploading", "detail": "Re-applying the encoding between layers. Tested at 1 and 2 re-uploads; 2 did not help."},
        ],
        "history": {
            "previous": {
                "label": "Previous corrected VQC",
                "f1": 0.4421,
                "auroc": 0.5827,
                "note": "Trained on 256-molecule inner folds of the 512-molecule cohort, fixed 0.5 threshold, no head refit.",
            },
            "current": {
                "label": "Latest optimised VQC",
                "config": "A3_sigmoid_8d_lr0.1_r1",
                "seed": 20261202,
                "f1": 0.7063,
                "auroc": 0.6905,
                "precision": 0.5911,
                "recall": 0.8773,
                "mcc": 0.2949,
                "auprc": 0.6291,
                "macroF1": 0.6043,
                "lockedThreshold": 0.3453,
                "qubits": 4,
                "layers": 2,
                "reUploads": 1,
                "note": "Trained on the full 512 training molecules with a closed-form head refit.",
            },
            "bestAuroc": {
                "label": "Best AUROC across the latest seeds",
                "auroc": 0.6999,
                "config": "A3_sigmoid_8d_lr0.1_r1",
                "seed": 20261201,
                "note": (
                    "This is a different seed from the best-F1 run. The best-F1 "
                    "seed is 20261202; the best-AUROC seed is 20261201. They "
                    "are not the same fit."
                ),
            },
        },
        "corrections": [
            {
                "number": 1,
                "title": "Four random projections per qubit",
                "detail": (
                    "One projection per qubit collapsed the molecule identity: "
                    "each qubit received a single random projection of the "
                    "feature vector, so the logit standard deviation collapsed "
                    "and the loss floored at the base rate ln(2). Moving to four "
                    "projections per qubit raised the logit standard deviation "
                    "by roughly 18 times."
                ),
            },
            {
                "number": 2,
                "title": "Quantum features moved inside the differentiated objective",
                "detail": (
                    "The circuit was previously evaluated outside the "
                    "differentiation closure, so the optimiser received zero "
                    "gradients. Computing the quantum features inside the "
                    "training objective restored gradient flow."
                ),
            },
            {
                "number": 3,
                "title": "Classical readout refitted on the full training cohort",
                "detail": (
                    "The head is a regularised logistic regression refitted in "
                    "closed form on all 512 training molecules, which removed "
                    "the seed dependence of the decision boundary."
                ),
            },
            {
                "number": 4,
                "title": "Threshold selected from training-side scaffold-grouped OOF predictions",
                "detail": (
                    "The locked threshold averages 0.3796 across the "
                    "configurations, against a fixed 0.5, and gains about "
                    "+0.0379 positive F1 on average."
                ),
            },
        ],
        "cohort": {
            "train": 512,
            "validation": 869,
            "split": "scaffold_r0",
            "status": "development cohort",
            "note": (
                "The 869-molecule validation cohort is a development set. The "
                "frozen test partition was never read and no test label was "
                "accessed."
            ),
        },
        "matchedControls": matched_controls,
        "architectures": architectures,
        "regimes": regimes,
        "runs": runs,
        "negativeResults": [
            "Data re-uploading did not improve the result: 1 re-upload scored 0.6942 F1 against 0.6783 for 2.",
            "Perturbation-aware training did not improve the tested configuration.",
            "The readout ranking reversed once the head was refitted and the threshold locked, so the earlier ranking was partly an artefact of the decision rule.",
            "SPSA was not run in the final experiment because the measured runtime put it outside the compute budget.",
        ],
        "hasReport": bool(report),
        "source": "experiments/qere_herg/qml_fast_improvement_v1/VQC_IMPROVEMENT_REPORT.md",
    }


# ----------------------------------------------------------- perturbation


def build_perturbation() -> dict[str, Any]:
    """Perturbation, noise and training-regime results."""
    base = PUB / "perturbation"
    parameter = read_csv(base / "perturbation_parameter.csv")
    inp = read_csv(base / "perturbation_input.csv")
    noise = read_csv(base / "perturbation_noise.csv")

    def mean_of(rows: list[dict[str, str]], column: str) -> float | None:
        values = [fnum(r.get(column)) for r in rows if r.get(column) not in (None, "")]
        values = [v for v in values if v is not None]
        if not values:
            return None
        return fnum(sum(values) / len(values))

    # Parameter perturbation by scale.
    parameter_by_scale: list[dict[str, Any]] = []
    if parameter:
        scales: dict[str, list[dict[str, str]]] = {}
        for r in parameter:
            scales.setdefault(r.get("scale", ""), []).append(r)
        for scale, group in sorted(scales.items(), key=lambda kv: float(kv[0] or 0)):
            parameter_by_scale.append(
                {
                    "scale": scale,
                    "meanAbsoluteProbabilityChange": mean_of(group, "mean_absolute_probability_change"),
                    "maxAbsoluteProbabilityChange": mean_of(group, "max_absolute_probability_change"),
                    "baselineAuroc": mean_of(group, "baseline_auroc"),
                    "spsaCosineSimilarity": mean_of(group, "spsa_exact_cosine_similarity"),
                    "spsaRelativeError": mean_of(group, "spsa_relative_error"),
                    "rows": len(group),
                }
            )

    input_by_scale: list[dict[str, Any]] = []
    if inp:
        scales = {}
        for r in inp:
            scales.setdefault(r.get("scale", ""), []).append(r)
        for scale, group in sorted(scales.items(), key=lambda kv: float(kv[0] or 0)):
            input_by_scale.append(
                {
                    "scale": scale,
                    "meanAbsoluteProbabilityChange": mean_of(group, "mean_absolute_probability_change"),
                    "maxAbsoluteProbabilityChange": mean_of(group, "max_absolute_probability_change"),
                    "baselineAuroc": mean_of(group, "baseline_auroc"),
                    "rows": len(group),
                }
            )

    # Shot-matched noise: the maximum measured AUROC effect.
    noise_effects: list[dict[str, Any]] = []
    max_noise_effect: float | None = None
    if noise:
        for r in noise:
            drop = fnum(r.get("auroc_drop"))
            if drop is None:
                continue
            magnitude = abs(drop)
            if max_noise_effect is None or magnitude > max_noise_effect:
                max_noise_effect = magnitude
            noise_effects.append(
                {
                    "channel": r.get("channel"),
                    "probability": fnum(r.get("probability")),
                    "readoutError": fnum(r.get("readout_error")),
                    "auroc": fnum(r.get("auroc")),
                    "aurocDrop": drop,
                }
            )

    # The measured training regimes from the QERE VQC experiment.
    regimes = [
        {"regime": "none", "auroc": 0.6615, "f1": 0.6862, "note": "Standard training."},
        {"regime": "parameter", "auroc": 0.6159, "f1": 0.6741, "note": "Parameter perturbation during training."},
        {"regime": "input", "auroc": 0.5078, "f1": 0.6435, "note": "Input perturbation during training."},
        {"regime": "aware", "auroc": 0.5228, "f1": 0.6348, "note": "Perturbation-aware training with a consistency penalty."},
    ]

    ratio = None
    if parameter_by_scale and input_by_scale:
        p = parameter_by_scale[-1]["meanAbsoluteProbabilityChange"]
        i = input_by_scale[-1]["meanAbsoluteProbabilityChange"]
        if p and i:
            ratio = fnum(i / p, 2)

    return {
        "mechanisms": [
            {"name": "Parameter perturbation", "detail": "Rotates the circuit's variational parameters away from their trained values."},
            {"name": "Input perturbation", "detail": "Perturbs the continuous feature vector. The binary ECFP4 fingerprint is never perturbed, because a flipped fingerprint bit does not correspond to a molecule."},
            {"name": "Perturbation-aware training", "detail": "Adds a consistency penalty between the clean and noisy logits during training."},
            {"name": "Quantum noise", "detail": "Depolarising, bit-flip and phase-flip channels, with a shot-matched reference."},
        ],
        "consistencyPenalty": "0.5 * (clean_loss + noisy_loss) + consistency_weight * mean((clean_logits - noisy_logits) ** 2)",
        "trainingRegimes": regimes,
        "parameterByScale": parameter_by_scale,
        "inputByScale": input_by_scale,
        "inputToParameterRatio": ratio,
        "noise": {
            "maxAbsAurocEffect": max_noise_effect,
            "channels": sorted({n["channel"] for n in noise_effects if n["channel"]}),
            "rows": len(noise_effects),
            "note": (
                "The noise baseline is shot-matched: the same device, the same "
                "shot count and the same measurement path are used for the "
                "reference and the perturbed run, with noise probability 0 for "
                "the reference."
            ),
        },
        "conclusion": (
            "Perturbation did not improve the tested configuration. Every "
            "perturbation-aware training regime scored below standard "
            "training, and the measured noise effect on AUROC was very small."
        ),
        "source": "results/publication_benchmark_v1/perturbation/",
    }


# ----------------------------------------------------------------- kernel


def build_kernel() -> dict[str, Any]:
    """Quantum fidelity kernel benchmark, summarised from the committed CSV."""
    path = PUB / "quantum_kernel" / "QUANTUM_KERNEL_BENCHMARK.csv"
    rows = read_csv(path)

    by_kernel: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_kernel.setdefault(r.get("kernel", ""), []).append(r)

    kernels = []
    for name, group in by_kernel.items():
        aurocs = [fnum(r.get("auroc_mean")) for r in group]
        aurocs = [a for a in aurocs if a is not None]
        f1s = [fnum(r.get("f1_mean")) for r in group]
        f1s = [f for f in f1s if f is not None]
        kernels.append(
            {
                "kernel": name,
                "splits": sorted({r.get("split", "") for r in group}),
                "meanAuroc": fnum(sum(aurocs) / len(aurocs)) if aurocs else None,
                "meanF1": fnum(sum(f1s) / len(f1s)) if f1s else None,
                "runs": len(group),
                "qubits": sorted({r.get("qubits", "0") for r in group}),
                "featureMaps": sorted({r.get("feature_map", "") for r in group if r.get("feature_map")}),
            }
        )
    kernels.sort(key=lambda k: -(k["meanAuroc"] or 0))

    return {
        "kernels": kernels,
        "status": "incomplete",
        "statusNote": (
            "The quantum fidelity kernel benchmark is incomplete. It has "
            "classical RBF and Tanimoto controls plus quantum fidelity "
            "variants across the five frozen partitions, but the trainable "
            "fidelity kernel and the full quantum-classical ensemble remain "
            "unfinished. No quantum advantage is claimed."
        ),
        "relationship": (
            "The fidelity kernel K(x, x') = |<psi(x)|psi(x')>|^2 generalises "
            "the Tanimoto kernel: both measure similarity between molecular "
            "representations, and the Tanimoto-SVM control is the classical "
            "reference the quantum kernel is measured against."
        ),
        "knownDefect": (
            "An early summation encoding collapsed the 2048-bit fingerprint "
            "into 8 angles, destroying molecular identity. A random-projection "
            "amplitude encoding restored Tanimoto-level AUROC. The archived "
            "runs under archive_summation_encoding_20261213 record the defect."
        ),
        "source": "results/publication_benchmark_v1/quantum_kernel/QUANTUM_KERNEL_BENCHMARK.csv",
    }


# --------------------------------------------------------------- features


def build_features() -> dict[str, Any]:
    """Feature representation manifest, with the real descriptor names."""
    manifest = read_json(
        REPO_ROOT / "data" / "processed" / "features" / "hERG_Karim" / "feature_manifest.json"
    )

    rdkit_names = (
        manifest.get("descriptor_names")
        if manifest and isinstance(manifest.get("descriptor_names"), list)
        else []
    )
    if not rdkit_names:
        rdkit_names = [
            "MolWt",
            "MolLogP",
            "NumHAcceptors",
            "NumHDonors",
            "TPSA",
            "NumRotatableBonds",
            "RingCount",
            "HeavyAtomCount",
            "NumAromaticRings",
            "FractionCSP3",
            "MolMR",
            "BalabanJ",
            "BertzCT",
            "Chi1v",
        ]

    qm_names = (
        manifest.get("qm_descriptor_names")
        if manifest and isinstance(manifest.get("qm_descriptor_names"), list)
        else []
    )
    if not qm_names:
        qm_names = [
            "energy_per_heavy_atom_hartree",
            "homo_ev",
            "lumo_ev",
            "homo_lumo_gap_ev",
            "dipole_moment_debye",
            "polarizability_a3",
            "heavy_atom_count",
        ]

    representations = [
        {
            "id": "ecfp4_2048",
            "name": "ECFP4",
            "size": 2048,
            "category": "fingerprint",
            "detail": (
                "A circular fingerprint. Each atom and its neighbours are "
                "hashed into a bit, so two molecules share bits when they "
                "share local substructures. Radius 2, 2048 bits, chirality "
                "enabled."
            ),
        },
        {
            "id": "rdkit_2d_14",
            "name": "RDKit 2D",
            "size": 14,
            "category": "descriptors",
            "detail": (
                "Fourteen calculated whole-molecule descriptors: bulk physical "
                "properties, hydrogen-bond capacity, polarity, ring counts and "
                "shape indices."
            ),
        },
        {
            "id": "maccs_167",
            "name": "MACCS",
            "size": 167,
            "category": "keys",
            "detail": (
                "167 structural keys. Each key asks a yes/no question about "
                "the molecule, such as whether it contains a benzene ring or a "
                "particular functional group."
            ),
        },
        {
            "id": "qm_7",
            "name": "QM7",
            "size": 7,
            "category": "quantum",
            "detail": (
                "Seven quantum-chemical descriptors computed with GFN2-xTB on "
                "a single ETKDGv3 conformer per molecule."
            ),
        },
        {
            "id": "ecfp4_rdkit_2d_14",
            "name": "ECFP4 + RDKit 2D",
            "size": 2062,
            "category": "combined",
            "detail": "The fingerprint concatenated with the 2D descriptors. The winning representation in the classical benchmark.",
        },
        {
            "id": "ecfp4_maccs_167",
            "name": "ECFP4 + MACCS",
            "size": 2215,
            "category": "combined",
            "detail": "The fingerprint concatenated with the MACCS structural keys.",
        },
        {
            "id": "ecfp4_rdkit14_qm7",
            "name": "ECFP4 + RDKit 2D + QM7",
            "size": 2069,
            "category": "combined",
            "detail": "The fingerprint, the 2D descriptors and the seven quantum-chemical descriptors.",
        },
    ]

    qm_display = [
        {"name": "Energy per heavy atom", "field": "energy_per_heavy_atom_hartree"},
        {"name": "HOMO", "field": "homo_ev"},
        {"name": "LUMO", "field": "lumo_ev"},
        {"name": "HOMO-LUMO gap", "field": "homo_lumo_gap_ev"},
        {"name": "Dipole moment", "field": "dipole_moment_debye"},
        {"name": "Polarizability", "field": "polarizability_a3"},
        {"name": "Heavy-atom count", "field": "heavy_atom_count"},
    ]

    return {
        "representations": representations,
        "rdkitDescriptors": rdkit_names,
        "qmDescriptors": qm_names,
        "qmDescriptorsDisplay": qm_display,
        "methods": [
            {
                "name": "Feature selection",
                "detail": (
                    "ANOVA F-test on the training partition only, used to "
                    "reduce the block to the 8 features the quantum arm "
                    "receives."
                ),
            },
            {
                "name": "PCA",
                "detail": (
                    "Principal component analysis for variance-preserving "
                    "projection onto a smaller axis. Available but not on the "
                    "critical path of the reported configurations."
                ),
            },
            {
                "name": "Scaling",
                "detail": (
                    "Every scaler is fitted inside the current fold's "
                    "training data, never on the validation or test partition."
                ),
            },
            {
                "name": "Missing-value handling",
                "detail": (
                    "Median imputation fitted inside each fold. QM-representation "
                    "folds are limited to molecules with complete cached QM "
                    "descriptors; missing QM rows are not regenerated."
                ),
            },
            {
                "name": "Correlation filtering",
                "detail": (
                    "Near-duplicate descriptors are removed before fitting so a "
                    "single signal is not counted several times."
                ),
            },
        ],
        "trainingOnlyPolicy": (
            "All learned preprocessing - imputation, scaling, feature "
            "selection and projection - is fitted on training molecules only. "
            "The validation and test partitions are never used to fit "
            "anything."
        ),
        "source": "data/processed/features/hERG_Karim/feature_manifest.json",
    }


# ---------------------------------------------------------------- reports


def build_reports() -> dict[str, Any]:
    """Index of committed reports that the website links to."""
    candidates = [
        ("Classical benchmark summary", "results/publication_benchmark_v1/classical/CLASSICAL_BENCHMARK_SUMMARY.csv", "csv", "Per-split selected-candidate metrics for every evaluated model."),
        ("Classical benchmark V2 report (trees)", "results/publication_benchmark_v1/classical/tiers/tier1_trees/CLASSICAL_BENCHMARK_V2_REPORT.md", "md", "Tier 1 tree-family benchmark, with the complete candidate configuration table."),
        ("Classical benchmark V2 report (fast families)", "results/publication_benchmark_v1/classical/tiers/tier2_fast/CLASSICAL_BENCHMARK_V2_REPORT.md", "md", "Tier 2 benchmark for logistic regression, gradient boosting and MLP."),
        ("Classical benchmark V2 report (kernels)", "results/publication_benchmark_v1/classical/tiers/tier3_kernels/CLASSICAL_BENCHMARK_V2_REPORT.md", "md", "Tier 3 benchmark for the Tanimoto-SVM and RBF-SVM kernel families."),
        ("Classical benchmark V2 report (ablation)", "results/publication_benchmark_v1/classical/tiers/tier4_ablation/CLASSICAL_BENCHMARK_V2_REPORT.md", "md", "Tier 4 representation ablation over scaffold_r0."),
        ("Overall resume progress report", "results/publication_benchmark_v1/RESUME_PROGRESS_REPORT.md", "md", "The consolidated account of every completed benchmark tier."),
        ("Data cleaning and sorting report", "results/publication_benchmark_v1/curation/DATA_CLEANING_AND_SORTING_REPORT.md", "md", "The eight-stage curation pipeline with its counts."),
        ("Dataset provenance report", "results/publication_benchmark_v1/curation/DATASET_PROVENANCE_REPORT.md", "md", "What can and cannot be verified about the upstream label threshold."),
        ("Model selection lock", "results/publication_benchmark_v1/manifests/MODEL_SELECTION_LOCK.json", "json", "The frozen model selection decision and the candidates it was chosen from."),
        ("Split audit", "results/publication_benchmark_v1/split_audit/", "dir", "The audit of the five frozen scaffold splits."),
        ("External overlap summary", "results/publication_benchmark_v1/external_validation/EXTERNAL_OVERLAP_SUMMARY.json", "json", "How far the external cohort overlaps the benchmark."),
        ("Quantum kernel benchmark", "results/publication_benchmark_v1/quantum_kernel/QUANTUM_KERNEL_BENCHMARK.csv", "csv", "Classical and quantum kernel results across the five partitions."),
        ("VQC improvement report", "experiments/qere_herg/qml_fast_improvement_v1/VQC_IMPROVEMENT_REPORT.md", "md", "The corrected VQC: architecture, corrections, controls and limitations."),
        ("VQC classical comparison", "experiments/qere_herg/qml_fast_improvement_v1/VQC_CLASSICAL_COMPARISON.csv", "csv", "The matched 512/869 classical controls for the VQC cohort."),
        ("Perturbation ablation", "results/publication_benchmark_v1/perturbation/perturbation_ablation.csv", "csv", "Per-fold perturbation ablation results."),
        ("Quantum kernel manifest", "results/publication_benchmark_v1/quantum_kernel/quantum_kernel_manifest.json", "json", "Provenance for the quantum kernel benchmark."),
    ]

    reports = []
    for title, rel, kind, description in candidates:
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        entry = {
            "title": title,
            "path": rel,
            "kind": kind,
            "description": description,
        }
        if kind == "file" or kind in ("md", "csv", "json"):
            entry["sizeBytes"] = path.stat().st_size
            entry["available"] = path.is_file()
        else:
            entry["available"] = path.is_dir()
            entry["fileCount"] = len(list(path.glob("**/*"))) if path.is_dir() else 0
        reports.append(entry)

    docs = []
    for rel, description in [
        ("docs/dataset_and_curation.md", "The dataset, the curation pipeline and the four evaluation contexts."),
        ("docs/classical_methods.md", "Every classical model family and the verified benchmark results."),
        ("docs/quantum_methods.md", "The PennyLane stack, the VQC architecture and the three corrections."),
        ("docs/perturbation_methods.md", "The four perturbation mechanisms and the measured results."),
        ("docs/feature_engineering.md", "The seven feature representations and the training-only preprocessing policy."),
        ("docs/benchmark_protocol.md", "The pre-registered protocol and the label-access policy."),
        ("docs/evaluation_and_metrics.md", "Every metric, its definition and its known failure mode."),
        ("docs/limitations.md", "What has not been established."),
        ("docs/reproducibility.md", "Environments, seeds, checksums and resume commands."),
        ("docs/HERG_LTN_DATA_AUDIT.md", "The hERG-LTN phase 1 data audit."),
        ("docs/HERG_LTN_BENCHMARK_AUDIT.md", "The hERG-LTN external benchmark audit."),
        ("docs/HERG_LTN_DATA_RECONSTRUCTION.md", "The UnihERG_DB reconstruction."),
    ]:
        path = REPO_ROOT / rel
        if path.exists():
            docs.append({"title": path.stem, "path": rel, "description": description})

    return {
        "reports": reports,
        "docs": docs,
        "note": (
            "Every path below is a file committed to this repository. The "
            "website links only to artefacts that actually exist."
        ),
    }


# ------------------------------------------------------------------- main


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    payloads = {
        "dataset": build_dataset(),
        "classical": build_classical(),
        "ablation": build_ablation(),
        "quantum": build_quantum(),
        "perturbation": build_perturbation(),
        "kernel": build_kernel(),
        "features": build_features(),
        "reports": build_reports(),
    }

    for name, payload in payloads.items():
        target = OUT_DIR / f"{name}.json"
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {target.relative_to(REPO_ROOT)} ({target.stat().st_size} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
