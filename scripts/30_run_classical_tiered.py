"""Tiered classical benchmark driver.

The full grid of eight model families x seven representations x five partitions
is far larger than the available compute budget, so the benchmark is executed
in cost-ordered tiers. Every tier is resumable and checkpointed, so the
scientifically important results land first and the expensive tail can be
extended later without redoing work.

Tier order is by measured cost per candidate-fold:

* Tier 1 - tree ensembles on the primary representation (Random Forest,
  Extra Trees, LightGBM). Cheap and usually the strongest.
* Tier 2 - the remaining fast families (Logistic Regression, Gradient
  Boosting, MLP) on the primary representation.
* Tier 3 - the kernel families (RBF-SVM, Tanimoto-SVM) on the primary
  representation. These dominate the cost.
* Tier 4 - representation ablation, run per model family over all seven
  representations on scaffold_r0.

Each tier writes into its own directory so a tier can be resumed, inspected or
abandoned independently.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.classical_v2 import MODEL_NAMES, run_v2

PRIMARY = "ecfp4_rdkit_2d_14"
ALL_SPLITS = [f"scaffold_r{index}" for index in range(5)]

# Cost-ordered tiers. Model lists are the ones still outstanding; the driver
# skips any candidate-fold that already has a checkpoint.
TIERS = {
    "tier1_trees": {
        "models": ["random_forest", "extra_trees", "lightgbm"],
        "representations": [PRIMARY],
        "splits": ALL_SPLITS,
        "max_candidates": 12,
    },
    "tier2_fast": {
        "models": ["logistic_regression", "gradient_boosting", "mlp"],
        "representations": [PRIMARY],
        "splits": ALL_SPLITS,
        "max_candidates": 12,
    },
    "tier3_kernels": {
        "models": ["rbf_svm", "tanimoto_svm"],
        # The Tanimoto SVM is defined only on a binary fingerprint, so it is
        # run on ``ecfp4_2048``. It is also by far the cheapest kernel
        # family and it is the classical reference the corrected quantum
        # fidelity kernel has to be compared against, so it is given its own
        # representation here.
        "representations": [PRIMARY, "ecfp4_2048"],
        "splits": ALL_SPLITS,
        "max_candidates": 12,
    },
    # Tier 4 is the representation ablation required by Part 5 of the
    # protocol: every model family is evaluated over all seven cached
    # representations. It is restricted to ``scaffold_r0`` because the
    # ablation asks which representations help each model, not how the
    # ranking transfers between partitions, and the full 9 x 7 x 5 grid
    # is far beyond the compute budget.
    "tier4_ablation": {
        "models": [
            "random_forest",
            "extra_trees",
            "lightgbm",
            "logistic_regression",
            "gradient_boosting",
            "mlp",
            "rbf_svm",
            "tanimoto_svm",
        ],
        "representations": [
            "ecfp4_2048",
            "rdkit_2d_14",
            "maccs_167",
            "ecfp4_rdkit_2d_14",
            "ecfp4_maccs_167",
            "qm_7",
            "ecfp4_rdkit14_qm7",
        ],
        "splits": ["scaffold_r0"],
        "max_candidates": 6,
    },
}


def tier_directory(tier_name: str) -> Path:
    return (
        ROOT
        / "results"
        / "publication_benchmark_v1"
        / "classical"
        / "tiers"
        / tier_name
    )


def run_tier(
    tier_name: str,
    *,
    max_seconds: int | None,
    max_candidates: int | None,
    splits: list[str] | None,
    models: list[str] | None,
    representations: list[str] | None,
    output_dir: Path | None,
    n_jobs: int = 1,
    candidate_indices: dict[str, list[int]] | None = None,
) -> dict:
    spec = TIERS[tier_name]
    directory = output_dir or tier_directory(tier_name)
    directory.mkdir(parents=True, exist_ok=True)

    manifest_path = directory / "run_manifest.json"
    scope = {
        "splits": splits or spec["splits"],
        "models": models or spec["models"],
        "representations": representations or spec["representations"],
        "max_candidates": max_candidates or spec["max_candidates"],
        "candidate_indices": {
            **(spec.get("candidate_indices") or {}),
            **((candidate_indices or {})),
        },
        "sample_size": None,
        "n_jobs": n_jobs,
    }

    # The scope is not rewritten here: `run_v2` owns scope validation so that
    # a resumed run can only proceed when the new scope merely narrows the
    # candidate selection, and so that the narrowing is recorded in the
    # manifest's own history.
    del manifest_path

    results = run_v2(
        ROOT,
        ROOT / "configs" / "classical_benchmark_v2.yaml",
        output_dir=directory,
        split_names=scope["splits"],
        model_names=scope["models"],
        representations=scope["representations"],
        max_candidates=scope["max_candidates"],
        candidate_indices=scope["candidate_indices"],
        sample_size=None,
        max_seconds=max_seconds,
        n_jobs=n_jobs,
    )
    manifest = results["manifest"]
    manifest["tier"] = tier_name
    manifest["tier_spec"] = spec
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    (directory / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "tier": tier_name,
        "status": manifest["status"],
        "output_dir": str(directory),
        "completed_candidate_folds": manifest.get("completed_candidate_folds"),
        "fold_completion_percentage": manifest.get("fold_completion_percentage"),
        "last_attempt_new_candidate_folds": manifest.get(
            "last_attempt_new_candidate_folds"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", action="append", dest="tiers")
    parser.add_argument("--split", action="append", dest="splits")
    parser.add_argument("--model", action="append", dest="models", choices=MODEL_NAMES)
    parser.add_argument("--representation", action="append", dest="representations")
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument(
        "--candidate-indices",
        action="append",
        metavar="MODEL=0,2,4",
        help=(
            "Explicit non-contiguous candidate selection for one model, e.g. "
            "--candidate-indices gradient_boosting=0,2,4. Overrides the tier's "
            "own selection for that model."
        ),
    )
    parser.add_argument("--max-seconds", type=int)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Threads given to the tree ensembles and LightGBM per fit.",
    )
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    tiers = args.tiers or list(TIERS)
    candidate_indices: dict[str, list[int]] = {}
    for item in args.candidate_indices or []:
        if "=" not in item:
            raise SystemExit(f"--candidate-indices needs MODEL=0,2,4, got {item!r}")
        model_name, raw = item.split("=", 1)
        try:
            candidate_indices[model_name.strip()] = [
                int(part) for part in raw.split(",") if part.strip()
            ]
        except ValueError as error:
            raise SystemExit(f"Could not parse --candidate-indices {item!r}") from error
    for tier_name in tiers:
        if tier_name not in TIERS:
            raise SystemExit(f"Unknown tier: {tier_name}")
        print(f"\n===== TIER {tier_name} =====", flush=True)
        started = time.perf_counter()
        outcome = run_tier(
            tier_name,
            max_seconds=args.max_seconds,
            max_candidates=args.max_candidates,
            splits=args.splits,
            models=args.models,
            representations=args.representations,
            output_dir=Path(args.output_dir) if args.output_dir else None,
            n_jobs=args.n_jobs,
            candidate_indices=candidate_indices or None,
        )
        outcome["wall_seconds"] = round(time.perf_counter() - started, 1)
        print(json.dumps(outcome, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
