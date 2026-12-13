# Classical Benchmark Progress Report

Status: **in progress; no benchmark winner selected**

This report records the completed audit and the first bounded grouped-CV
timing pilot. It does not claim that the requested multi-model, multi-feature,
three-dataset benchmark has been completed.

## Completed work

- The dataset, feature, model, prediction, SMILES, novelty, and external-file
  inventory is documented in
  [dataset_feature_audit.md](./dataset_feature_audit.md).
- Thirty-five new hERG_Karim legacy-prediction copies were enriched with
  source-row SMILES. Their schemas, source and output hashes, identifiers, and
  labels were verified. These are copies of historical predictions, not new
  training results; the copies contain 76,062 rows. They are stored under
  `classical/legacy_reference/`.
- The grouped-CV extension is recorded in
  [../../paper/protocol.md](../../paper/protocol.md) and its frozen candidate
  grids are in [../../configs/classical_benchmark.yaml](../../configs/classical_benchmark.yaml).
- The latest full test suite passed: 88 passed, 2 skipped,
  exit code 0.
- `scripts/04_audit.py` passed again after the pilot. Frozen-data SHA-256
  values remain:

  | File | SHA-256 |
  |---|---|
  | `data/processed/herg_karim.csv` | `33D946DB181DE43FB37CB0C6F64864684587C035B68EF32338E6CE3D5FC1F32C` |
  | `data/splits/herg_karim_scaffold.json` | `9445819E21204DE914FAD5252A6A5DB8C6C0D83C17E29C455CBED6CE85335BA3` |
  | `data/splits/herg_karim_clusters.csv` | `2637E0097E8733D29534F490DA69BF0B3ABBC5E06B17C49B8D708C33251470C2` |
- Pilot software versions: Python 3.11.9, RDKit 2026.09.1, NumPy 2.4.6,
  pandas 3.1.0, scikit-learn 1.9.1, LightGBM 4.6.0.
- Current-RDKit structural feature stores were generated separately for
  `hERG_Karim` (10,824 rows), `hERG` (553 rows), and `DILI` (474 rows).
  Each contains chirality-aware ECFP4-2048, all 217 RDKit 2D descriptors, and
  167-bit MACCS; the secondary stores record 12 and 8 non-finite descriptor
  values, respectively, for training-fold imputation.
- Local external records were standardized with the project curation rules.
  Following the approved unique-parent policy, the retained cohorts contain
  43 Karim External Test-1 parents, 461 hERG-70 parents under either label
  definition, and 859 DILIrank 2.0 parents. Conflicting parent-label groups
  were excluded; no model has yet been evaluated externally.

## Timing pilot

The pilot used the verified `.venv-rdkit2026` environment and
`scaffold_r0/train` only. It sampled 1,024 training molecules, generated
current-environment ECFP4-2048 fingerprints (radius 2, chirality enabled),
and evaluated five stratified scaffold-grouped CV folds. No validation or test
rows, labels, or predictions were used. Learned scaling was kept inside the
fold-specific Logistic Regression pipeline. The fixed class-prior control was
also evaluated.

Results and provenance are under
`classical/timing_pilot/scaffold_r0_ecfp4_20261207T034425Z/`:

- Elapsed: 1,154.7 seconds (19 minutes 14.7 seconds) of the 1,200-second cap.
- Status: `time_budget_exhausted`; the script exited with code 2 to mark the
  intentionally incomplete run.
- Completed: 11 of 84 configured model candidates (all 11 were Logistic
  Regression); the twelfth Logistic Regression candidate had only one of five
  fold scores and is incomplete. The other six model families were not run.
- Recorded rows: 5 complete class-prior folds, 55 complete Logistic
  Regression folds, and 1 incomplete Logistic Regression fold.
- The class-prior mean grouped-CV AUROC was 0.500. Logistic Regression
  candidate scores in this 1,024-row timing sample are preliminary and are
  not a basis for selecting the final model or claiming benchmark performance.
- Two scikit-learn `ConvergenceWarning`s were emitted for Logistic Regression.
  The high-C/l1 candidates were particularly slow; the configured search needs
  runtime remediation before a full run.

The timing pilot is not a test evaluation and produced no final
molecule-level prediction files. Its partial scores do not lock settings for
the five-repeat benchmark.

## Active primary grouped-CV run

- The full hERG_Karim training-only grouped-CV selection is running under
  `classical/grouped_cv/herg_karim/`. As of 2026-12-07 05:21 UTC, 11 of 1,500
  model candidate configurations are complete (plus the class-prior control
  for `scaffold_r0`), currently fitting the twelfth Logistic
  Regression/ECFP4-2048 candidate. The first model/representation/split pair
  has accumulated about 56 minutes of estimator fit time. No validation or
  test rows or labels have been used for model selection.
- This observed rate suggests a multi-day primary run, although runtimes will
  vary substantially across model families and representations. The user
  reviewed the earlier rough estimate and explicitly chose to continue the
  approved run unchanged. Convergence warnings have appeared for some
  Logistic Regression folds; these will be reported and assessed before model
  locking.
- The bounded timing pilot above remains historical evidence only. It is not
  being used to change the approved candidate grid or terminate the current
  run.

## Remaining work

1. Complete primary hERG_Karim grouped CV, verify all candidate/fold counts,
   lock configurations and Platt calibration/thresholds on validation only,
   then evaluate frozen test partitions once.
2. Run the user-approved hERG and DILI secondary benchmarks on their frozen
   scaffold splits, followed by validation locking and test evaluation.
3. Run the approved xTB-only and structural+xTB exploratory tracks on the
   existing complete-case coverage only. No missing xTB values will be
   generated or imputed.
4. Evaluate frozen hERG and DILI models on the local external cohorts,
   including novelty and split-specific training-overlap removal. For
   hERG-70, use source-provided `pIC50 >= 5` labels primarily and `pIC50 > 5`
   as the approved sensitivity analysis. External duplicate parents are
   resolved using the policy recorded in `paper/protocol.md`.
5. The Arab et al. archive is not local and has not been downloaded. Zenodo
   record 8359714 is listed as CC-BY-4.0 (version 5), with a 739,019-byte
   archive; download approval is still required.
6. Produce reproducible plots, statistical summaries, external and consolidated
   reports, and the reference-suite manifest after the relevant predictions
   are complete.

No frozen processed data, split files, existing predictions, or existing
environments were changed. No package was installed and no external dataset
was downloaded.
