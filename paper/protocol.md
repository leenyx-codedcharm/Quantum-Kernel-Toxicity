# Pre-registered protocol (commit BEFORE any test-set run)
- Primary dataset: `herg_karim`, evaluated on the five frozen repeated scaffold splits.
- Primary metric: AUROC. The primary comparison is the best quantum model versus the best classical model in the matched-input track, with models selected using training/validation data only.
- Novelty bins are fixed in `configs/data.yaml`: familiar [0.0, 0.4], intermediate (0.4, 0.6], and novel (0.6, 1.0].
- The test set is held out from every modeling choice. Hyperparameters are tuned with scaffold-grouped cross-validation on training data; calibration and the decision threshold are selected on validation data only.
- Scaling, imputation, PCA, and other learned transforms are fit on training molecules only.
- Every model family must receive the same tuning budget. The numeric budget and the null hypothesis/minimum meaningful gain have not yet been specified; declare them before running or examining test results.
- Classical hERG_Karim baselines use the already-frozen five `scaffold_r0`–`scaffold_r4` splits and the committed ECFP4/descriptor features. LightGBM and Random Forest each receive four validation-AUROC candidates per representation (descriptors, ECFP4, and concatenated features); Tanimoto-SVM receives 12 candidates (six C values crossed with unweighted/balanced class weights). Thus each model family receives 12 candidate configurations per repeat. Select hyperparameters by validation AUROC; select the classification threshold by validation balanced accuracy. SVM probabilities use a stratified five-fold out-of-fold margin calibration fit on training data only. No test values are used during selection or threshold choice.
- Report the mean, sample standard deviation, and descriptive 95% Student-t interval across the five repeated scaffold splits for each test metric. Because these repeats share molecules and are not independent samples, these intervals are descriptive and do not establish statistical superiority.
- Report the number of examples and positive rate for each evaluation group. For secondary `herg` and `dili` datasets, pool the five repeats and report intervals.

No performance results are asserted here. A result without a quantum gain is valid; do not claim quantum advantage.

## 2026-11-18 fidelity-kernel pilot protocol (locked before pilot test evaluation)
- This is a small, single-repeat pilot on `herg_karim/scaffold_r0`, not a replacement for the five-repeat classical benchmark. It uses 64 training, 128 validation, and 128 test molecules sampled without replacement from their corresponding frozen partitions. The base sampling seed is `20261118`; the train, validation, and test samplers use `seed`, `seed + 1`, and `seed + 2`, respectively. Sampling is independent of test labels.
- The fidelity model input is the concatenation of the frozen ECFP4-2048 bits and all 14 frozen RDKit descriptors. A `StandardScaler` and four-component PCA (`svd_solver="full"`) are fitted only to the 64 sampled training molecules. Validation and test molecules are transformed using those training-fitted parameters. No feature selection is used.
- The quantum feature map is Qiskit's four-qubit `ZZFeatureMap`, with one repetition and linear entanglement. `FidelityStatevectorKernel` runs exact statevector simulation (`shots=None`, PSD enforcement enabled); no hardware or shot-based sampling is used.
- The matched-molecule classical control is an RBF-free precomputed Tanimoto-SVM on ECFP4-2048. Both SVMs receive the same 12 validation candidates: `C` in `[0.01, 0.1, 1, 10, 100, 1000]` crossed with unweighted and balanced class weights. Select each model by validation AUROC; ties follow candidate order. Select each classification threshold on validation by balanced accuracy, breaking ties by proximity to 0.5 and then the lower threshold.
- SVM probability estimates are enabled with a fixed random state and are fitted using training molecules only. The selected parameters and validation thresholds are written to `locked_configuration.json` before any test kernel is constructed or test labels are loaded. The separate evaluation phase refuses to run without this lock.
- Test metrics are descriptive for this 128-molecule pilot holdout only. Report AUROC, AUPRC, positive F1, macro-F1, balanced accuracy, MCC, Brier score, and log loss, together with kernel construction, final training, and test prediction runtimes. Also retain validation selection evidence, per-partition kernel matrices, predictions, PCA/scaler parameters, circuit serialization, model checkpoints, input checksums, and runtime package versions. The single pilot result has no across-repeat uncertainty interval and cannot establish superiority or quantum advantage.
- The fidelity pilot and its Tanimoto control are stored under `results/quantum_fidelity/`; neither may overwrite prior classical or pilot outputs.

## 2026-11-05 post-evaluation reporting addendum
- After the classical baseline test predictions were produced, extended descriptive reporting was requested for positive-class F1, macro-F1, weighted F1, precision, and recall, in addition to the existing metrics. These are supplementary post-evaluation metrics, not newly preregistered primary endpoints, and do not alter model selection or the primary AUROC comparison.
- All thresholded metrics use each split's already-saved threshold selected on validation by balanced accuracy. AUROC, AUPRC, Brier score, and log loss use the saved class-1 probabilities. Figures and tables are derived from existing molecule-level predictions; no model is retrained and test results are not used to select models, parameters, or thresholds.
- The pilot holdout was sampled only from the frozen `scaffold_r0` training partition. Its scores and figures must remain explicitly labeled as pilot holdout results, not independent test performance.
- Report mean, sample standard deviation, and descriptive two-sided 95% Student-t intervals across the five repeated scaffold splits. For a single pilot holdout, the standard deviation and interval are undefined. Repeats share molecules, so intervals are descriptive and not tests of superiority.
- Dataset distribution and sampled ECFP4 similarity plots are descriptive. Frozen test novelty values may be joined to full-run prediction rows for future analysis, but this addendum does not perform SHAP, calibration, conformal, or novelty-versus-performance analyses. Test labels must not be used to fit calibration or conformal procedures.

## 2026-11-18 trainable fidelity-kernel protocol (locked before test evaluation)
- The first trainable pilot reuses the exact 64/128/128 molecule IDs and train-fitted
  scaling/PCA parameters from `fidelity_statevector_pilot_r0_final`.
- The four-qubit feature map combines the existing linear-entangled `ZZFeatureMap`
  with four trainable `RY` rotations. Training parameters are optimized with SLSQP
  using `SVCLoss` on training molecules only.
- Validation molecules are used only to select the C value and unweighted/balanced
  class weight. The validation threshold maximizes balanced accuracy. Test data
  remains untouched until these choices are locked.

## 2026-11-19 QM-QRC structural pilot (exploratory; not preregistered)

The first QM-QRC pilot was executed before this methods record was added. Its
sampled test labels and aggregate metrics have therefore been observed; treat all
results as exploratory, do not use them to select future configurations, and do
not describe this pilot as confirmatory evidence. This note records what was
actually run and does not retroactively preregister it.

- Dataset and sample: `herg_karim/scaffold_r0`, using the exact 64/128/128
  molecule IDs from the existing fidelity pilot lock. The sample is a subset
  of the frozen partitions, not a new independent test set.
- Structural input: concatenated ECFP4-2048 and the 14 committed RDKit
  descriptors, transformed by the saved StandardScaler/PCA fitted on the same
  64 training molecules; PCA output dimension is four. No QM descriptors were
  used.
- Quantum reservoir: exact four-qubit statevector simulation. At every step,
  encode each input component `x_i` with `RY(pi*tanh(x_i))` and
  `RZ(pi/2*tanh(x_i))`, apply fixed per-qubit `RX`, `RY`, `RZ` angles sampled
  uniformly from `[-pi, pi]` with seed `20261119`, then apply the linear CNOT
  chain `q0->q1->q2->q3`. Re-upload the same input at each of 2, 4, or 6
  steps; shorter depths use prefixes of the same seeded angle table. The
  reservoir is not optimized. After each step, record all single-qubit X, Y,
  Z expectations and adjacent ZZ correlations (15 features per step).
- Classical reservoir control: fixed tanh recurrent states with width 15,
  input weights drawn from a zero-mean normal with standard deviation
  `1/sqrt(input_dimension)`, recurrent weights with standard deviation
  `0.5/sqrt(width)`, and uniform `[-pi, pi]` bias; seed `20261119`. Each
  recurrent state is retained to match the quantum feature dimension at each
  depth.
- Readouts: Ridge classifier, logistic regression, RBF-SVM, and linear SVM.
  Search regularization values `[0.01, 0.1, 1, 10, 100]`; Ridge uses
  `alpha=1/C`. Select the readout and regularization by validation AUROC and
  select its threshold by validation balanced accuracy. Sigmoid probability
  calibration for margin-based classifiers uses five folds of training data
  only. The selected estimator is fit on training molecules only.
- The six reservoir/depth configurations are reported separately as a
  descriptive ablation. The test metrics are not a five-repeat estimate and
  the sampled holdout must not be reused to select models or tune procedures.

## 2026-11-19 GFN2-xTB descriptor feasibility pilot (training-only)

- This is a computational feasibility pilot, not a model comparison. It uses
  32 molecule IDs sampled without replacement from the frozen
  `herg_karim/scaffold_r0` training positions using seed `20261120`; selected
  row indices are sorted before descriptor generation. No labels are loaded,
  and no validation or test structures or labels are read.
- The exact isomeric SMILES in the frozen curated dataset are used as supplied.
  The existing curation pipeline already normalizes structures, chooses the
  largest fragment, and uncharges them. This pilot applies no additional
  protonation, tautomer, fragment, or stereochemistry transformations. The
  formal charge in each curated SMILES is passed explicitly to xTB.
- Add explicit hydrogens with RDKit for geometry generation and calculation.
  Generate exactly one deterministic conformer using ETKDGv3; derive the
  conformer seed from the fixed base seed, molecule ID, and SMILES checksum.
  Optimize that conformer with GFN2-xTB `--opt normal`; no conformer search or
  test-set geometry selection is performed. Calculations run single-threaded.
- Record HOMO and LUMO energies, the HOMO-LUMO gap, total energy, molecular
  dipole, and GFN2-xTB static polarizability. Retain total energy in Hartree,
  also report it per heavy atom, and retain heavy-atom count so size
  information is not discarded. Save optimized geometries, raw xTB logs,
  failures, exact molecule IDs, input structure checksums, software versions,
  executable/parameter checksums, and calculation runtimes.
- Successful calculations are cached using molecule ID, exact SMILES
  checksum, RDKit version, xTB executable and GFN2 parameter checksums, seed,
  geometry method, and optimization level. Failed calculations are logged and
  cause a non-zero script exit; they are not replaced with default values.
- Outputs are isolated under
  `results/quantum_benchmarks/herg_karim/qm_qrc/qm_descriptor_pilot_32/`.
  This pilot does not tune any feature or model choice and does not authorize
  QM-QRC test evaluation. Its cost and failure rate must be reviewed before
  planning a larger descriptor run.

## QM-QRC feature-fusion design (pre-evaluation)

- Compare the structural representation (ECFP4 plus the 14 RDKit descriptors),
  that representation augmented with QM descriptors, and RDKit descriptors
  augmented with QM descriptors. The selected QM input columns are
  `total_energy_hartree_per_heavy_atom`, `homo_ev`, `lumo_ev`,
  `homo_lumo_gap_ev`, `molecular_dipole_debye`,
  `molecular_polarizability_au`, and `heavy_atom_count`. The normalized energy
  and explicit heavy-atom count retain size information without using the
  unnormalized total energy as a model input.
- For each representation, fit `StandardScaler` and full-SVD PCA using
  training features only; compare four- and eight-component outputs. Validation
  and test features may only be transformed with those saved training
  parameters. This preprocessing uses no labels.
- QM rows must match requested molecule IDs and exact structure checksums in
  row order. Missing descriptors, mismatched identities, or non-finite values
  are errors, not imputed values. Existing pilot QM rows cover only 32 training
  molecules and are insufficient for validation/test model evaluation.
- The supervised feature-selection representation is deferred until its
  selection algorithm and training-only selection procedure are specified.
  The eight-component PCA output is supported by preprocessing, but no
  eight-dimensional circuit encoding is authorized by this design; the
  existing four-input reservoir remains unchanged until that mapping is
  specified. No QM-QRC training or test evaluation is performed in this phase.

## QM-QRC descriptor coverage plan (before expanded calculations)

- Cover all five frozen scaffold splits. For each split, draw one seeded
  permutation of training row positions (`20261119 + split index`) and use
  nested prefixes of 64, 128, 256, 512, and 1,024 molecules. Sort each chosen
  set only for row-aligned descriptor generation. Validation and test positions
  remain the complete frozen partitions for each split.
- Calculate descriptors once per unique molecule in the union of those maximum
  training subsets and all validation/test partitions. The coverage plan records
  exact IDs and partition memberships. The generator requests only the curated
  `smiles` column; it does not load labels or compute metrics.
- The read-only coverage plan contains 9,780 unique molecules; 28 overlap the
  already-cached 32-molecule training pilot. At the pilot's observed mean of
  3.50 seconds per xTB calculation, the remaining 9,752 calculations are
  estimated at about 9.5 serial hours. Actual runtime may differ.
- Geometry generation remains the previously recorded one-conformer ETKDGv3
  and GFN2-xTB `--opt normal` workflow with geometry seed 20261120. Outputs
  are isolated under
  `results/quantum_benchmarks/herg_karim/qm_qrc/qm_descriptor_coverage_5splits_1024/`.
  This is feature generation only; no model training, validation-based choice,
  test-label access, or benchmark evaluation is performed by this stage.

## 2026-12-07 expanded classical benchmark addendum

- This addendum applies to the new `results/paper_replication/classical/`
  benchmark only. It does not retroactively alter historical validation-selected
  baselines or their already-observed test results.
- Hyperparameter selection uses five-fold `StratifiedGroupKFold` on the
  training partition of each frozen scaffold repeat. Scaffold groups remain
  indivisible. A training molecule with a missing scaffold receives a
  molecule-specific group ID; missing scaffolds are not collapsed into one
  artificial group.
- Each model family receives exactly 12 candidate configurations per
  representation and split. Candidate values and deterministic Cartesian
  ordering are defined in `configs/classical_benchmark.yaml`; ties in mean
  training-CV AUROC use the earliest configured candidate. The fixed class
  prior is a non-tuned control.
- The primary full-coverage representations are ECFP4-2048 (radius 2,
  chirality enabled), full RDKit 2D descriptors, 167-bit MACCS, and ECFP4
  concatenated with RDKit 2D descriptors. All learned preprocessing is fitted
  inside each CV training fold. Validation molecules are reserved for
  probability calibration and decision-threshold selection after CV settings
  are locked. Test data is reserved for final evaluation and cannot influence
  representation, model, parameter, calibration, or threshold choices.
- Fit a Platt sigmoid calibrator on validation-only labels and predictions
  after grouped-CV parameters are fixed. For models with native probabilities,
  fit the sigmoid to clipped validation logits; for SVMs, use validation
  decision margins. Select the classification threshold on those calibrated
  validation probabilities by balanced accuracy, breaking ties by proximity
  to 0.5 and then the lower threshold. The fixed class-prior control remains
  uncalibrated with threshold 0.5. No calibration or threshold procedure may
  use test labels. The Platt logistic calibrator uses fixed `C=1.0`.
- The initial timing pilot is limited to 1,024 randomly selected rows from
  `scaffold_r0/train`, ECFP4 only, the seven configured model families plus
  the class-prior control, and a maximum 1,200-second wall-clock budget. It
  performs no validation or test evaluation. A partial pilot is a timing
  result only and cannot select a benchmark winner.
- Existing xTB descriptors cover only part of the planned molecules. They are
  excluded from the primary full-coverage model ranking and may be assessed
  only as a separate coverage-limited exploratory track; no missing xTB values
  will be generated or imputed without separate approval.

## 2026-12-07 hERG-70 external-label addendum

- For hERG-70 external evaluation, retain the dataset's supplied binary labels
  as the primary endpoint. The supplied labels correspond to pIC50 >= 5.
- Report a sensitivity analysis using pIC50 > 5, which changes the treatment
  of the 35 records at exactly pIC50 = 5. This alternative label rule does not
  alter model fitting, calibration, thresholds, or other model choices.
- Evaluate the already-frozen models without retuning under both label rules.
  Report results before and after removing molecules whose first InChIKey
  block overlaps the relevant training set.

## 2026-12-07 secondary and xTB benchmark addendum

- Run the same 12-candidate, five-fold training-only grouped-CV design on the
  five frozen repeats for the secondary `herg` and `dili` datasets. Keep their
  results secondary and descriptive; report sample and class counts and avoid
  stable novelty claims where class support is inadequate.
- For the coverage-limited xTB exploratory track, use only the existing
  successful xTB feature rows. Within each frozen split, restrict training,
  validation, and test to molecule IDs with complete xTB features; do not
  generate or impute missing xTB values. Use the existing seven selected QM
  columns: total energy per heavy atom, HOMO, LUMO, HOMO-LUMO gap, molecular
  dipole, molecular polarizability, and heavy-atom count. Compare these
  xTB-only inputs with ECFP4 + RDKit 2D descriptors + the same seven QM
  columns. The Tanimoto-SVM is not applicable to these continuous inputs.
  Run each applicable model with the same configured candidate budget and
  training-only preprocessing. Apply calibration and threshold selection on
  the coverage-matched validation rows only. Report coverage and the
  restricted cohort explicitly; do not rank these results directly against
  full-coverage structural models as if they used the same training cohort.

## 2026-12-07 external duplicate-handling addendum

- For external evaluation, group source records by first InChIKey block.
  Retain the first source row in file order when every record in a parent
  group has the same evaluation label. Exclude the entire parent group when
  labels conflict. Apply this rule separately to each hERG-70 label definition.
- Report source-row counts, duplicate groups, and conflicting groups before
  filtering. Calculate external metrics on the resulting unique-parent cohort
  before and after removing parent keys found in the corresponding split's
  training molecules. Do not retune models on external data.

## 2026-12-07 grouped-CV F1 reporting addendum

- Candidate-level F1 summaries are a separate descriptive analysis and do not
  change the registered AUROC-based model-selection procedure.
- Recreate the same five stratified scaffold-grouped folds using training
  partition labels only. Save out-of-fold predictions for every completed
  candidate and the class-prior control, along with processed row positions,
  molecule IDs, fold assignments, and true validation labels. Test partitions
  and labels are not accessed.
- Use a fixed threshold of 0.5 for this report, predicting class 1 when
  `p_pred >= 0.5`. Report precision, recall, positive-class F1, macro-F1,
  balanced accuracy, and MCC per fold and as the mean and sample standard
  deviation over folds. Candidate-level OOF metrics are descriptive and are
  not used to select models or alter the validation calibration/threshold
  procedure for final test evaluation.
- Native probability estimators provide class-1 probabilities. For RBF and
  Tanimoto SVMs, apply the monotonic logistic sigmoid to decision margins to
  create bounded scores; these are not separately calibrated probabilities.
