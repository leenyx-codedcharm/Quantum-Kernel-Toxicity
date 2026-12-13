# Grouped-CV F1 Benchmark Report

Status: **completed reduced-scope replay**

## Protocol and scope

- Refit each selected existing candidate on its original fold training molecules only; validation predictions are out-of-fold predictions within each scaffold split's training partition.
- The fixed threshold is 0.5 (`p_pred >= 0.5` predicts class 1).
- AUROC from the replay is checked against the saved CV fold AUROCs and the first selected candidate's five-fold mean before proceeding.
- Selection was restricted to the best already-completed candidate per split/model/representation using the existing mean CV AUROC. No tuning or new model selection was run.
- The class-prior control is included. No validation-partition or test labels were loaded; no validation lock or test evaluation was run.
- Fold means and sample SDs are descriptive across the five grouped folds.

SVM decision margins are passed through `expit` to obtain bounded monotonic scores. They are not calibrated probabilities; the 0.5 threshold corresponds to a zero decision margin.

## Results

| Split | Model | Representation | Candidate | F1 mean +/- SD | Macro-F1 mean +/- SD | Accuracy mean +/- SD | AUROC mean +/- SD | AUPRC mean +/- SD |
|---|---|---|---:|---:|---:|---:|---:|---:|
| scaffold_r0 | class_prior | none | 0 | 0.0000 +/- 0.0000 | 0.3353 +/- 0.0001 | 0.5044 +/- 0.0002 | 0.5000 +/- 0.0000 | 0.4956 +/- 0.0002 |
| scaffold_r0 | logistic_regression | ecfp4_2048 | 3 | 0.7005 +/- 0.0152 | 0.7031 +/- 0.0123 | 0.7032 +/- 0.0122 | 0.7674 +/- 0.0101 | 0.7614 +/- 0.0114 |
| scaffold_r0 | logistic_regression | rdkit_2d | 0 | 0.6976 +/- 0.0258 | 0.7029 +/- 0.0187 | 0.7033 +/- 0.0185 | 0.7772 +/- 0.0202 | 0.7677 +/- 0.0237 |

QERE-hERG PHASE 3: VQC DATA RE-UPLOADING AND ARCHITECTURE OPTIMISATION

Our current results:
- Classical Random Forest positive F1: 0.7630.
- QERE 256-molecule smoke F1: 0.6825.
- QERE 512-molecule best VQC F1: 0.6643.

Our target is positive F1 >= 0.80, but this is a hypothesis, not a guaranteed result.

Preserve all existing experiments and checkpoints.

Create a separate experiment directory:
experiments/qere_herg/expanded_v3/

CRITICAL FIX:
The previous four-qubit implementation did not fully utilise the eight-dimensional input. Correct the feature-to-wire mapping before training.

Implement genuine sequential data re-uploading:
- Encode the first four features.
- Apply trainable rotations and entanglement.
- Encode the remaining four features.
- Apply another trainable layer.
- Ensure every input feature affects the circuit.
- Verify feature sensitivity numerically.

Compare:
1. Four qubits, ANOVA 4D, one encoding.
2. Four qubits, ANOVA 4D, two encodings.
3. Four qubits, ANOVA 4D, three encodings.
4. Four qubits, ANOVA 8D, two sequential encodings.
5. Eight qubits, ANOVA 8D, one encoding.
6. Eight qubits, ANOVA 8D, two encodings.
7. Eight qubits, ANOVA 8D, three encodings.

Use:
- PennyLane 0.45.1.
- Existing cached molecular features.
- Frozen scaffold_r0 data.
- 512 training molecules initially.
- Identical 869 validation molecules.
- Three independent seeds.

Optimisation:
- Adam learning rates 0.01, 0.025 and 0.05 in a bounded preliminary experiment.
- SPSA only for shortlisted configurations.
- Up to 30 epochs.
- Proper training-side early stopping.
- Record training loss and convergence.

Compare with:
- Random Forest.
- LightGBM.
Use identical training and validation molecule IDs.

Metrics:
Positive F1, Macro F1, precision, recall, MCC, AUROC and AUPRC.

Use 0.50 as the fixed primary threshold. Any additional threshold optimisation must use properly separated training-side predictions.

Important:
- Do not access test labels.
- Do not tune on the same validation data used for unbiased reporting.
- Preserve the existing AUROC-primary protocol.
- No artificial label balancing or removal of difficult molecules.
- Save checkpoints after every configuration and seed.
- Support automatic resume.
- Estimate runtime before execution.
- Do not upgrade NumPy, PennyLane or RDKit.
- Do not commit or push.

After architecture selection, investigate whether leakage-safe classical-quantum residual stacking improves the classical Random Forest baseline.

Execute the bounded experiment and produce a full comparison report. Do not stop after creating scripts.## Incomplete candidates and limitations

- Completed CV trial rows: 14.
- Selected candidate rows replayed: 3.
- Other complete candidates omitted by reduced scope: 11.
- Incomplete candidate trial rows: 0 (listed in `incomplete_candidates.csv`).
- Model/representation/split combinations with no completed trial are not represented in the metric table.
- This is not a full candidate-level result set and cannot be used to claim that unreported configurations underperform.

## Integrity

- First-candidate five-fold AUROC replay: passed.
- Original CV inputs unchanged during replay: True.
- Fold assignment, training molecule IDs, and labels were verified against the frozen processed-row positions.
- No test-set labels or rows were accessed.

See `f1_run_manifest.json` for checksums, package versions, and the exact selected configuration list.
