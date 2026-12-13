# QERE-hERG Phase 3: Expanded VQC Architecture Comparison

## Status and scope

- Dataset: `herg_karim`; frozen partition: `scaffold_r0`.
- Training IDs: 512; validation IDs: 869.
- The same frozen training and validation molecule IDs were used across models.
- Test rows and labels were not loaded; no test evaluation was run.
- Fixed primary probability threshold: 0.50.
- Primary selection criterion: AUROC. F1, macro-F1, precision, recall, MCC and AUPRC are secondary.
- Training-side group split was used for learning-rate selection, early stopping and architecture shortlisting. The 869-row validation labels were excluded from all selection decisions.
- Preliminary screen: 7 architectures × 3 learning rates × 3 seeds; 1 epoch per candidate.
- Finalist set: 8q_8d_2enc, 8q_8d_1enc; selected finalist models used training-side group early stopping (maximum 30 epochs) and were refit on all 512 training molecules for the selected epoch count.
- SPSA was run only on the shortlisted architectures and is a separate, bounded one-seed follow-up.
- Runtime: 1078.2 seconds (0.30 hours).
- No resampling, label balancing by data duplication, or molecule removal was performed.
- Best positive F1 was 0.7177; the 0.80 hypothesis was not reached. No quantum advantage is claimed.

## Corrected feature mapping

The former 4-qubit path discarded ANOVA 8D inputs by slicing to the first four values. In v3, `4q_8d_2seq` encodes features 0–3 on wires 0–3, applies trainable RX/RY/RZ rotations and a linear CNOT chain, then encodes features 4–7 on the same wires and applies a second trainable/entangling layer. The other six architectures use full-dimension embeddings on each specified pass. Numerical central-difference sensitivity checks passed for all input features in every architecture.

## Architecture comparison

Rows for the two finalists use their early-stopped full-cohort refits. Other architecture rows are the common one-epoch full-cohort screen, so their early-stage scores should not be read as converged-model estimates. Three-seed rows show sample SD for positive F1 and AUROC; other metrics are means. Single-fit classical and SPSA models show point estimates.

| Architecture | Positive F1 | Macro F1 | Precision | Recall | MCC | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4q_4d_1enc | 0.4132 ± 0.3579 | 0.4864 | 0.3920 | 0.4515 | 0.1088 | 0.6255 ± 0.0547 | 0.6164 |
| 4q_4d_2enc | 0.4351 ± 0.3622 | 0.4446 | 0.6161 | 0.5212 | 0.1096 | 0.5873 ± 0.1069 | 0.5831 |
| 4q_4d_3enc | 0.4361 ± 0.3152 | 0.4629 | 0.6524 | 0.4871 | 0.1119 | 0.5656 ± 0.1038 | 0.5807 |
| 4q_8d_2seq | 0.4279 ± 0.3590 | 0.4792 | 0.4797 | 0.4909 | 0.0858 | 0.5601 ± 0.0761 | 0.5488 |
| 8q_8d_3enc | 0.4246 ± 0.3217 | 0.4628 | 0.6203 | 0.4795 | 0.1020 | 0.5932 ± 0.0664 | 0.6135 |
| 8q_8d_1enc | 0.6056 ± 0.0640 | 0.5806 | 0.5936 | 0.6394 | 0.1905 | 0.5994 ± 0.0603 | 0.6095 |
| 8q_8d_2enc | 0.5877 ± 0.1071 | 0.5703 | 0.6088 | 0.6189 | 0.1889 | 0.6383 ± 0.0398 | 0.6276 |

## Classical controls and optimizer shortlist

Random Forest and LightGBM use the same 512 training IDs and 869 validation IDs with cached concatenated ECFP4/RDKit features. Their fixed configurations are documented in `config.yaml`; no model was selected by validation F1.

The earlier `expanded_v2` report lists a Random Forest benchmark of positive F1 0.7630 ± 0.0158 and AUROC 0.8500 ± 0.0103. That report notes differences in training size and evaluation procedure, so those figures are not directly comparable to this fixed validation control (F1 0.6935; AUROC 0.7755).

| Model | Positive F1 | Macro F1 | Precision | Recall | MCC | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| random_forest | 0.6935 | 0.7017 | 0.7235 | 0.6659 | 0.4057 | 0.7755 | 0.7896 |
| lightgbm | 0.7177 | 0.7158 | 0.7218 | 0.7136 | 0.4316 | 0.7880 | 0.7856 |
| 8q_8d_2enc | 0.6689 | 0.4540 | 0.5253 | 0.9205 | 0.1064 | 0.5207 | 0.5033 |
| 8q_8d_1enc | 0.3531 | 0.5108 | 0.6980 | 0.2364 | 0.1744 | 0.6461 | 0.6208 |

## Leakage-safe RF–QERE residual stack

The stacker was fitted to three-fold scaffold-grouped out-of-fold Random Forest and QERE probabilities from training molecules only. A fixed Ridge residual corrector predicts `y - p_RF` from the two out-of-fold model logits. OOF QERE fits are capped at 5 epochs for this bounded residual investigation. Validation was used only for final reporting.

| Model | Positive F1 | Macro F1 | Precision | Recall | MCC | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| random_forest | 0.6935 | 0.7017 | 0.7235 | 0.6659 | 0.4057 | 0.7755 | 0.7896 |
| rf_qere_oof_residual_stack | 0.6813 | 0.6835 | 0.6950 | 0.6682 | 0.3676 | 0.7496 | 0.7475 |

The residual stack did not improve the Random Forest control on this validation set: positive F1 fell from 0.6935 to 0.6813 and AUROC from 0.7755 to 0.7496. It is not a candidate improvement under the AUROC-primary protocol.

## Training-side learning-rate evidence

Each architecture's selected Adam rate is based on the mean internal scaffold-holdout AUROC across seeds, with internal holdout loss and then lower learning rate as tie-breakers. Full values are in `metrics/adam_preliminary_screen.csv` and `metrics/adam_learning_rate_selection.csv`.

| Architecture | Selected LR | Training-side holdout AUROC |
|---|---:|---:|
| 4q_4d_1enc | 0.05 | 0.6090 |
| 4q_4d_2enc | 0.01 | 0.6406 |
| 4q_4d_3enc | 0.01 | 0.6291 |
| 4q_8d_2seq | 0.025 | 0.6639 |
| 8q_8d_1enc | 0.025 | 0.6875 |
| 8q_8d_2enc | 0.01 | 0.6968 |
| 8q_8d_3enc | 0.01 | 0.6388 |

## Reproducibility and interpretation

- PennyLane is pinned and checked at 0.45.1. NumPy, PennyLane and RDKit were not upgraded.
- Inputs are the pre-existing cached molecular feature archive and frozen scaffold split. Projection selection/scaling are fitted on training-only rows.
- Per-epoch Adam checkpoints, screen/finalist model checkpoints, SPSA checkpoints and OOF stack checkpoints are retained under `checkpoints/`; rerunning the script resumes completed and interrupted configuration/seed runs.
- Epoch-level training and training-side holdout loss/AUROC are consolidated in `metrics/training_history.csv`.
- Validation predictions preserve `mol_id`, `y_true`, and `p_pred`. No validation threshold was optimized.
- This is a bounded exploratory validation comparison, not the pre-registered five-repeat test estimate. The validation partition was used in earlier QERE experiments, so these results are not an untouched confirmatory estimate.
- Positive F1 ≥ 0.80 was a hypothesis, not a guaranteed outcome. A null or negative quantum contribution is valid; no quantum advantage is claimed.
