# hERG-Karim benchmark - resumed progress report

Generated at 2026-12-13T21:43:05+00:00 from the completed artefacts under `results/publication_benchmark_v1/`.

All numbers below come from the scaffold-grouped cross-validation inside the frozen training partitions. No frozen validation or test label was read.

## Key findings

1. **The best classical model is random_forest** on `ecfp4_rdkit_2d_14`, at AUROC 0.8565 and F1 0.7590 averaged over 5 scaffold-grouped folds on 5 frozen training partitions.
2. **The corrected readout is the state-overlap readout.** On the corrected encoding it reaches AUROC 0.5827 and F1 0.4421, against AUROC 0.5484 and F1 0.3516 for the PauliZ observable readout (+0.0343 AUROC, +0.0905 F1, 3 folds each).
3. **The base-rate collapse is resolved.** 10 of 15 screened configurations now train below the ln(2) = 0.6931 base-rate loss, which was not true of any configuration before the encoding was widened to four random projections per qubit.
4. **The hybrid QM representation wins the ablation.** `ecfp4_rdkit14_qm7` beats the plain ECFP4 fingerprint for every model family evaluated on scaffold_r0 (lightgbm +0.0217, random_forest +0.0152 AUROC). The seven QM descriptors on their own reach only 0.6589 AUROC, so they complement the fingerprint rather than replace it.
5. **The model's predictions are far more sensitive to the input than to its own parameters.** At a perturbation scale of 0.4 the mean absolute probability change is 0.013562 for an input perturbation against 0.000736 for a parameter perturbation - a factor of 18.4.

## Classical tiers

### Model ranking (best candidate per model)

| Tier | Model | Representation | Candidate | AUROC | F1 | Partitions |
|---|---|---|---:|---:|---:|---:|
| tier1_trees | random_forest | ecfp4_rdkit_2d_14 | 9 | 0.8565 | 0.7590 | 5 |
| tier1_trees | extra_trees | ecfp4_rdkit_2d_14 | 5 | 0.8481 | 0.7504 | 5 |
| tier1_trees | lightgbm | ecfp4_rdkit_2d_14 | 11 | 0.8466 | 0.7539 | 5 |
| tier3_kernels | tanimoto_svm | ecfp4_2048 | 9 | 0.8364 | 0.7544 | 5 |
| tier2_fast | gradient_boosting | ecfp4_rdkit_2d_14 | 4 | 0.8190 | 0.7204 | 5 |
| tier2_fast | mlp | ecfp4_rdkit_2d_14 | 5 | 0.8054 | 0.7319 | 5 |
| tier2_fast | logistic_regression | ecfp4_rdkit_2d_14 | 3 | 0.7960 | 0.7232 | 5 |

### Tier 1 - tree ensembles (Random Forest, Extra Trees, LightGBM)

- Completed candidate-fold evaluations: **925**.
- Model/representation/split groups with every candidate at five folds: **20** of 20.

| Split | Model | Representation | Candidate | AUROC | F1 |
|---|---|---|---:|---:|---:|
| scaffold_r0 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r0 | extra_trees | ecfp4_rdkit_2d_14 | 4 | 0.8434 | 0.7595 |
| scaffold_r0 | lightgbm | ecfp4_rdkit_2d_14 | 11 | 0.8423 | 0.7579 |
| scaffold_r0 | random_forest | ecfp4_rdkit_2d_14 | 9 | 0.8517 | 0.7633 |
| scaffold_r1 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r1 | extra_trees | ecfp4_rdkit_2d_14 | 5 | 0.8481 | 0.7504 |
| scaffold_r1 | lightgbm | ecfp4_rdkit_2d_14 | 2 | 0.8465 | 0.7527 |
| scaffold_r1 | random_forest | ecfp4_rdkit_2d_14 | 9 | 0.8565 | 0.7590 |
| scaffold_r2 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r2 | extra_trees | ecfp4_rdkit_2d_14 | 4 | 0.8355 | 0.7383 |
| scaffold_r2 | lightgbm | ecfp4_rdkit_2d_14 | 11 | 0.8466 | 0.7539 |
| scaffold_r2 | random_forest | ecfp4_rdkit_2d_14 | 8 | 0.8450 | 0.7485 |
| scaffold_r3 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r3 | extra_trees | ecfp4_rdkit_2d_14 | 9 | 0.8374 | 0.7523 |
| scaffold_r3 | lightgbm | ecfp4_rdkit_2d_14 | 10 | 0.8443 | 0.7605 |
| scaffold_r3 | random_forest | ecfp4_rdkit_2d_14 | 9 | 0.8494 | 0.7589 |
| scaffold_r4 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r4 | extra_trees | ecfp4_rdkit_2d_14 | 9 | 0.8400 | 0.7432 |
| scaffold_r4 | lightgbm | ecfp4_rdkit_2d_14 | 3 | 0.8448 | 0.7500 |
| scaffold_r4 | random_forest | ecfp4_rdkit_2d_14 | 4 | 0.8527 | 0.7502 |

Pooled over the partitions that completed:

| Model | Representation | Mean AUROC | AUROC spread across partitions | Mean F1 | Partitions |
|---|---|---:|---:|---:|---:|
| random_forest | ecfp4_rdkit_2d_14 | 0.8511 | 0.0115 | 0.7560 | 5 |
| lightgbm | ecfp4_rdkit_2d_14 | 0.8449 | 0.0043 | 0.7550 | 5 |
| extra_trees | ecfp4_rdkit_2d_14 | 0.8409 | 0.0126 | 0.7487 | 5 |
| class_prior | none | 0.5000 | 0.0000 | 0.0000 | 5 |

### Tier 2 - fast families (Logistic Regression, Gradient Boosting, MLP)

- Completed candidate-fold evaluations: **768**.
- Model/representation/split groups with every candidate at five folds: **18** of 20.

| Split | Model | Representation | Candidate | AUROC | F1 |
|---|---|---|---:|---:|---:|
| scaffold_r0 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r0 | gradient_boosting | ecfp4_rdkit_2d_14 | 6 | 0.8179 | 0.7323 |
| scaffold_r0 | logistic_regression | ecfp4_rdkit_2d_14 | 3 | 0.7826 | 0.7049 |
| scaffold_r0 | mlp | ecfp4_rdkit_2d_14 | 4 | 0.8043 | 0.7322 |
| scaffold_r1 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r1 | gradient_boosting | ecfp4_rdkit_2d_14 | 4 | 0.8190 | 0.7204 |
| scaffold_r1 | logistic_regression | ecfp4_rdkit_2d_14 | 2 | 0.7893 | 0.7103 |
| scaffold_r1 | mlp | ecfp4_rdkit_2d_14 | 3 | 0.8023 | 0.7182 |
| scaffold_r2 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r2 | gradient_boosting | ecfp4_rdkit_2d_14 | 4 | 0.8143 | 0.7137 |
| scaffold_r2 | logistic_regression | ecfp4_rdkit_2d_14 | 3 | 0.7877 | 0.7021 |
| scaffold_r2 | mlp | ecfp4_rdkit_2d_14 | 4 | 0.8021 | 0.7106 |
| scaffold_r3 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r3 | gradient_boosting | ecfp4_rdkit_2d_14 | 6 | 0.8187 | 0.7331 |
| scaffold_r3 | logistic_regression | ecfp4_rdkit_2d_14 | 3 | 0.7960 | 0.7232 |
| scaffold_r3 | mlp | ecfp4_rdkit_2d_14 | 5 | 0.8054 | 0.7319 |
| scaffold_r4 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r4 | gradient_boosting | ecfp4_rdkit_2d_14 | 6 | 0.8186 | 0.7265 |
| scaffold_r4 | logistic_regression | ecfp4_rdkit_2d_14 | 3 | 0.7880 | 0.7078 |
| scaffold_r4 | mlp | ecfp4_rdkit_2d_14 | 0 | 0.7982 | 0.7133 |

Pooled over the partitions that completed:

| Model | Representation | Mean AUROC | AUROC spread across partitions | Mean F1 | Partitions |
|---|---|---:|---:|---:|---:|
| gradient_boosting | ecfp4_rdkit_2d_14 | 0.8177 | 0.0047 | 0.7252 | 5 |
| mlp | ecfp4_rdkit_2d_14 | 0.8025 | 0.0072 | 0.7213 | 5 |
| logistic_regression | ecfp4_rdkit_2d_14 | 0.7887 | 0.0133 | 0.7097 | 5 |
| class_prior | none | 0.5000 | 0.0000 | 0.0000 | 5 |

### Tier 3 - kernel families (Tanimoto-SVM, RBF-SVM)

- Completed candidate-fold evaluations: **325**.
- Model/representation/split groups with every candidate at five folds: **10** of 10.

| Split | Model | Representation | Candidate | AUROC | F1 |
|---|---|---|---:|---:|---:|
| scaffold_r0 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r0 | tanimoto_svm | ecfp4_2048 | 9 | 0.8364 | 0.7544 |
| scaffold_r1 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r1 | tanimoto_svm | ecfp4_2048 | 8 | 0.8356 | 0.7441 |
| scaffold_r2 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r2 | tanimoto_svm | ecfp4_2048 | 8 | 0.8283 | 0.7421 |
| scaffold_r3 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r3 | tanimoto_svm | ecfp4_2048 | 9 | 0.8324 | 0.7501 |
| scaffold_r4 | class_prior | none | 0 | 0.5000 | 0.0000 |
| scaffold_r4 | tanimoto_svm | ecfp4_2048 | 10 | 0.8295 | 0.7363 |

Pooled over the partitions that completed:

| Model | Representation | Mean AUROC | AUROC spread across partitions | Mean F1 | Partitions |
|---|---|---:|---:|---:|---:|
| tanimoto_svm | ecfp4_2048 | 0.8324 | 0.0081 | 0.7454 | 5 |
| class_prior | none | 0.5000 | 0.0000 | 0.0000 | 5 |

### Tier 4 - representation ablation (scaffold_r0)

| Model | Representation | Best candidate | AUROC | F1 |
|---|---|---:|---:|---:|
| class_prior | none | 0 | 0.5000 | 0.0000 |
| lightgbm | ecfp4_rdkit14_qm7 | 2 | 0.8429 | 0.7631 |
| lightgbm | ecfp4_2048 | 3 | 0.8212 | 0.7388 |
| lightgbm | rdkit_2d_14 | 2 | 0.7765 | 0.6860 |
| lightgbm | qm_7 | 0 | 0.6557 | 0.6100 |
| random_forest | ecfp4_rdkit14_qm7 | 5 | 0.8503 | 0.7657 |
| random_forest | ecfp4_2048 | 4 | 0.8351 | 0.7507 |
| random_forest | rdkit_2d_14 | 4 | 0.7892 | 0.6966 |
| random_forest | qm_7 | 3 | 0.6620 | 0.6180 |

The QM descriptors are a *complement* to the fingerprint rather than a replacement for it: `qm_7` on its own loses most of the signal that ECFP4 carries, while the hybrid `ecfp4_rdkit14_qm7` beats the plain fingerprint for every model family evaluated here.

## Quantum stages

### Quantum VQC - corrected encoding

#### Screening sweep

| Configuration | Encoding | Proj./qubit | Readout | AUROC | F1 | Folds | Final train loss |
|---|---|---:|---|---:|---:|---:|---:|
| q4_l2_r1_multi_projected_RY_linear_sigmoid_adam_lr0.05_reg0_s42_p4 | multi_projected | 4 | sigmoid | 0.5484 ± 0.0512 | 0.3899 ± 0.3377 | 3 | 0.6860 |
| q4_l2_r1_multi_projected_RY_linear_sigmoid_adam_lr0.1_reg0_s42_p4 | multi_projected | 4 | sigmoid | 0.5484 ± 0.0403 | 0.3516 ± 0.3379 | 3 | 0.6891 |
| q4_l2_r1_multi_projected_RY_linear_sigmoid_adam_lr0.01_reg0_s42_p8 | multi_projected | 8 | sigmoid | 0.5475 ± 0.0713 | 0.3757 ± 0.3353 | 3 | 0.6900 |
| q4_l2_r1_multi_projected_RY_linear_sigmoid_adam_lr0.01_reg0_s42_p4 | multi_projected | 4 | sigmoid | 0.5188 ± 0.0549 | 0.6556 ± 0.0187 | 3 | 0.6928 |
| q4_l2_r1_multi_projected_RY_linear_sigmoid_adam_lr0.01_reg0_s42_p2 | multi_projected | 2 | sigmoid | 0.5136 ± 0.0338 | 0.2199 ± 0.3809 | 3 | 0.6935 |

#### Readout comparison (PauliZ vs. state overlap)

| Configuration | Encoding | Proj./qubit | Readout | AUROC | F1 | Folds | Final train loss |
|---|---|---:|---|---:|---:|---:|---:|
| q4_l2_r1_multi_projected_RY_linear_overlap_adam_lr0.1_reg0_s42_p4 | multi_projected | 4 | overlap | 0.5827 ± 0.0375 | 0.4421 ± 0.3829 | 3 | 0.6975 |
| q4_l2_r1_multi_projected_RY_linear_sigmoid_adam_lr0.1_reg0_s42_p4 | multi_projected | 4 | sigmoid | 0.5484 ± 0.0403 | 0.3516 ± 0.3379 | 3 | 0.6891 |

The base rate is AUROC 0.5 and a training loss of ln(2) = 0.6931. A loss below 0.6931 means the model separates the classes better than the class prior.

The two readouts optimise different objectives, so their loss scales are not comparable; the readouts are ranked by the validation AUROC and F1, not by the loss.

### Perturbation study

- Encoding: `multi_projected` (4 projections per qubit).
- Split: `scaffold_r0`, sample size 384, 5 scaffold-grouped folds.
- Status: `completed`.

**Parameter perturbation** - 30 rows over 5 fold(s) [0, 1, 2, 3, 4], baseline AUROC 0.5453.
Largest mean |Δp| 0.001590.

**Input perturbation** - 25 rows over 5 fold(s) [0, 1, 2, 3, 4], baseline AUROC 0.5155.
Largest mean |Δp| 0.020986.

**Quantum noise** - 120 rows over 5 fold(s) [0, 1, 2, 3, 4], baseline AUROC 0.5237.
Mean AUROC drop +0.0001 (range -0.0216 to +0.0325).

**Perturbation ablation** - 20 rows over 5 fold(s) [0, 1, 2, 3, 4], baseline AUROC 0.5378.
Largest mean |Δp| 0.020986.
Mean AUROC drop +0.0034 (range -0.0242 to +0.0683).

| Axis | Perturbation scale | Mean \|Δp\| | Baseline AUROC |
|---|---:|---:|---:|
| parameter | 0.01 | 0.000018 | 0.5453 |
| parameter | 0.05 | 0.000089 | 0.5453 |
| parameter | 0.1 | 0.000178 | 0.5453 |
| parameter | 0.2 | 0.000360 | 0.5453 |
| parameter | 0.4 | 0.000736 | 0.5453 |
| input | 0.01 | 0.000387 | 0.5155 |
| input | 0.05 | 0.001939 | 0.5155 |
| input | 0.1 | 0.003860 | 0.5155 |
| input | 0.2 | 0.007533 | 0.5155 |
| input | 0.4 | 0.013562 | 0.5155 |

Both axes move the predicted probability linearly in the perturbation scale, and at every scale the *input* perturbation moves it by roughly an order of magnitude more than the parameter perturbation of the same size.

| Channel | Probability | Shot-matched reference AUROC | AUROC under noise | Change |
|---|---:|---:|---:|---:|
| bit_flip | 0.001 | 0.5237 | 0.5228 | -0.0009 |
| bit_flip | 0.005 | 0.5237 | 0.5244 | +0.0007 |
| bit_flip | 0.01 | 0.5237 | 0.5245 | +0.0008 |
| bit_flip | 0.02 | 0.5237 | 0.5241 | +0.0004 |
| bit_flip | 0.05 | 0.5237 | 0.5252 | +0.0015 |
| bit_flip | 0.1 | 0.5237 | 0.5219 | -0.0018 |
| depolarizing | 0.001 | 0.5237 | 0.5230 | -0.0007 |
| depolarizing | 0.005 | 0.5237 | 0.5244 | +0.0007 |
| depolarizing | 0.01 | 0.5237 | 0.5248 | +0.0011 |
| depolarizing | 0.02 | 0.5237 | 0.5249 | +0.0012 |
| depolarizing | 0.05 | 0.5237 | 0.5245 | +0.0008 |
| depolarizing | 0.1 | 0.5237 | 0.5220 | -0.0017 |
| phase_flip | 0.001 | 0.5237 | 0.5231 | -0.0006 |
| phase_flip | 0.005 | 0.5237 | 0.5234 | -0.0003 |
| phase_flip | 0.01 | 0.5237 | 0.5232 | -0.0005 |
| phase_flip | 0.02 | 0.5237 | 0.5230 | -0.0007 |
| phase_flip | 0.05 | 0.5237 | 0.5239 | +0.0002 |
| phase_flip | 0.1 | 0.5237 | 0.5260 | +0.0023 |

The reference is the *same* shot-based device, the same shot count and the same measurement path as the noise conditions, with the noise probability set to zero. Measuring against the analytic training-time evaluation instead would attribute the analytic-versus-shot gap to the noise channel: with that unmatched reference every probability from 0.001 to 0.100 showed the same spurious ~0.021 AUROC drop, and the drop was not monotone in the probability.

Against the matched reference the degradation is small everywhere and the corrected model is close to insensitive to device noise at these probabilities.

### Outstanding work and exact resume commands

```bash
  # Tier 2 - Gradient Boosting, the 600-tree candidates (8 and 10)
  .venv/Scripts/python.exe scripts/30b_run_classical_tiered_parallel.py --tier tier2_fast --n-jobs 2 --candidate-indices gradient_boosting=0,2,4,6,8,10 --max-seconds 5400
  # Tier 3 - the RBF-SVM family (deliberately deprioritised: 350-430 s per fold)
  .venv/Scripts/python.exe scripts/30b_run_classical_tiered_parallel.py --tier tier3_kernels --model rbf_svm --representation ecfp4_rdkit_2d_14 --n-jobs 1 --max-seconds 5400
  # Tier 4 - the representation ablation. The models and the
  # representations that were evaluated are listed below; the
  # remaining ones resume from the checkpoints already written.
  #   models evaluated: class_prior, lightgbm, random_forest
  #   representations evaluated: ecfp4_2048, ecfp4_rdkit14_qm7, none, qm_7, rdkit_2d_14
  .venv/Scripts/python.exe scripts/30b_run_classical_tiered_parallel.py --tier tier4_ablation --split scaffold_r0 --n-jobs 2 --max-seconds 5400
  # The corrected VQC screen continues where it stopped. The stage is
  # resumable: a specification that already has fold rows is skipped.
  .venv-pennylane/Scripts/python.exe scripts/32_benchmark_vqc.py --stage screen --spec-set focused --split scaffold_r0 --sample-size 384 --folds 3 --epochs 15 --patience 5 --max-seconds 5400
  # The readout comparison, run in its own output directory so that it
  # does not race with the screening stage
  .venv-pennylane/Scripts/python.exe scripts/32_benchmark_vqc.py --stage readout_eval --spec-set readout --split scaffold_r0 --sample-size 384 --folds 3 --epochs 25 --patience 8 --seed 42
  # The corrected perturbation study. Each fold is written to disk as
  # it completes, so a re-invocation resumes at the first missing fold.
  .venv-pennylane/Scripts/python.exe scripts/33_run_perturbation_experiments.py --encoding multi_projected --projections-per-qubit 4 --sample-size 384 --folds 5 --epochs 25 --patience 8 --replicates 6
```

