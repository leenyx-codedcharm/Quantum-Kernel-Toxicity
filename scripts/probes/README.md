# Diagnostic probe scripts

These are the **one-off diagnostic scripts** written while hunting down specific
defects and tuning specific choices. They are not part of any production
pipeline and none of them is referenced by a test, a manifest, a result file
or another script.

They are kept in the repository because they are the **audit trail for the
project's main scientific findings**. Several of the headline results in
`docs/quantum_methods.md` and `docs/limitations.md` were only established
because one of these probes was run; deleting them would remove the evidence
for how the defects were found.

All files keep their original `_tmp_` name prefix so that their provisional
status stays visible. They are runnable directly from the repository root, for
example:

```powershell
.\.venv\Scripts\python.exe scripts\probes\_tmp_vqc_multiprojection_probe.py
```

Some require the quantum environment (`.venv-pennylane`) or an xTB build; see
`docs/reproducibility.md`.

---

## Quantum model defects

| Script | Question it answered | Finding |
|---|---|---|
| `_tmp_vqc_diagnose.py` | Why does the VQC training loss stay pinned at ln(2)? | The circuit parameters received no usable gradient. The feature computation sat outside the differentiated closure, so the variational parameters were never updated. Moving feature computation inside the objective raised the measured gradient norm from 0.0 to roughly 0.013–0.030. |
| `_tmp_vqc_multiprojection_probe.py` | Can the base-rate collapse be fixed by changing the encoding? | Yes. A single random projection per qubit destroys molecular identity; **four** projections per qubit raise the logit standard deviation by roughly 18×, drop the training loss below ln(2) and lift AUROC to about 0.634. This is the `multi_projected` encoding now in `qktox.pennylane_vqc`. |
| `_tmp_vqc_encoding_fix_probe.py` | Is amplitude encoding of a random projection a viable fix? | It restores Tanimoto-level AUROC in the kernel path and was the first step towards the multi-projection fix. |
| `_tmp_vqc_learn_test.py` | Can the VQC learn at all on a small cohort? | Confirmed that the collapse was an encoding/gradient problem, not a capacity problem. |
| `_tmp_vqc_encode_test.py` | Does a different encoding let the VQC learn? | Compared the summation and projected encodings side by side. |
| `_tmp_encoding_structure.py` | Does the encoding preserve molecular similarity structure? | No. The summation encoding collapses 2 048 fingerprint bits into a handful of rotation angles, so only *how many* bits are set survives, not *which* bits. |
| `_tmp_feature_sensitivity.py` | Which features actually influence the circuit? | Every intended feature reaches the circuit under `multi_projected`; under the defective encoding the features were collapsed. |

## Readout mechanism

| Script | Question it answered | Finding |
|---|---|---|
| `_tmp_overlap_readout_test.py` | Does the overlap readout preserve similarity structure? | Yes. The squared fidelity correlates with Tanimoto at **+0.828** (top-50 overlap 42/50), whereas the centred cosine similarity of the PauliZ observable vector correlates at **−0.006** (top-50 overlap 0/50). |
| `_tmp_overlap_mechanism.py` | Where exactly does that correlation come from? | Isolated the overlap feature construction and the reference-state selection from the circuit itself. |
| `_tmp_state_vs_observable.py` | State-vector fidelity or observable-vector similarity? | The state vector carries the similarity structure; the PauliZ expectation values destroy it. |
| `_tmp_vqc_readout_compare.py` | Which readout gives better predictions end to end? | On the original fixed-0.5 decision rule the overlap readout won (AUROC 0.5827 against 0.5484). After the threshold was locked on training-side out-of-fold predictions and the head was refit, **the ranking reversed** and the PauliZ sigmoid readout won. The earlier ranking was partly an artefact of the decision rule. |

## Decision rule and thresholds

| Script | Question it answered | Finding |
|---|---|---|
| `_tmp_f1_threshold_probe.py` | Is a fixed 0.50 threshold costing F1? | Yes, materially. The model's probabilities are compressed toward the base rate, so a fixed 0.5 threshold discards positives that the ranking does place above the positives it keeps. Locking the threshold on training-side out-of-fold predictions gains about +0.038 positive F1 on average. |

## Classical model tuning

| Script | Question it answered | Finding |
|---|---|---|
| `_tmp_liblinear_tol_probe.py` | Does the liblinear L1 tolerance matter? | Yes, in the opposite direction to expectation: `tol=1e-2` is 13–27× faster **and** gives a better AUROC than the default `1e-4`. The tight tolerance over-converges. |
| `_tmp_lr_solver_probe.py` | Which logistic-regression solver should be used? | Compared the available solvers on one frozen fold; the result fed into the classical benchmark configuration. |
| `_tmp_cost_estimate.py` | How much wall-clock is left in the running classical tiers? | Used to decide whether to continue or stop the tiered benchmark. |
| `_tmp_status_audit.py` | Which checkpoints exist per tier/worker/model/candidate? | One-off inventory that identified which tier groups were complete and which were partial. |

## Device performance

| Script | Question it answered | Finding |
|---|---|---|
| `_tmp_device_speed.py` | Is `lightning.qubit` costing us the compute budget? | Yes. On a 409-molecule batch the PauliZ observables take **2.05 s** on `lightning.qubit` against **0.009 s** on `default.qubit`; gradient evaluation takes 2.06 s against 0.018 s. The two are numerically identical for the same 4-qubit circuit. Switching the default device was what made the whole fast-improvement experiment fit inside its 90-minute budget. |
