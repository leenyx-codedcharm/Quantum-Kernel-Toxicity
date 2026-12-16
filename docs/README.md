# Documentation

The documentation set for this project. Start with
[`research_overview.md`](research_overview.md).

---

## The reading order

**If you want to understand the research in ten minutes:**

1. [`research_overview.md`](research_overview.md) — what the project is and
   what it found.
2. [`results_summary.md`](results_summary.md) — the headline numbers with
   their scope notes.
3. [`limitations.md`](limitations.md) — what it did **not** establish.

**If you want to reproduce it:**

4. [`reproducibility.md`](reproducibility.md) — the environments, the frozen
   hashes, the resume commands.
5. [`repository_structure.md`](repository_structure.md) — the map.
6. [`../scripts/README.md`](../scripts/README.md) — the script taxonomy.

**If you want the methods:**

7. [`dataset_and_curation.md`](dataset_and_curation.md) — the data and how it
   was cleaned.
8. [`data_dictionary.md`](data_dictionary.md) — every column of every table.
9. [`feature_engineering.md`](feature_engineering.md) — the seven
   representations.
10. [`classical_methods.md`](classical_methods.md) — the nine model families.
11. [`quantum_methods.md`](quantum_methods.md) — the PennyLane stack.
12. [`perturbation_methods.md`](perturbation_methods.md) — the four
    perturbation axes.
13. [`benchmark_protocol.md`](benchmark_protocol.md) — what was allowed to
    influence a result.
14. [`evaluation_and_metrics.md`](evaluation_and_metrics.md) — every metric and
    its failure mode.

**If you want the SMILES-BERT hybrid pipeline:**

15. [`smiles_bert_hybrid_pipeline.md`](smiles_bert_hybrid_pipeline.md) — what
    the two matched arms found, and how to run them.
16. [`smiles_bert_architecture.md`](smiles_bert_architecture.md) — the build,
    the two environments, and the decisions that keep leakage out.
17. [`smiles_bert_student_guide.md`](smiles_bert_student_guide.md) — one
    molecule followed end to end, with the real numbers.

---

## The set

| File | What it answers |
|---|---|
| [`research_overview.md`](research_overview.md) | What is this project, what did it find, and what is the honest contribution? |
| [`dataset_and_curation.md`](dataset_and_curation.md) | Where does the data come from, how was it cleaned, and what could not be verified? |
| [`data_dictionary.md`](data_dictionary.md) | What is in every column of every table? |
| [`feature_engineering.md`](feature_engineering.md) | How are molecules represented, and how is leakage prevented? |
| [`classical_methods.md`](classical_methods.md) | Which models were run, what did they score, and what was left unevaluated? |
| [`quantum_methods.md`](quantum_methods.md) | How does the PennyLane stack work, and what were the three VQC corrections? |
| [`perturbation_methods.md`](perturbation_methods.md) | How stable is the model under parameter, input and device perturbation? |
| [`benchmark_protocol.md`](benchmark_protocol.md) | What was pre-registered, and what was held out from every modelling choice? |
| [`evaluation_and_metrics.md`](evaluation_and_metrics.md) | What does each metric measure, and where does it mislead? |
| [`reproducibility.md`](reproducibility.md) | How do I install, run, resume and verify? |
| [`results_summary.md`](results_summary.md) | The headline numbers with their scope notes. |
| [`limitations.md`](limitations.md) | What this project has **not** established. |
| [`repository_structure.md`](repository_structure.md) | What is where, and why the numbered scripts were not reorganised. |

---

## The SMILES-BERT hybrid pipeline track

A separate, self-contained track: a frozen SMILES-BERT embedding feeding two
matched arms, one classical and one quantum, on the frozen hERG-Karim
benchmark. Its deliverables are in
[`../results/smiles_bert_hybrid/`](../results/smiles_bert_hybrid/).

| File | What it answers |
|---|---|
| [`smiles_bert_hybrid_pipeline.md`](smiles_bert_hybrid_pipeline.md) | What did it find, and how do I reproduce it? |
| [`smiles_bert_architecture.md`](smiles_bert_architecture.md) | How is it built, and what does each piece refuse to do? |
| [`smiles_bert_student_guide.md`](smiles_bert_student_guide.md) | Walk me through one molecule, start to finish. |
| [`supervisor_demo_2026-12-20.md`](supervisor_demo_2026-12-20.md) | The run of show, the honest answers, and what not to claim. |

> **The quantum arm did not beat the strongest classical model** on the
> identical reduced matrix, under either of the two readouts that were run.
> That is the result, and the documents report it as one.

---

## The hERG-LTN replication track

These four documents belong to a **separate workstream** and are never mixed
into the hERG-Karim results:

| File | Content |
|---|---|
| [`HERG_LTN_BENCHMARK_AUDIT.md`](HERG_LTN_BENCHMARK_AUDIT.md) | The benchmark audit for the replication. |
| [`HERG_LTN_DATA_AUDIT.md`](HERG_LTN_DATA_AUDIT.md) | The data audit. |
| [`HERG_LTN_DATA_RECONSTRUCTION.md`](HERG_LTN_DATA_RECONSTRUCTION.md) | The `UnihERG_DB` reconstruction. |
| [`PENNYLANE_MIGRATION.md`](PENNYLANE_MIGRATION.md) | The PennyLane migration record. |

> **hERG-Karim is not UnihERG_DB.** The hERG-LTN paper's `UnihERG_DB` is a
> different, larger reconstruction built from a separate data card. This
> project benchmarks on hERG-Karim.

---

## Older documents, kept for history

| File | Status |
|---|---|
| [`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md) | Superseded by `research_overview.md`. Kept for the record. |
| [`RESEARCH_PROGRESS.md`](RESEARCH_PROGRESS.md) | Superseded by `results_summary.md` and the results index. Kept for the record. |
| [`EXPERIMENTAL_STATUS.md`](EXPERIMENTAL_STATUS.md) | The older status board. |
| [`quantum_model_benchmark_prompt.md`](quantum_model_benchmark_prompt.md) | The specification that drove the QML fast-improvement work. |

---

## Two rules that apply to every document here

1. **Every number carries a scope note.** A figure without its population,
   split and status is not a result, it is a number.
2. **Partial work is labelled partial.** "Not swept" and "tested and
   rejected" are different statements, and the documents keep them apart.

---

Related: [`../README.md`](../README.md) ·
[`../results/README.md`](../results/README.md) ·
[`../paper/protocol.md`](../paper/protocol.md)
