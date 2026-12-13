# hERG-LTN Phase 2: External benchmark audit

Date: 2026-12-02

## Verdict: PARTIAL

The official data card contains the named External Test-1 and hERG-70 source
tables and derived feature files. Both benchmarks are structurally
auditable, but the overlap with UnihERG_DB makes their independence
questionable under the official LTN notebooks, which train on the full
UnihERG_DB table. No benchmark predictions or model evaluation were run.

## External Test-1

The file `external_test_set_pos.csv` has 44 unique, valid SMILES and an
`ACTIVITY` label: 30 rows are 1 and 14 are 0. Despite the filename's
`pos` suffix, the file is not all-positive. It has no source, potency,
or measurement-unit fields. The Morgan and CDK matrices each have 44 rows
and 2,048 and 1,024 binary features, respectively; their labels match the
source file. Every Morgan row exactly reproduces from its corresponding
SMILES. The three embedding Parquets have exact row-by-row label/SMILES
metadata alignment and finite vectors:

| Representation | Width |
|---|---:|
| Morgan | 2,048 |
| CDK | 1,024 |
| Gemini | 768 |
| LLaMA | 2,048 |
| DeepSeek-QWEN | 1,536 |
| MegaMolBART | Object-array payload; not loaded |

The MegaMolBART NPZ has an NPY object-array header with 44 entries. Its
payload was not unpickled, so its vector width, finiteness, and molecule
alignment remain unverified.

## hERG-70

The named `eval_set_herg_70.csv` has 473 unique, valid SMILES and provides
InChIKey, source, PubChem CID, and pIC50. There are no missing pIC50 values.
The source distribution is:

| Source | Rows |
|---|---:|
| PubChem | 137 |
| Didziapetris et al., 2016 | 117 |
| US Patent | 101 |
| Konda et al., 2019 | 59 |
| Doddareddy et al., 2010 | 57 |
| Munwar et al., 2019 | 2 |
| **Total** | **473** |

The paper's strict rule, `IC50 < 10 µM`, corresponds to `pIC50 > 5`:
229 blockers and 244 non-blockers. The notebook instead implements
`pIC50 >= 5`, producing 264 blockers and 209 non-blockers. Exactly 35
records have `pIC50 == 5`; the notebook labels these as blockers, while
the paper's strict threshold makes them non-blockers. Both published
Morgan and CDK hERG-70 feature tables encode the notebook's `>= 5` labels.

The 473-row Morgan and CDK tables have 2,048 and 1,024 binary features;
labels match the notebook threshold and each Morgan row exactly
reproduces from the source SMILES. The three embedding Parquets contain
exact row-by-row metadata and finite vectors:

| Representation | Width |
|---|---:|
| Morgan | 2,048 |
| CDK | 1,024 |
| Gemini | 768 |
| LLaMA | 2,048 |
| DeepSeek-QWEN | 1,536 |
| MegaMolBART | Object-array payload; not loaded |

The MegaMolBART NPZ header has 473 object-array entries. No payload was
unpickled; vector width, finiteness, and row identity cannot be asserted.

## Identity overlap and independence

Identity was compared using RDKit-generated full InChIKeys; the first
InChIKey block was separately used as a connectivity-only screen.

| Benchmark | Identity | Benchmark rows with match | Pair matches | Label-agreeing pairs |
|---|---|---:|---:|---:|
| External Test-1 | Full InChIKey | 44 / 44 | 48 | 46 |
| External Test-1 | First block | 44 / 44 | 66 | 58 |
| hERG-70 | Full InChIKey | 302 / 473 | 323 | 305 |
| hERG-70 | First block | 323 / 473 | 441 | 415 |

Pair counts exceed unique benchmark rows where multiple processed-table
rows share an InChIKey. The exact matches show that all External Test-1
structures and 302 hERG-70 structures occur in the supplied UnihERG_DB
table. If the official notebook's full-table training path is used, these
benchmarks are not independent of training data. This audit does not prove
which particular released checkpoint included those rows, but no
documented exclusion mechanism was found.

Several matched labels differ: 2 of 48 External Test-1 exact-key pairs and
18 of 323 hERG-70 exact-key pairs disagree with the paper-threshold labels.
These are retained as audit evidence; no labels were changed.

## Artifacts and commands

Machine-readable outputs:

- `results/herg_ltn_replication/benchmark_audit/benchmark_counts.csv`
- `results/herg_ltn_replication/benchmark_audit/h70_source_counts.csv`
- `results/herg_ltn_replication/benchmark_audit/fingerprint_audit.csv`
- `results/herg_ltn_replication/benchmark_audit/embedding_audit.csv`
- `results/herg_ltn_replication/benchmark_audit/benchmark_audit.json`
- `results/herg_ltn_replication/benchmark_audit/molecule_identity_audit.csv`
- `results/herg_ltn_replication/benchmark_audit/identity_overlaps.csv`
- `results/herg_ltn_replication/benchmark_audit/split_identity_overlaps.csv`
- `results/herg_ltn_replication/benchmark_audit/identity_overlap_summary.csv`
- `results/herg_ltn_replication/benchmark_audit/molecule_identity_summary.json`

Run the audits with:

```powershell
.\.venv\Scripts\python.exe scripts\herg_ltn\audit_external_benchmarks.py
.\.venv\Scripts\python.exe scripts\herg_ltn\verify_molecule_identity.py
```

The benchmark tables have been audited only for input identity, labels,
feature alignment, and leakage. No model evaluation, hyperparameter
selection, threshold selection, or test-informed methodological change was
performed.
