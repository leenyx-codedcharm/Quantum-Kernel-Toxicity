# hERG-LTN Phase 1 Data and Implementation Audit

Date: 2026-12-02

## Audit scope

This report records the read-only Phase 1 audit of the official hERG-LTN
paper and implementation. It does not alter the existing hERG-Karim data,
frozen scaffold splits, model artifacts, or quantum experiments.

## Repository state

At the start of the audit, the repository was on branch
`qm-qrc-descriptor-coverage...github/qm-qrc-descriptor-coverage` and had
pre-existing uncommitted changes and untracked research artifacts. Those
changes were not modified. The audit branch is
`stage-1-herg-ltn-audit`.

The existing hERG-Karim canonical data, features, and frozen five-repeat
scaffold protocol remain separate from hERG-LTN reproduction work.

## Official source

- Official repository:
  https://github.com/hossain013/hERG-LTN
- Repository commit audited:
  `9c5197a82d32dcea9f1cb9bd79afb8f9b8f94bba`
- License: MIT
- Paper PDF:
  `EMBC_ID_2911_hERG-LTN-EMBS-DH-FA-JC-revised-V3-Final.pdf`
- Data card:
  https://drive.google.com/drive/folders/1joG-nNPFJ12TAsu2nesSI6ctimB8hU_7

The official repository contains the paper, ten notebooks, six published
`.keras` checkpoints, and repository images. It does not contain the
UnihERG_DB source table or external benchmark CSVs in the Git repository;
those are in the linked Google Drive data card.

## Data card inventory

The public data card exposes two folders:

- `UniChemDB-Data`
- `External-Data`

Files observed in `UniChemDB-Data`:

- `CDK-unichemdb.csv`
- `final-herg-split.csv`
- `final-herg.csv`
- `herg_uniherg_db_mmb_emb.npy`
- `herg-gemini-embedding.parquet`
- `herg-llama-embedding.parquet`
- `Morgan-unichemdb.csv`
- `uniherg_db-deepseek-qwen1_5b-embedding.parquet`

Files observed in `External-Data`:

- `CDK-external_test_set_pos.csv`
- `CDK-herg70.csv`
- `eval_set_herg_70.csv`
- `external_test_set_pos.csv`
- `herg_mmb_emb_external_test.npz`
- `herg_mmb_emb_h70.npz`
- `Morgan-external_test_set_pos.csv`
- `Morgan-herg70.csv`
- `pos-uniherg_db-deepseek-qwen1_5b-embedding.parquet`
- `pos-uniherg_db-gemini-embedding.parquet`
- `pos-uniherg_db-llama-embedding.parquet`
- `h70-uniherg_db-deepseek-qwen1_5b-embedding.parquet`
- `h70-uniherg_db-gemini-embedding.parquet`
- `h70-uniherg_db-llama-embedding.parquet`

No hERG-60 raw or benchmark file was observed in the external folder,
despite references to hERG-60 in some notebooks.

## Published dataset

The paper reports 20,409 final structures:

| Source | Blockers | Non-blockers | Both |
|---|---:|---:|---:|
| ChEMBL | 5,460 | 6,320 | 11,780 |
| hERG Karim | 2,628 | 2,469 | 5,097 |
| BindingDB | 952 | 955 | 1,907 |
| PubChem | 719 | 749 | 1,468 |
| hERG Blockers | 65 | 88 | 153 |
| GTP | 2 | 2 | 4 |
| Total | 9,826 | 10,583 | 20,409 |

The paper states that IC50 values were harmonized to micromolar, thresholded
at `<10 µM` versus `>=10 µM`, standardized with MolVS, scaled for embedding
features, and deduplicated after removing missing/invalid records.

## Published methodology

The paper states:

- Morgan fingerprint: RDKit, radius 2, 2048 bits
- CDK fingerprint: PadelPy, 1024 features
- Embeddings: MegaMolBART, LLaMA 3.2, Gemini, DeepSeek-QWEN 1.5B
- MLP hidden units: 16, 8, 2
- ELU activation
- batch size: 64
- Adam learning rate: 0.001
- seed: 42
- epochs: 500
- 90% training and 10% validation
- independent External Test-1 and hERG-70 evaluation
- class axioms for block and non-block labels
- `pMeanError` with `p=2`
- `SatAgg` and loss `1 - SatAgg`

## Notebook findings

The official notebook code explicitly references the authors' LTN tutorial
and implements `ltn.Predicate`, class constants, `Forall`, `Implies`,
`pMeanError(p=2)`, and a formula-level satisfaction aggregator.

Important deviations or ambiguities:

1. The notebook MLP constructor uses
   `hidden_layer_sizes=(16,16,8)`, which does not match the paper's stated
   `16,8,2`.
2. The notebooks add a 20% dropout layer, not stated in the paper summary.
3. No explicit repository-wide `seed=42`, TensorFlow seed, NumPy seed, or
   random-state configuration was found in the six LTN notebooks.
4. No clear `train_test_split(test_size=0.10, ...)` call was found in the
   LTN notebooks. Most notebooks train on the full feature table and create
   a 1000-row sampled TensorFlow test dataset only for internal monitoring.
5. The exact 90/10 split, randomization, stratification, and checkpoint
   selection procedure are therefore not recoverable solely from the
   notebooks. The separate `final-herg-split.csv` may provide evidence and
   must be verified in Phase 2 rather than assumed.
6. The notebook data-loading paths use Google Colab and Google Drive and
   are not directly reusable.
7. The external benchmark code uses the published benchmark feature files,
   but final metric reproduction also depends on the original data and
   preprocessing alignment.

## Published checkpoint verification

The checkpoint SHA-256 values were verified in the cloned reference copy:

| Checkpoint | SHA-256 |
|---|---|
| `hERG-UniChemDB-CDK.keras` | `6d82ebef9ca5b9424a2bca6e591017dad0d4eb9f6974771cf0c4092186e4354c` |
| `hERG-UniChemDB-DeepSeek.keras` | `d907bd857019a1f78d97fae982c7757a3d12f3982c398a86ccf5e16ba4e476c0` |
| `hERG-UniChemDB-gemini.keras` | `5570a3e3b2dd7cdacd944ba2c84ed984c242062051888cbd117aeb23c9bad39a` |
| `hERG-UniChemDB-LLAMA.keras` | `ea3bb0978a5a173f685a544b53fe3807406a63b24c712b79dfdb2a2f3a6a9aa0` |
| `hERG-UniChemDB-MMB.keras` | `211e31644ec468fbd06627187b717c791480a9f8be351bf1802776fb0751cda0` |
| `hERG-UniChemDB-Morgan.keras` | `517ad2c3814b87b3e18bc1c20a5984df5bc19b9212e0eb7f3a520bfb5cf13f43` |

Both Morgan and LLaMA weights are 2048-wide and share the same file size,
so checksum verification is important.

## Environment findings

The local project environment currently has Python 3.11.9, RDKit,
PyTDC 0.4.1, pandas, NumPy, and scikit-learn. TensorFlow, Keras, and the
`ltn` package are not currently available in the project environment.
Installing them would be a separate experimental dependency decision.

## Phase 1 conclusion

Available evidence:

- The official paper and implementation are available.
- The official data card is accessible and contains UnihERG_DB feature
  tables, embeddings, and external benchmark feature tables.
- The complete source curation is not fully reproducible from the GitHub
  repository alone.
- The hERG-70 benchmark data is available in the data card.
- External Test-1 feature data is available in the data card.
- A faithful exact replication is not yet established because the
  notebooks contain methodological inconsistencies and missing settings.

## Next action

Proceed to Phase 2 only with read-only dataset acquisition and schema/label
audits. Do not train, tune against test data, modify canonical data or
splits, or overwrite existing artifacts. The first Phase 2 deliverable should
verify the public feature tables against the published 20,409-row and
9,826/10,583 class counts.

## Phase 2 follow-up

The dataset and benchmark follow-up is documented in
[`HERG_LTN_DATA_RECONSTRUCTION.md`](./HERG_LTN_DATA_RECONSTRUCTION.md) and
[`HERG_LTN_BENCHMARK_AUDIT.md`](./HERG_LTN_BENCHMARK_AUDIT.md). The published
overall counts match, but raw source-level reconstruction is unavailable;
benchmark and split identity overlaps were also found.
