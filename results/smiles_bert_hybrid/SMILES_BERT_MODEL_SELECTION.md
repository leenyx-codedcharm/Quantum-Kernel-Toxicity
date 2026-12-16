# SMILES-BERT encoder selection

Generated 2026-12-16T13:23:50.241323+00:00.

## Outcome

- **Selected model:** `DeepChem/ChemBERTa-100M-MLM`
- **Frozen revision:** `f5c45f44d3061f0346888f5c09db17ec1146d29d`
- **Pooling:** `cls`
- **Embedding dimension:** 768
- **Selection criterion:** mean scaffold-grouped CV AUROC on training rows
- **Validation partition used:** no
- **Test labels used:** no

## What 'SMILES-BERT' means here, and what it does not

The **original SMILES-BERT** of Wang et al. (2019) has never released
pretrained weights. Its official repository (`uta-smile/SMILES-BERT`)
still reads *"Our pre-trained model will be uploaded soon and the link
will be updated here."* There is therefore no artefact to download, and
this pipeline does not claim to use it.

What is used instead is a **verified SMILES-pretrained molecular
transformer**: a masked-language-model encoder pretrained on SMILES
strings, which is the same idea applied with a RoBERTa implementation.
The substitution is stated rather than hidden, and the exact model ID
and commit SHA are frozen so the result is reproducible.

## Candidate comparison (training-side grouped CV)

| candidate | pooling | hidden | licence | CV AUROC | std |
|---|---|---:|---|---:|---:|
| `DeepChem/ChemBERTa-77M-MLM` | mean | 384 | undeclared | 0.6691 | 0.0300 |
| `DeepChem/ChemBERTa-100M-MLM` | cls | 768 | MIT | 0.6572 | 0.0451 |
| `DeepChem/ChemBERTa-77M-MLM` | cls | 384 | undeclared | 0.6080 | 0.0325 |
| `DeepChem/ChemBERTa-100M-MLM` | mean | 768 | MIT | 0.5659 | 0.0671 |

The comparison is a 3-fold scaffold-grouped cross-validation **inside the
512-molecule pilot training cohort**. No validation molecule and no test
label takes part in it.

## Why the selected candidate won

`DeepChem/ChemBERTa-100M-MLM` is the only candidate of the two with a
**verifiable licence** (MIT, declared in the model card at the frozen
revision). That filter is applied before the ranking: a model whose
licence cannot be verified is not eligible for a reproducible research
result regardless of its score.

It also has the deeper encoder (12 transformer layers against 3) and a
7,924-token byte-level BPE vocabulary, and its weights ship as
`model.safetensors` rather than a pickle.

**Honest reading of the scores.** The ineligible candidate's best
configuration scored slightly *higher* (see the table), and the gap
between the two candidates is smaller than the across-fold standard
deviation. The licence filter, not the score, is what decided this. The
within-candidate pooling gap is the larger effect and is the one the
pooling decision rests on.

## Candidates that were rejected, and why

### `uta-smile/SMILES-BERT`

The original SMILES-BERT (Wang et al. 2019). The official GitHub README states the pretrained model 'will be uploaded soon'; no weights have ever been released, so there is nothing to load.

### `JuIm/SMILES_BERT`

Third-party re-implementation trained on 50k BindingDB SMILES. No licence, no paper, and a 52,000-token vocabulary that implies an English-derived tokenizer rather than a molecular one.

### `unikei/bert-base-smiles`

Genuine SMILES-pretrained BERT (MLM plus molecular-formula validity, ChEMBL corpus, cited by Jouary et al. 2025), but licensed under BigScience OpenRAIL-M, which is a use-restricted licence rather than a permissive one, and it is a 438 MB download with a bert-base-uncased-derived vocabulary.

### `nepp1d0/Bert-pretrained-smilesBindingDB`

No model card, no licence and no stated pretraining corpus; the repository ships only pytorch_model.bin with a minimal config.

### `Shoriful025/chemical_structure_smiles_bert`

Apache-2.0, but the repository contains no weights at all - only a config.json and a README that describes a 'custom regex-based tokenizer' which is not shipped, so the model cannot be loaded.

## Runtime, measured

| candidate | molecules/s | full dataset (min) | device |
|---|---:|---:|---|
| chemberta_100m | 18.3 | 9.9 | cpu |
| chemberta_77m | 311.9 | 0.6 | cpu |

Measured on a 256-molecule slice of real hERG molecules, not estimated.

## Tokenisation of one real molecule

Molecule `herg_karim_000013` (row 13):

- curated SMILES: `CN(C)Cc1ccc(C(F)(F)F)cc1Oc1ccc(Cl)c(Cl)c1`
- RDKit canonical: `CN(C)Cc1ccc(C(F)(F)F)cc1Oc1ccc(Cl)c(Cl)c1` (unchanged)
- tokens (32, truncated=False):

```
<s> CN ( C ) Cc 1 ccc ( C ( F )( F ) F ) cc 1 Oc 1 ccc ( Cl ) c ( Cl ) c 1 </s>
```

- token IDs: `[0, 291, 12, 39, 13, 265, 21, 264, 12, 39, 12, 42, 274, 42, 13, 42, 13, 261, 21, 277, 21, 264, 12, 275, 13, 71, 12, 275, 13, 71, 21, 2]`
- attention mask: `[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]`

Note that multi-character chemical fragments are single tokens, so this
is neither a character split nor an English word split.

