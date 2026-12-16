# Processing trace for herg_karim_000000

1. **Original SMILES** (row 0 of the curated dataset):
   `CCNC(=O)C[C@@H]1N=C(c2ccc(Cl)cc2)c2cc(OC)ccc2-n2c(C)nnc21`
2. **RDKit validation and canonicalisation**:
   canonical form `CCNC(=O)C[C@@H]1N=C(c2ccc(Cl)cc2)c2cc(OC)ccc2-n2c(C)nnc21`
   status `unchanged`
   the string fed to the tokenizer is the curated one: `CCNC(=O)C[C@@H]1N=C(c2ccc(Cl)cc2)c2cc(OC)ccc2-n2c(C)nnc21`
3. **Tokens** (44 real tokens, truncated=False):
   `<s> CCNC (= O ) C [ C @ @ H ] 1 N = C ( c 2 ccc ( Cl ) cc 2 ) c 2 cc ( OC ) ccc 2 - n 2 c ( C ) nnc 21 </s>`
4. **Token IDs**:
   `0 319 263 51 13 39 63 39 36 36 44 65 21 50 33 39 12 71 22 264 12 275 13 261 22 13 71 22 261 12 271 13 264 22 17 82 22 71 12 39 13 312 306 2`
5. **Attention mask**:
   `1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1`
6. **Transformer hidden states**:
   shape (1, 44, 768) ((batch, tokens, hidden_size) - one contextual vector per token)
7. **Pooling**:
   `cls` - CLS token hidden state
8. **Molecular embedding**:
   768 dimensions, first values [-0.121, -0.0856, 0.2345, 2.1586, -0.479, 2.2532, 0.3175, -0.491, 0.9713, -0.7568]
9. **Reduced features** (pca, fitted on `pilot_train`):
   4 dimensions, values [-3.6665, -8.6129, 8.7751, 3.8479]
10. **Quantum input angles** (radians):
    [-0.2089, -0.4906, 0.4999, 0.2192]
**Classical arm** (`logistic_regression`, reduced features):
    probability 0.5813, threshold 0.5, predicted class 1
11. **Circuit measurement**:
    [0.2272, 0.253, 0.2719, 0.2486, 0.3058, 0.2341, 0.2893, 0.2521, 0.2571, 0.2576, 0.2446, 0.2809, 0.2888, 0.2158, 0.2927, 0.2731]
    (squared fidelity |<psi(x)|ref_j>|^2 against each training-only reference state)
12. **Classical readout logit**:
    -0.0195
13. **Predicted probability**:
    0.4951
14. **Applied threshold**:
    0.5
15. **Final predicted class**:
    0

No attention weight is used to attribute the prediction to specific atoms. Attention in a transformer is not a causal explanation, and no atom-level attribution is claimed by this pipeline.
