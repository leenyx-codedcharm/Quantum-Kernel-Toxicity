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
9. **Reduced features** (anova, fitted on `full_train`):
   4 dimensions, values [-0.0796, -1.4629, 0.1616, -0.2648]
10. **Quantum input angles** (radians):
    [-0.0297, -0.5456, 0.0603, -0.0988]
**Classical arm** (`logistic_regression`, reduced features):
    probability 0.4189, threshold 0.5, predicted class 0
11. **Circuit measurement**:
    [0.3382, 0.3156, 0.3119, 0.3507, 0.3374, 0.3169, 0.3382, 0.3291, 0.4536, 0.4493, 0.4475, 0.4537, 0.4574, 0.4487, 0.4543, 0.4675]
    (squared fidelity |<psi(x)|ref_j>|^2 against each training-only reference state)
12. **Classical readout logit**:
    0.1289
13. **Predicted probability**:
    0.5322
14. **Applied threshold**:
    0.5
15. **Final predicted class**:
    1

No attention weight is used to attribute the prediction to specific atoms. Attention in a transformer is not a causal explanation, and no atom-level attribution is claimed by this pipeline.
