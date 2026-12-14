/**
 * The research knowledge graph.
 *
 * Every node and edge here corresponds to a component that actually exists in
 * the project: a dataset artefact, a feature representation, a benchmarked
 * model, a gate used in the circuit, or a metric that is computed and stored.
 * No relationship is invented to make the graph look richer, and no score is
 * attached to a node that was not measured.
 */

export type NodeCategory =
  | 'dataset'
  | 'features'
  | 'classical'
  | 'quantum'
  | 'evaluation'

export interface GraphNode {
  id: string
  label: string
  category: NodeCategory
  /** Shown in the details panel. */
  description: string
  /** A measured value, where one exists. */
  metric?: { label: string; value: string }
  /** Where the underlying artefact lives. */
  source?: string
  /** Optional link to the page that covers this node. */
  page?: string
  /** Molecule id, for nodes that represent an approved dataset molecule. */
  moleculeId?: string
}

export interface GraphEdge {
  id: string
  source: string
  target: string
  label: string
}

export const CATEGORY_META: Record<
  NodeCategory,
  { label: string; colour: string; ink: string; description: string }
> = {
  dataset: {
    label: 'Dataset',
    colour: '#DCE9DF',
    ink: '#2F4A38',
    description: 'The curated hERG-Karim dataset and the records it contains.',
  },
  features: {
    label: 'Molecular Features',
    colour: '#DCE7F2',
    ink: '#2C4256',
    description: 'Molecular representations and the transformations applied to them.',
  },
  classical: {
    label: 'Classical Models',
    colour: '#F3E2DC',
    ink: '#6B4437',
    description: 'Classical model families benchmarked in this project.',
  },
  quantum: {
    label: 'Quantum Methods',
    colour: '#E9E3F2',
    ink: '#4A3F63',
    description: 'PennyLane quantum circuits, gates and optimisers.',
  },
  evaluation: {
    label: 'Evaluation',
    colour: '#F3EDCF',
    ink: '#5E5426',
    description: 'Metrics and the evaluation contexts they are computed in.',
  },
}

export const GRAPH_NODES: GraphNode[] = [
  /* ---- Dataset ---- */
  {
    id: 'herg_karim',
    label: 'hERG-Karim',
    category: 'dataset',
    description:
      'The primary dataset: a reconstruction of hERG blocker activity published by Karim et al. and distributed through the Therapeutics Data Commons.',
    metric: { label: 'Curated molecules', value: '10,824' },
    source: 'data/processed/herg_karim.csv',
    page: '/dataset',
  },
  {
    id: 'raw_records',
    label: 'Raw Records',
    category: 'dataset',
    description:
      'The table as distributed, before any curation step. Every record is parsed and sanitised with RDKit.',
    metric: { label: 'Rows', value: '13,445' },
    source: 'results/publication_benchmark_v1/curation/DATA_CLEANING_AND_SORTING_REPORT.md',
  },
  {
    id: 'curated_dataset',
    label: 'Curated Dataset',
    category: 'dataset',
    description:
      'The standardised, identity-resolved table every downstream experiment consumes.',
    metric: { label: 'Rows', value: '10,824' },
    source: 'data/processed/herg_karim.csv',
  },
  {
    id: 'positive_blockers',
    label: 'Positive Blockers',
    category: 'dataset',
    description:
      'Molecules labelled as hERG channel blockers, by the publisher’s 10 µM activity threshold.',
    metric: { label: 'Molecules', value: '5,342' },
  },
  {
    id: 'negative_nonblockers',
    label: 'Negative Non-blockers',
    category: 'dataset',
    description: 'Molecules labelled as non-blockers of the hERG channel.',
    metric: { label: 'Molecules', value: '5,482' },
  },
  {
    id: 'molecules',
    label: 'Molecules',
    category: 'dataset',
    description:
      'Individual curated records, each with a canonical structure, an identity key and a scaffold.',
    metric: { label: 'Total', value: '10,824' },
  },
  {
    id: 'smiles',
    label: 'SMILES',
    category: 'dataset',
    description:
      'The canonical, standardised text form of a molecular structure — one deterministic string per molecule.',
  },
  {
    id: 'inchikey',
    label: 'InChIKey',
    category: 'dataset',
    description:
      'A hashed code that uniquely identifies an exact chemical structure, computed from the standardised molecule.',
  },
  {
    id: 'parent_key',
    label: 'Parent Key',
    category: 'dataset',
    description:
      'The first block of the InChIKey. Molecules that differ only by salt form or stereochemistry share it, which is how parent identity is established.',
  },
  {
    id: 'scaffold',
    label: 'Scaffold',
    category: 'dataset',
    description:
      'The Bemis-Murcko ring-system core of a molecule. Molecules sharing a scaffold are always kept in the same split.',
    metric: { label: 'Distinct scaffolds', value: '5,784' },
  },
  {
    id: 'label',
    label: 'Label',
    category: 'dataset',
    description:
      'The binary hERG activity class attached to a molecule: 1 for a blocker, 0 for a non-blocker.',
  },
  {
    id: 'frozen_splits',
    label: 'Frozen Scaffold Splits',
    category: 'dataset',
    description:
      'Five scaffold-disjoint partitions created once and frozen, each with a training, validation and test side.',
    metric: { label: 'Splits', value: '5' },
    page: '/dataset',
  },

  /* ---- Molecular features ---- */
  {
    id: 'ecfp4',
    label: 'ECFP4',
    category: 'features',
    description:
      'A circular fingerprint. Each atom and its neighbours are hashed into a bit, so two molecules share bits when they share local substructures. Radius 2, 2,048 bits, chirality enabled.',
    metric: { label: 'Bits', value: '2,048' },
    source: 'data/processed/features/hERG_Karim/feature_manifest.json',
    page: '/features',
  },
  {
    id: 'rdkit_2d',
    label: 'RDKit 2D',
    category: 'features',
    description:
      'Fourteen bulk physical and topological descriptors computed directly from the molecular graph.',
    metric: { label: 'Descriptors', value: '14' },
    page: '/features',
  },
  {
    id: 'maccs',
    label: 'MACCS',
    category: 'features',
    description:
      'A set of 167 structural keys derived from a curated list of SMARTS patterns, each recording whether a substructure is present.',
    metric: { label: 'Keys', value: '167' },
    page: '/features',
  },
  {
    id: 'qm7',
    label: 'QM7',
    category: 'features',
    description:
      'Seven quantum-chemical descriptors computed with GFN2-xTB from a single ETKDGv3 conformer per molecule.',
    metric: { label: 'Descriptors', value: '7' },
    page: '/features',
  },
  {
    id: 'anova',
    label: 'ANOVA',
    category: 'features',
    description:
      'An F-test feature selection applied to the training partition only, used to reduce the block to the eight features the quantum arm receives.',
    page: '/features',
  },
  {
    id: 'pca',
    label: 'PCA',
    category: 'features',
    description:
      'Principal component analysis, available as a dimensionality-reduction step in the feature engineering pipeline.',
    page: '/features',
  },
  {
    id: 'combined_features',
    label: 'Combined Features',
    category: 'features',
    description:
      'The concatenated representations: ECFP4+RDKit 2D, ECFP4+MACCS and ECFP4+RDKit 2D+QM7.',
    metric: { label: 'Representations', value: '7 total' },
    page: '/features',
  },
  {
    id: 'feature_projection',
    label: 'Feature Projection',
    category: 'features',
    description:
      'The step that turns selected features into rotation angles. Each feature is projected four times per qubit in the corrected encoding.',
    metric: { label: 'Projections per qubit', value: '4' },
    page: '/quantum',
  },

  /* ---- Classical models ---- */
  {
    id: 'random_forest',
    label: 'Random Forest',
    category: 'classical',
    description:
      'An ensemble of decision trees fitted on bootstrap samples. The strongest model family in the benchmark.',
    metric: { label: 'Best AUROC', value: '0.8565' },
    page: '/classical',
  },
  {
    id: 'extra_trees',
    label: 'Extra Trees',
    category: 'classical',
    description:
      'Like a random forest, but the splits are chosen at random from the candidate set, which raises decorrelation between trees.',
    metric: { label: 'Best AUROC', value: '0.8481' },
    page: '/classical',
  },
  {
    id: 'lightgbm',
    label: 'LightGBM',
    category: 'classical',
    description:
      'A gradient-boosting implementation using histogram-based binning and leaf-wise tree growth.',
    metric: { label: 'Best AUROC', value: '0.8466' },
    page: '/classical',
  },
  {
    id: 'gradient_boosting',
    label: 'Gradient Boosting',
    category: 'classical',
    description:
      'Boosted trees fitted sequentially, each correcting the residuals of the last.',
    metric: { label: 'Best AUROC', value: '0.8190' },
    page: '/classical',
  },
  {
    id: 'logistic_regression',
    label: 'Logistic Regression',
    category: 'classical',
    description:
      'A linear model with a sigmoid link. The simplest model in the benchmark, and the one the quantum readout head is matched against.',
    metric: { label: 'Best AUROC', value: '0.7960' },
    page: '/classical',
  },
  {
    id: 'mlp',
    label: 'MLP',
    category: 'classical',
    description:
      'A multi-layer perceptron, the neural baseline for the quantum model.',
    metric: { label: 'Best AUROC', value: '0.8054' },
    page: '/classical',
  },
  {
    id: 'tanimoto_svm',
    label: 'Tanimoto-SVM',
    category: 'classical',
    description:
      'A support-vector machine over the Tanimoto kernel of the molecular fingerprints. The kernel baseline the quantum fidelity kernel is measured against.',
    metric: { label: 'Best AUROC', value: '0.8364' },
    page: '/classical',
  },
  {
    id: 'rbf_svm',
    label: 'RBF-SVM',
    category: 'classical',
    description:
      'A support-vector machine over the radial basis function kernel, used as the classical reference in the quantum kernel benchmark.',
    page: '/kernel',
  },
  {
    id: 'class_prior',
    label: 'Class-prior Baseline',
    category: 'classical',
    description:
      'The trivial baseline that predicts the training class frequency. It scores AUROC 0.5 by construction and is the floor every model must clear.',
    metric: { label: 'AUROC', value: '0.5000' },
    page: '/classical',
  },

  /* ---- Quantum methods ---- */
  {
    id: 'pennylane',
    label: 'PennyLane',
    category: 'quantum',
    description:
      'The quantum machine learning framework used for all circuit work in this project.',
    metric: { label: 'Version', value: '0.45.1' },
    page: '/quantum',
  },
  {
    id: 'vqc',
    label: 'VQC',
    category: 'quantum',
    description:
      'The hybrid variational quantum circuit: projected molecular features encoded into qubits, measured, and passed through a classical readout head.',
    metric: { label: 'AUROC', value: '0.6905' },
    page: '/quantum',
  },
  {
    id: 'qubits',
    label: 'Qubits',
    category: 'quantum',
    description:
      'The qubits in the circuit. The reported configurations use four.',
    metric: { label: 'Qubits', value: '4' },
  },
  {
    id: 'angle_encoding',
    label: 'Angle Encoding',
    category: 'quantum',
    description:
      'The scheme that maps feature values onto rotation angles.',
  },
  {
    id: 'rx',
    label: 'RX',
    category: 'quantum',
    description: 'A rotation about the X axis, holding one of the trainable parameters.',
  },
  {
    id: 'ry',
    label: 'RY',
    category: 'quantum',
    description: 'A rotation about the Y axis, holding one of the trainable parameters.',
  },
  {
    id: 'rz',
    label: 'RZ',
    category: 'quantum',
    description: 'A rotation about the Z axis, holding one of the trainable parameters.',
  },
  {
    id: 'cnot',
    label: 'CNOT',
    category: 'quantum',
    description:
      'A controlled-NOT gate. The reported circuit uses them to entangle neighbouring qubits across two layers.',
  },
  {
    id: 'pauli_z',
    label: 'Pauli-Z',
    category: 'quantum',
    description:
      'The observable read out of each qubit, whose expectation value forms the circuit’s raw output.',
  },
  {
    id: 'overlap_readout',
    label: 'Overlap Readout',
    category: 'quantum',
    description:
      'An alternative readout based on the fidelity of the measured state with the basis state.',
  },
  {
    id: 'adam',
    label: 'Adam',
    category: 'quantum',
    description:
      'The optimiser used in every reported configuration, at a learning rate of 0.1.',
    metric: { label: 'Learning rate', value: '0.1' },
  },
  {
    id: 'spsa',
    label: 'SPSA',
    category: 'quantum',
    description:
      'A gradient-free optimiser. Not run in the final experiment, because the measured runtime put it outside the compute budget.',
  },
  {
    id: 'quantum_fidelity_kernel',
    label: 'Quantum Fidelity Kernel',
    category: 'quantum',
    description:
      'A kernel defined by the fidelity of two molecules’ quantum states. The quantum kernel benchmark is incomplete.',
    page: '/kernel',
  },
  {
    id: 'data_reuploading',
    label: 'Data Re-uploading',
    category: 'quantum',
    description:
      'Re-applying the encoding between circuit layers. Tested at one and two re-uploads; two did not help.',
  },

  /* ---- Evaluation ---- */
  {
    id: 'positive_f1',
    label: 'Positive F1',
    category: 'evaluation',
    description:
      'The harmonic mean of precision and recall for the blocker class only. Sensitive to the decision threshold.',
    page: '/classical',
  },
  {
    id: 'macro_f1',
    label: 'Macro F1',
    category: 'evaluation',
    description:
      'The unweighted mean of the per-class F1 scores, so blockers and non-blockers count equally.',
  },
  {
    id: 'auroc',
    label: 'AUROC',
    category: 'evaluation',
    description:
      'The area under the receiver operating characteristic curve. Threshold-independent, which is why it is the primary selection metric for candidate configurations.',
    metric: { label: 'Best classical', value: '0.8565' },
  },
  {
    id: 'auprc',
    label: 'AUPRC',
    category: 'evaluation',
    description:
      'The area under the precision-recall curve, which is more informative than AUROC under class imbalance.',
  },
  {
    id: 'mcc',
    label: 'MCC',
    category: 'evaluation',
    description:
      'The Matthews correlation coefficient, a balanced single-number summary that uses all four confusion-matrix cells.',
  },
  {
    id: 'precision',
    label: 'Precision',
    category: 'evaluation',
    description:
      'The fraction of predicted blockers that are actually blockers.',
  },
  {
    id: 'recall',
    label: 'Recall',
    category: 'evaluation',
    description:
      'The fraction of true blockers that were predicted as blockers.',
  },
  {
    id: 'scaffold_cv',
    label: 'Scaffold CV',
    category: 'evaluation',
    description:
      'Five-fold StratifiedGroupKFold inside the training partition, grouping by scaffold so no scaffold spans a fold.',
    metric: { label: 'Folds', value: '5' },
  },
  {
    id: 'validation',
    label: 'Validation',
    category: 'evaluation',
    description:
      'The frozen development partition used for configuration selection. No test label was ever accessed.',
    metric: { label: 'Validation size', value: '869' },
  },
  {
    id: 'test_evaluation',
    label: 'Test Evaluation',
    category: 'evaluation',
    description:
      'The final locked evaluation on the frozen test partitions. It has not been run — no number is reported for it.',
  },
  {
    id: 'perturbation',
    label: 'Perturbation',
    category: 'evaluation',
    description:
      'The robustness study: how much a prediction moves when the circuit parameters, the input molecule or the device noise changes.',
    page: '/perturbation',
  },
]

export const GRAPH_EDGES: GraphEdge[] = [
  /* Dataset relationships */
  { id: 'e1', source: 'raw_records', target: 'curated_dataset', label: 'is curated into' },
  { id: 'e2', source: 'herg_karim', target: 'raw_records', label: 'provides' },
  { id: 'e3', source: 'curated_dataset', target: 'molecules', label: 'contains' },
  { id: 'e4', source: 'curated_dataset', target: 'positive_blockers', label: 'contains' },
  { id: 'e5', source: 'curated_dataset', target: 'negative_nonblockers', label: 'contains' },
  { id: 'e6', source: 'molecules', target: 'smiles', label: 'has' },
  { id: 'e7', source: 'molecules', target: 'inchikey', label: 'has' },
  { id: 'e8', source: 'molecules', target: 'parent_key', label: 'has' },
  { id: 'e9', source: 'molecules', target: 'scaffold', label: 'has' },
  { id: 'e10', source: 'molecules', target: 'label', label: 'has' },
  { id: 'e11', source: 'curated_dataset', target: 'frozen_splits', label: 'is partitioned into' },
  { id: 'e12', source: 'scaffold', target: 'frozen_splits', label: 'determines' },

  /* Feature generation */
  { id: 'e20', source: 'molecules', target: 'ecfp4', label: 'generates' },
  { id: 'e21', source: 'molecules', target: 'rdkit_2d', label: 'generates' },
  { id: 'e22', source: 'molecules', target: 'maccs', label: 'generates' },
  { id: 'e23', source: 'molecules', target: 'qm7', label: 'generates' },
  { id: 'e24', source: 'ecfp4', target: 'combined_features', label: 'contributes to' },
  { id: 'e25', source: 'rdkit_2d', target: 'combined_features', label: 'contributes to' },
  { id: 'e26', source: 'maccs', target: 'combined_features', label: 'contributes to' },
  { id: 'e27', source: 'qm7', target: 'combined_features', label: 'contributes to' },
  { id: 'e28', source: 'combined_features', target: 'anova', label: 'is filtered by' },
  { id: 'e29', source: 'anova', target: 'pca', label: 'may be reduced by' },
  { id: 'e30', source: 'ecfp4', target: 'feature_projection', label: 'feeds' },
  { id: 'e31', source: 'anova', target: 'feature_projection', label: 'feeds' },

  /* Features feed classical models */
  { id: 'e40', source: 'combined_features', target: 'random_forest', label: 'feeds' },
  { id: 'e41', source: 'combined_features', target: 'extra_trees', label: 'feeds' },
  { id: 'e42', source: 'combined_features', target: 'lightgbm', label: 'feeds' },
  { id: 'e43', source: 'combined_features', target: 'gradient_boosting', label: 'feeds' },
  { id: 'e44', source: 'combined_features', target: 'logistic_regression', label: 'feeds' },
  { id: 'e45', source: 'combined_features', target: 'mlp', label: 'feeds' },
  { id: 'e46', source: 'ecfp4', target: 'tanimoto_svm', label: 'feeds' },
  { id: 'e47', source: 'ecfp4', target: 'rbf_svm', label: 'feeds' },
  { id: 'e48', source: 'curated_dataset', target: 'class_prior', label: 'defines baseline for' },

  /* Quantum circuit structure */
  { id: 'e60', source: 'feature_projection', target: 'angle_encoding', label: 'is encoded by' },
  { id: 'e61', source: 'angle_encoding', target: 'qubits', label: 'acts on' },
  { id: 'e62', source: 'qubits', target: 'rx', label: 'carries' },
  { id: 'e63', source: 'qubits', target: 'ry', label: 'carries' },
  { id: 'e64', source: 'qubits', target: 'rz', label: 'carries' },
  { id: 'e65', source: 'qubits', target: 'cnot', label: 'entangles via' },
  { id: 'e66', source: 'qubits', target: 'pauli_z', label: 'is measured by' },
  { id: 'e67', source: 'qubits', target: 'overlap_readout', label: 'is measured by' },
  { id: 'e68', source: 'rx', target: 'vqc', label: 'belongs to' },
  { id: 'e69', source: 'ry', target: 'vqc', label: 'belongs to' },
  { id: 'e70', source: 'rz', target: 'vqc', label: 'belongs to' },
  { id: 'e71', source: 'cnot', target: 'vqc', label: 'belongs to' },
  { id: 'e72', source: 'data_reuploading', target: 'vqc', label: 'varies' },
  { id: 'e73', source: 'pennylane', target: 'vqc', label: 'implements' },
  { id: 'e74', source: 'adam', target: 'vqc', label: 'optimises' },
  { id: 'e75', source: 'spsa', target: 'vqc', label: 'can optimise' },
  { id: 'e76', source: 'feature_projection', target: 'quantum_fidelity_kernel', label: 'feeds' },
  { id: 'e77', source: 'quantum_fidelity_kernel', target: 'rbf_svm', label: 'is compared against' },

  /* Evaluation */
  { id: 'e80', source: 'random_forest', target: 'auroc', label: 'is scored by' },
  { id: 'e81', source: 'random_forest', target: 'positive_f1', label: 'is scored by' },
  { id: 'e82', source: 'random_forest', target: 'macro_f1', label: 'is scored by' },
  { id: 'e83', source: 'random_forest', target: 'auprc', label: 'is scored by' },
  { id: 'e84', source: 'random_forest', target: 'mcc', label: 'is scored by' },
  { id: 'e85', source: 'random_forest', target: 'precision', label: 'is scored by' },
  { id: 'e86', source: 'random_forest', target: 'recall', label: 'is scored by' },
  { id: 'e87', source: 'frozen_splits', target: 'scaffold_cv', label: 'is cross-validated by' },
  { id: 'e88', source: 'frozen_splits', target: 'validation', label: 'provides' },
  { id: 'e89', source: 'frozen_splits', target: 'test_evaluation', label: 'provides' },
  { id: 'e90', source: 'vqc', target: 'auroc', label: 'is scored by' },
  { id: 'e91', source: 'vqc', target: 'positive_f1', label: 'is scored by' },
  { id: 'e92', source: 'vqc', target: 'mcc', label: 'is scored by' },
  { id: 'e93', source: 'vqc', target: 'auprc', label: 'is scored by' },
  { id: 'e94', source: 'vqc', target: 'perturbation', label: 'is tested by' },
  { id: 'e95', source: 'tanimoto_svm', target: 'scaffold_cv', label: 'is evaluated under' },
  { id: 'e96', source: 'quantum_fidelity_kernel', target: 'auroc', label: 'is scored by' },
  { id: 'e97', source: 'class_prior', target: 'auroc', label: 'is scored by' },
  { id: 'e98', source: 'validation', target: 'test_evaluation', label: 'precedes' },
]
