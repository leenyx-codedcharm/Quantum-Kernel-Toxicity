/**
 * Typed access to the generated research data.
 *
 * Every value here comes from `src/data/generated/*.json`, which is produced
 * by `scripts/build_frontend_data.py` from the authoritative result files in
 * the repository. Nothing in this module invents or infers a number.
 */

import ablationJson from './generated/ablation.json'
import classicalJson from './generated/classical.json'
import datasetJson from './generated/dataset.json'
import featuresJson from './generated/features.json'
import kernelJson from './generated/kernel.json'
import perturbationJson from './generated/perturbation.json'
import quantumJson from './generated/quantum.json'
import reportsJson from './generated/reports.json'

/* ------------------------------------------------------------------ */
/* Dataset                                                            */
/* ------------------------------------------------------------------ */

export interface CleaningStage {
  id: string
  name: string
  detail: string
  rows: number
  removed: number
}

export interface DatasetColumn {
  name: string
  description: string
}

export interface FrozenSplit {
  id: string
  train: number
  val: number
  test: number
}

export interface DuplicateLevel {
  level: string
  distinct: number
  repeated: number
  rows: number
  excess: number
}

export interface ConflictLevel {
  level: string
  groups: number
  rows: number
}

export interface StandardisationStep {
  step: string
  detail: string
}

export const dataset = datasetJson as {
  identity: {
    name: string
    source: string
    license: string
    citation: string
    doi: string
  }
  counts: {
    rawRecords: number
    curatedMolecules: number
    blockers: number
    nonBlockers: number
    scaffolds: number
    acyclic: number
  }
  activityRule: {
    threshold: string
    statement: string
    upstreamWording: string
    verifiedLocally: boolean
    caveat: string
  }
  stages: CleaningStage[]
  columns: DatasetColumn[]
  splits: FrozenSplit[]
  duplicateLevels: DuplicateLevel[]
  conflicts: ConflictLevel[]
  standardisationSteps: StandardisationStep[]
  rowOrdering: { rule: string; note: string }
  distinction: { primary: string; other: string; note: string }
  auditFindings: {
    count: number
    scope: string
    rowsAffected: number
    summary: string
    handled: string
  }
  sources: { cleaning: string; provenance: string; splitAudit: string }
  hasReportText: boolean
}

/* ------------------------------------------------------------------ */
/* Features                                                           */
/* ------------------------------------------------------------------ */

export interface Representation {
  id: string
  name: string
  size: number
  category: string
  detail: string
}

export interface QmDescriptor {
  name: string
  field: string
}

export interface FeatureMethod {
  name: string
  detail: string
}

export const features = featuresJson as {
  representations: Representation[]
  rdkitDescriptors: string[]
  qmDescriptors: string[]
  qmDescriptorsDisplay: QmDescriptor[]
  methods: FeatureMethod[]
  trainingOnlyPolicy: string
  source: string
}

/* ------------------------------------------------------------------ */
/* Classical                                                          */
/* ------------------------------------------------------------------ */

export interface ClassicalHeadline {
  model: string
  split: string
  representation: string
  candidateIndex: number
  f1: number
  f1Std: number
  auroc: number
  aurocStd: number
  macroF1: number
  auprc: number
  mcc: number
  foldCount: number
}

export interface ClassicalPooled {
  model: string
  representation: string
  meanAuroc: number
  aurocSpread: number
  meanF1: number
  partitions: number
}

export interface ClassicalPerSplit {
  split: string
  model: string
  representation: string
  candidateIndex: number
  auroc: number
  aurocStd: number
  f1: number
  f1Std: number
  macroF1: number
  auprc: number
  mcc: number
  brierScore: number
  logLoss: number
  foldCount: number
}

export const classical = classicalJson as {
  headline: ClassicalHeadline[]
  pooled: ClassicalPooled[]
  perSplit: ClassicalPerSplit[]
  tierCounts: { tier: string; candidateFoldEvaluations: number }[]
  totalCandidateFoldEvaluations: number
  earlierRandomForest: {
    label: string
    split: string
    model: string
    representation: string
    candidateIndex: number
    f1: number
    f1Std: number
    auroc: number
    aurocStd: number
    scope: string
    source: string
  }
  scope: { procedure: string; selection: string; caveats: string[] }
  source: string
}

/* ------------------------------------------------------------------ */
/* Ablation                                                           */
/* ------------------------------------------------------------------ */

export interface AblationComparison {
  model: string
  baseRepresentation: string
  baseAuroc: number
  combinedRepresentation: string
  combinedAuroc: number
  aurocImprovement: number
  baseF1: number
  combinedF1: number
  qmOnlyAuroc: number
  qmOnlyF1: number
}

export const ablation = ablationJson as unknown as {
  rows: ClassicalPerSplit[]
  perFold: Record<string, unknown>[]
  comparisons: AblationComparison[]
  scope: { split: string; note: string; source: string }
}

/* ------------------------------------------------------------------ */
/* Quantum                                                            */
/* ------------------------------------------------------------------ */

export interface QuantumRun {
  config: string
  seed: number
  stage: string
  readout: string
  loss: string
  perturbation: string
  lockedAuroc: number
  lockedF1: number
  fixedF1: number
  lockedThreshold: number
  finalTrainLoss: number
  meanGradientNorm: number
  runtimeSeconds: number
}

export interface MatchedControl {
  model: string
  representation: string
  nFeatures: number
  f1: number
  macroF1: number
  precision: number
  recall: number
  mcc: number
  auroc: number
  auprc: number
}

export const quantum = quantumJson as {
  framework: { name: string; version: string; environment: string }
  architecture: { stage: string; detail: string }[]
  gates: { name: string; detail: string }[]
  history: {
    previous: { label: string; f1: number; auroc: number; note: string }
    current: {
      label: string
      config: string
      seed: number
      f1: number
      auroc: number
      precision: number
      recall: number
      mcc: number
      auprc: number
      macroF1: number
      lockedThreshold: number
      qubits: number
      layers: number
      reUploads: number
      note: string
    }
    bestAuroc: {
      label: string
      auroc: number
      config: string
      seed: number
      note: string
    }
  }
  corrections: { number: number; title: string; detail: string }[]
  cohort: {
    train: number
    validation: number
    split: string
    status: string
    note: string
  }
  matchedControls: MatchedControl[]
  architectures: {
    config: string
    stage: string
    readout: string
    loss: string
    optimiser: string
    learningRate: number
    reuploads: number
    qubits: number
    runs: number
    meanAuroc: number
    meanF1: number
  }[]
  regimes: {
    regime: string
    runs: number
    meanAuroc: number
    meanF1: number
  }[]
  runs: QuantumRun[]
  negativeResults: string[]
  hasReport: boolean
  source: string
}

/* ------------------------------------------------------------------ */
/* Perturbation                                                       */
/* ------------------------------------------------------------------ */

export interface NoiseRow {
  channel: string
  probability: number
  auroc: number
  aurocDrop: number
  baselineAuroc?: number
}

export const perturbation = perturbationJson as {
  mechanisms: { name: string; detail: string }[]
  consistencyPenalty: string
  trainingRegimes: { regime: string; auroc: number; f1: number; note: string }[]
  parameterByScale: {
    scale: string
    meanAbsoluteProbabilityChange: number
    maxAbsoluteProbabilityChange: number
    baselineAuroc: number
    /** Only measured at the baseline scale; null elsewhere. */
    spsaCosineSimilarity: number | null
    /** Only measured at the baseline scale; null elsewhere. */
    spsaRelativeError: number | null
    rows: number
  }[]
  inputByScale: {
    scale: string
    meanAbsoluteProbabilityChange: number
    maxAbsoluteProbabilityChange: number
    baselineAuroc: number
    rows: number
  }[]
  inputToParameterRatio: number
  noise: {
    maxAbsAurocEffect: number
    channels: string[]
    rows: number
    note: string
  }
  conclusion: string
  source: string
}

/* ------------------------------------------------------------------ */
/* Kernel                                                             */
/* ------------------------------------------------------------------ */

export const kernel = kernelJson as {
  kernels: {
    kernel: string
    splits: string[]
    meanAuroc: number
    meanF1: number
    runs: number
    qubits: string[]
    featureMaps: string[]
  }[]
  status: string
  statusNote: string
  relationship: string
  knownDefect: string
  source: string
}

/* ------------------------------------------------------------------ */
/* Reports                                                            */
/* ------------------------------------------------------------------ */

export interface ReportEntry {
  title: string
  path: string
  kind: string
  description: string
  sizeBytes: number
  available: boolean
}

export interface DocEntry {
  title: string
  path: string
  description: string
}

export const reports = reportsJson as {
  reports: ReportEntry[]
  docs: DocEntry[]
  note: string
}

/* ------------------------------------------------------------------ */
/* Molecule gallery                                                   */
/* ------------------------------------------------------------------ */

export interface GalleryMolecule {
  id: string
  origId: string
  smiles: string
  inputSmiles: string
  inchikey: string
  parentKey: string
  scaffold: string
  label: 0 | 1
  acyclic: boolean
  formula: string
  numAtoms: number
  numHeavyAtoms: number
  numRings: number
  numRotatableBonds: number
  descriptors: Record<string, number>
  svgFile: string
}

export interface Gallery {
  source: {
    dataset: string
    curatedFile: string
    curatedRows: number
    license: string
    citation: string
    doi: string
    activityRule: string
  }
  selection: {
    seed: number
    blockers: number
    nonBlockers: number
    method: string
    note: string
  }
  molecules: GalleryMolecule[]
}

/**
 * The gallery is served from `public/molecules/gallery.json` rather than
 * imported, because the accompanying SVG depictions are separate static
 * assets. It is fetched lazily by the molecule explorer.
 */
export async function loadGallery(signal?: AbortSignal): Promise<Gallery> {
  const response = await fetch(`${import.meta.env.BASE_URL}molecules/gallery.json`, {
    signal,
  })
  if (!response.ok) {
    throw new Error(
      `Could not load the molecule gallery (HTTP ${response.status}). The generated gallery is missing; run scripts/build_molecule_gallery.py.`,
    )
  }
  return (await response.json()) as Gallery
}
