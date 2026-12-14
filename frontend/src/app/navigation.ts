/**
 * The eleven pages of the research platform.
 *
 * This module is the single source of truth for the site map: the router, the
 * sidebar, the mobile drawer and the breadcrumb trail are all derived from
 * `PAGES`. Adding a page here means adding it in exactly one place.
 */

export interface PageDefinition {
  /** Stable route path, also the browser URL. */
  readonly path: string
  /** Zero-padded index used in navigation labels and the breadcrumb. */
  readonly index: string
  /** Short navigation label. */
  readonly label: string
  /** Full page title, used in the header and the document title. */
  readonly title: string
  /** One-line description shown under the page title. */
  readonly description: string
  /** Icon name from lucide-react. */
  readonly icon: string
}

export const PAGES: readonly PageDefinition[] = [
  {
    path: '/',
    index: '01',
    label: 'Overview',
    title: 'Overview',
    description:
      'What this project studies, which experiments have been completed, and what remains open.',
    icon: 'LayoutDashboard',
  },
  {
    path: '/dataset',
    index: '02',
    label: 'Dataset & Curation',
    title: 'Dataset & Curation',
    description:
      'How 13,445 raw records become a curated, identity-resolved, scaffold-split molecular dataset.',
    icon: 'Database',
  },
  {
    path: '/features',
    index: '03',
    label: 'Molecular Features',
    title: 'Molecular Features',
    description:
      'Seven molecular representations, the quantum-chemical descriptors, and the preprocessing policy.',
    icon: 'Fingerprint',
  },
  {
    path: '/classical',
    index: '04',
    label: 'Classical ML',
    title: 'Classical Machine Learning',
    description:
      'Nine model families benchmarked under scaffold-grouped cross-validation on the frozen splits.',
    icon: 'BarChart3',
  },
  {
    path: '/quantum',
    index: '05',
    label: 'Quantum ML',
    title: 'Quantum Machine Learning',
    description:
      'A PennyLane hybrid VQC, the four corrections that rescued it, and the current development-cohort results.',
    icon: 'Atom',
  },
  {
    path: '/perturbation',
    index: '06',
    label: 'Perturbation Research',
    title: 'Perturbation & Robustness Research',
    description:
      'Parameter, input, perturbation-aware and noise experiments, including the shot-matched noise baseline.',
    icon: 'Waves',
  },
  {
    path: '/kernel',
    index: '07',
    label: 'Quantum Kernel',
    title: 'Quantum Kernel',
    description:
      'Fidelity kernels over molecular feature maps, their relationship to Tanimoto-SVM, and their current status.',
    icon: 'Grid3x3',
  },
  {
    path: '/graph',
    index: '08',
    label: 'Knowledge Graph',
    title: 'Research Knowledge Graph',
    description:
      'An interactive map of how the dataset, molecular features, models and quantum circuits relate.',
    icon: 'Share2',
  },
  {
    path: '/comparison',
    index: '09',
    label: 'Benchmark Comparison',
    title: 'Classical vs Quantum Comparison',
    description:
      'The broad benchmark and the matched 512/869 development cohort, reported side by side.',
    icon: 'GitCompare',
  },
  {
    path: '/roadmap',
    index: '10',
    label: 'Research Roadmap',
    title: 'Research Roadmap',
    description:
      'Completed work, work in progress, and the experiments still required before any test-partition claim.',
    icon: 'Route',
  },
  {
    path: '/reports',
    index: '11',
    label: 'Publications & Reports',
    title: 'Publications & Reports',
    description:
      'Every report, protocol document and result table committed to the repository.',
    icon: 'FileText',
  },
]

export const PAGE_BY_PATH: ReadonlyMap<string, PageDefinition> = new Map(
  PAGES.map((page) => [page.path, page]),
)

/** Look up a page by the path of the current location. */
export function findPage(pathname: string): PageDefinition | undefined {
  if (PAGE_BY_PATH.has(pathname)) return PAGE_BY_PATH.get(pathname)
  // Nested paths fall back to the closest ancestor page.
  const candidates = PAGES.filter((page) => page.path !== '/' && pathname.startsWith(page.path))
  return candidates.sort((a, b) => b.path.length - a.path.length)[0]
}
