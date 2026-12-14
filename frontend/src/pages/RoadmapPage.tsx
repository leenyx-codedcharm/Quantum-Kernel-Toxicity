import { Link } from 'react-router-dom'

import { PageHeader } from '@/components/Layout'
import { Badge, Card, Grid, ScopeNote, Section, Timeline } from '@/components/ui'

interface RoadmapEntry {
  title: string
  detail: string
  state: 'done' | 'partial' | 'pending'
  /** Where to read more, if there is a page for it. */
  link?: { label: string; to: string }
}

const COMPLETED: RoadmapEntry[] = [
  {
    title: 'Dataset curation and identity audits',
    detail:
      '13,445 raw records standardised, de-duplicated at five identity levels, conflicting-label groups removed, and reduced to 10,824 curated molecules.',
    state: 'done',
    link: { label: 'Dataset & Curation', to: '/dataset' },
  },
  {
    title: 'Five frozen scaffold-disjoint splits',
    detail:
      'Scaffold r0 through r4, created once and frozen. Molecules sharing a scaffold never straddle a partition.',
    state: 'done',
    link: { label: 'Dataset & Curation', to: '/dataset' },
  },
  {
    title: 'Classical model benchmarking',
    detail:
      '2,263 candidate-fold evaluations across four tiers covering nine model families, with the candidate selection rule fixed in advance.',
    state: 'done',
    link: { label: 'Classical ML', to: '/classical' },
  },
  {
    title: 'Molecular feature engineering',
    detail:
      'Seven representations including GFN2-xTB quantum-chemical descriptors, with all learned preprocessing confined to the training partition.',
    state: 'done',
    link: { label: 'Molecular Features', to: '/features' },
  },
  {
    title: 'VQC experiments',
    detail:
      'A PennyLane hybrid VQC built, trained and screened over multiple architectures, readouts, learning rates and seeds.',
    state: 'done',
    link: { label: 'Quantum ML', to: '/quantum' },
  },
  {
    title: 'VQC architecture correction',
    detail:
      'Four corrections applied: multi-projection encoding, quantum features inside the differentiated objective, a refitted closed-form readout head, and training-side OOF threshold locking.',
    state: 'done',
    link: { label: 'Quantum ML', to: '/quantum' },
  },
  {
    title: 'Perturbation and noise experiments',
    detail:
      'Parameter, input, perturbation-aware and shot-matched noise studies, including the correction of a mismatched noise baseline.',
    state: 'done',
    link: { label: 'Perturbation Research', to: '/perturbation' },
  },
]

const REMAINING: RoadmapEntry[] = [
  {
    title: 'VQC confirmation across five scaffolds',
    detail:
      'The current VQC result comes from a single development cohort on one split. Running the selected configuration across all five frozen splits is the single most important outstanding step.',
    state: 'partial',
    link: { label: 'Quantum ML', to: '/quantum' },
  },
  {
    title: 'Full quantum kernel benchmark',
    detail:
      'Only the classical RBF reference kernel has a complete five-split result. The fidelity kernel benchmark needs the same treatment before the two can be compared.',
    state: 'partial',
    link: { label: 'Quantum Kernel', to: '/kernel' },
  },
  {
    title: 'Remaining feature ablations',
    detail:
      'Tier 4 covers one split and two models. MACCS in isolation, the pairwise combinations and the full seven-representation sweep have not been run.',
    state: 'partial',
    link: { label: 'Classical ML', to: '/classical' },
  },
  {
    title: 'Quantum-classical ensemble',
    detail:
      'Whether combining a quantum kernel with a classical model beats either component. The component results are not yet strong enough to motivate the run.',
    state: 'pending',
  },
  {
    title: 'Paired statistical comparisons',
    detail:
      'DeLong tests for correlated AUROC and scaffold-level bootstrap intervals, so that differences between models can be reported with an uncertainty rather than as a bare ordering.',
    state: 'pending',
  },
  {
    title: 'Locked final test evaluation',
    detail:
      'The frozen test partitions have never been read. The model selection lock exists, so the final evaluation is a matter of running it once, not of choosing anything.',
    state: 'pending',
  },
  {
    title: 'Independent external validation',
    detail:
      'The external hERG cohort available to this project overlaps heavily with the benchmark set — roughly 74.7% identity overlap and 82 label conflicts — so it does not constitute independent validation. A genuinely independent cohort would be needed.',
    state: 'pending',
  },
]

export default function RoadmapPage() {
  return (
    <>
      <PageHeader
        index="10"
        title="Research Roadmap"
        description="Completed work, work in progress, and the experiments still required before any test-partition claim."
      />

      <Section
        title="Completed"
        lede="These have run, and their results are committed to the repository."
      >
        <Card>
          <Timeline items={COMPLETED} />
        </Card>
      </Section>

      <Section
        title="Remaining"
        lede="Partial means a result exists for part of the intended scope. Pending means the work has not been run."
      >
        <Card>
          <Timeline items={REMAINING} />
        </Card>
      </Section>

      <Section title="Status of each remaining item">
        <Grid variant="auto-lg">
          {REMAINING.map((entry) => (
            <Card
              key={entry.title}
              title={entry.title}
              actions={
                <Badge tone={entry.state === 'partial' ? 'butter' : 'neutral'}>
                  {entry.state === 'partial' ? 'Partial' : 'Not run'}
                </Badge>
              }
            >
              <p className="text-secondary" style={{ margin: '0 0 var(--sp-3)', fontSize: '0.875rem', lineHeight: 1.7 }}>
                {entry.detail}
              </p>
              {entry.link && (
                <Link to={entry.link.to} className="button button--sm">
                  {entry.link.label}
                </Link>
              )}
            </Card>
          ))}
        </Grid>
      </Section>

      <Section title="The order that matters">
        <Card>
          <ScopeNote>
            <strong>The final test evaluation is last on purpose.</strong> Running the test
            partition before the remaining work is finished would consume the one partition
            that cannot be re-drawn, on configurations that are still changing. The model
            selection lock already exists, so the evaluation can be run once the selection
            has stopped moving.
          </ScopeNote>
          <div style={{ marginTop: 'var(--sp-4)' }}>
            <ol style={{ margin: 0, paddingLeft: '1.2rem', color: 'var(--text-secondary)', fontSize: '0.875rem', lineHeight: 1.8 }}>
              <li>Confirm the VQC configuration across all five frozen splits.</li>
              <li>Complete the fidelity kernel benchmark on the same five splits.</li>
              <li>Finish the feature ablations so the representation choice is settled.</li>
              <li>Run the quantum-classical ensemble, if the component results justify it.</li>
              <li>Compute paired statistical comparisons for every headline claim.</li>
              <li>Run the locked final test evaluation, once.</li>
            </ol>
          </div>
        </Card>
      </Section>
    </>
  )
}
