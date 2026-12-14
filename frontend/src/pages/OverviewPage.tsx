import { Link } from 'react-router-dom'
import { ArrowRight, CheckCircle2, CircleDashed, Clock } from 'lucide-react'

import { PageHeader } from '@/components/Layout'
import {
  Card,
  DataTable,
  DefinitionList,
  Grid,
  ScopeNote,
  Section,
  StatTile,
  Timeline,
  fmt4,
} from '@/components/ui'
import { classical, dataset, quantum } from '@/data'

interface TimelineEntry {
  title: string
  detail: string
  state: 'done' | 'partial' | 'pending'
}

const TIMELINE: TimelineEntry[] = [
  {
    title: 'Dataset curation and identity audit',
    detail:
      '13,445 raw records parsed, standardised, de-duplicated at five identity levels and reduced to 10,824 curated molecules with conflicting-label groups removed.',
    state: 'done',
  },
  {
    title: 'Five frozen scaffold-disjoint splits',
    detail:
      'Scaffold r0 through r4, each with a training, validation and test partition. Molecules sharing a Bemis-Murcko scaffold never straddle a partition.',
    state: 'done',
  },
  {
    title: 'Classical model benchmarking',
    detail:
      '2,263 candidate-fold evaluations across four tiers covering nine model families and seven molecular representations, under scaffold-grouped cross-validation.',
    state: 'done',
  },
  {
    title: 'Molecular feature engineering',
    detail:
      'ECFP4 (2,048 bits), RDKit 2D (14 descriptors), MACCS (167 keys) and GFN2-xTB quantum-chemical descriptors (7), plus three combined representations.',
    state: 'done',
  },
  {
    title: 'VQC experiments and architecture correction',
    detail:
      'A PennyLane hybrid VQC rescued from base-rate collapse by four corrections; the latest run reaches F1 0.7063 and AUROC 0.6905 on the development cohort.',
    state: 'done',
  },
  {
    title: 'Perturbation and noise experiments',
    detail:
      'Parameter, input, perturbation-aware and shot-matched noise studies. Perturbation did not improve the tested configuration.',
    state: 'done',
  },
  {
    title: 'VQC confirmation across five scaffolds',
    detail:
      'The current VQC result is a single development cohort. Multi-scaffold, multi-seed confirmation has not been run.',
    state: 'partial',
  },
  {
    title: 'Full quantum kernel benchmark',
    detail:
      'Only the classical RBF reference kernel has a complete five-split result. The fidelity kernel benchmark remains incomplete.',
    state: 'partial',
  },
  {
    title: 'Quantum-classical ensemble',
    detail:
      'The ensemble track has not been run. The fidelity kernel and VQC results are not yet strong enough to motivate it.',
    state: 'pending',
  },
  {
    title: 'Paired statistical comparison and locked test evaluation',
    detail:
      'DeLong tests, scaffold bootstrap intervals and the final locked test-partition evaluation remain outstanding. No test-partition result is reported anywhere on this site.',
    state: 'pending',
  },
]

export default function OverviewPage() {
  const bestClassicalF1 = classical.headline.reduce((best, row) => (row.f1 > best.f1 ? row : best))
  const bestClassicalAuroc = classical.headline.reduce((best, row) =>
    row.auroc > best.auroc ? row : best,
  )
  const vqc = quantum.history.current
  const vqcBestAuroc = quantum.history.bestAuroc

  return (
    <>
      <PageHeader
        index="01"
        title="hERG Toxicity Prediction"
        description="Exploring classical and quantum machine learning for molecular toxicity prediction."
      />

      <Section
        title="What this project does"
        lede="This project uses cleaned hERG molecular data to predict possible channel blockers from chemical structure. It compares classical machine learning with PennyLane quantum models to investigate whether quantum learning can improve toxicity prediction."
      >
        <Grid variant="3">
          <Card title="The data" subtitle="hERG-Karim, curated and identity-resolved">
            <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem' }}>
              {dataset.counts.rawRecords.toLocaleString()} raw records are parsed with RDKit,
              standardised, checked for duplicate identity at five levels, and reduced to{' '}
              {dataset.counts.curatedMolecules.toLocaleString()} curated molecules assigned to
              five frozen scaffold-disjoint splits.
            </p>
          </Card>
          <Card title="The classical arm" subtitle="Nine model families, grouped cross-validation">
            <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem' }}>
              {classical.totalCandidateFoldEvaluations.toLocaleString()} candidate-fold
              evaluations compare tree ensembles, gradient boosting, kernel methods, neural
              networks and linear models across seven molecular representations.
            </p>
          </Card>
          <Card title="The quantum arm" subtitle="A hybrid VQC on PennyLane">
            <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem' }}>
              A {quantum.framework.version} variational quantum circuit takes projected
              molecular features, encodes them into four qubits, and passes the measurement
              through a classical readout head. Four architectural corrections were needed
              before it learned anything at all.
            </p>
          </Card>
        </Grid>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <ScopeNote tone="info">
            <strong>The honest summary:</strong> classical machine learning performs strongly
            on this task. The quantum arm improved dramatically once its architecture was
            corrected, but it has <em>not</em> been shown to outperform the classical models.
            The quantum kernel and hybrid-ensemble tracks are unfinished. Nothing on this site
            is a test-partition result.
          </ScopeNote>
        </div>
      </Section>

      <Section title="Headline figures">
        <Grid variant="auto">
          <StatTile
            label="Raw local records"
            value={dataset.counts.rawRecords.toLocaleString()}
            tone="sage"
            note="Rows in the TDC hERG_Karim table as distributed."
          />
          <StatTile
            label="Curated molecules"
            value={dataset.counts.curatedMolecules.toLocaleString()}
            tone="sage"
            note="After standardisation, identity resolution and label verification."
          />
          <StatTile
            label="Positive blockers"
            value={dataset.counts.blockers.toLocaleString()}
            tone="peach"
            note="Labelled hERG blockers in the curated dataset."
          />
          <StatTile
            label="Negative non-blockers"
            value={dataset.counts.nonBlockers.toLocaleString()}
            tone="blue"
            note="Labelled non-blockers in the curated dataset."
          />
          <StatTile
            label="Candidate-fold evaluations"
            value={classical.totalCandidateFoldEvaluations.toLocaleString()}
            tone="plain"
            note="Summed across the four benchmark tiers."
          />
          <StatTile
            label="Best classical positive F1"
            value={fmt4(bestClassicalF1.f1)}
            tone="sage"
            note={`${bestClassicalF1.model.replace(/_/g, ' ')}, ${bestClassicalF1.split}, ${bestClassicalF1.foldCount} inner folds.`}
          />
          <StatTile
            label="Best classical AUROC"
            value={fmt4(bestClassicalAuroc.auroc)}
            tone="sage"
            note={`${bestClassicalAuroc.model.replace(/_/g, ' ')}, ${bestClassicalAuroc.split}.`}
          />
          <StatTile
            label="Latest optimised VQC positive F1"
            value={fmt4(vqc.f1)}
            tone="lavender"
            note={`Seed ${vqc.seed}, configuration ${vqc.config}.`}
          />
          <StatTile
            label="Latest best-seed VQC AUROC"
            value={fmt4(vqcBestAuroc.auroc)}
            tone="lavender"
            note={`Seed ${vqcBestAuroc.seed} — a different seed from the best-F1 run.`}
          />
          <StatTile
            label="Best VQC AUROC across latest seeds"
            value={fmt4(vqcBestAuroc.auroc)}
            tone="lavender"
            note="Configuration A3_sigmoid_8d_lr0.1_r1, seed 20261201."
          />
        </Grid>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <ScopeNote>
            <strong>The best-F1 VQC seed and the best-AUROC VQC seed are different
            fits.</strong> The F1 figure comes from seed {vqc.seed}; the AUROC figure comes
            from seed {vqcBestAuroc.seed}. They are reported separately rather than combined
            into a single headline. All of these are development-cohort results on{' '}
            {quantum.cohort.split} — the {quantum.cohort.validation}-molecule validation
            partition is a development set, and no locked test-partition evaluation has been
            performed.
          </ScopeNote>
        </div>
      </Section>

      <Section
        title="Research progress"
        lede="Completed work is marked done, work with a partial result is marked partial, and work that has not been started is marked pending."
      >
        <Card>
          <Timeline items={TIMELINE} />
        </Card>
      </Section>

      <Section title="Classical benchmark, best candidate per model">
        <Card
          title="Latest completed classical benchmark"
          subtitle="Each row is the best candidate configuration for that model, on the split named in the row."
          flush
          footer={
            <>
              {classical.scope.procedure} {classical.scope.selection} Source:{' '}
              <code>{classical.source}</code>
            </>
          }
        >
          <DataTable
            caption="Best candidate configuration per model, with the split it was measured on"
            columns={[
              {
                key: 'model',
                header: 'Model',
                render: (row) => row.model.replace(/_/g, ' '),
              },
              {
                key: 'split',
                header: 'Split',
                render: (row) => <code>{row.split}</code>,
              },
              {
                key: 'f1',
                header: 'Positive F1',
                numeric: true,
                render: (row) => fmt4(row.f1),
              },
              {
                key: 'auroc',
                header: 'AUROC',
                numeric: true,
                render: (row) => fmt4(row.auroc),
              },
              {
                key: 'mcc',
                header: 'MCC',
                numeric: true,
                render: (row) => fmt4(row.mcc),
              },
            ]}
            rows={classical.headline}
            rowKey={(row) => `${row.model}-${row.split}-${row.candidateIndex}`}
          />
        </Card>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <ScopeNote>
            These are <strong>per-split</strong> figures, not five-scaffold means. The pooled
            means over all five partitions are reported separately on the{' '}
            <Link to="/classical">Classical ML</Link> page, and must not be mixed with the
            matched 512/869 development-cohort figures on the{' '}
            <Link to="/comparison">Benchmark Comparison</Link> page.
          </ScopeNote>
        </div>
      </Section>

      <Section title="Dataset at a glance">
        <Grid variant="2">
          <Card title="Dataset identity">
            <DefinitionList
              items={[
                { term: 'Name', definition: dataset.identity.name },
                { term: 'Source', definition: dataset.identity.source },
                { term: 'License', definition: dataset.identity.license },
                { term: 'Citation', definition: dataset.identity.citation },
                { term: 'DOI', definition: dataset.identity.doi },
                { term: 'Distinct scaffolds', definition: dataset.counts.scaffolds.toLocaleString() },
                { term: 'Acyclic molecules', definition: String(dataset.counts.acyclic) },
              ]}
            />
          </Card>

          <Card title="Activity labelling rule">
            <ScopeNote>
              <strong>Not verifiable from this repository.</strong> {dataset.activityRule.caveat}
            </ScopeNote>
            <div style={{ marginTop: 'var(--sp-4)' }}>
              <DefinitionList
                items={[
                  { term: 'Published threshold', definition: dataset.activityRule.threshold },
                  { term: 'Upstream wording', definition: dataset.activityRule.upstreamWording },
                  { term: 'Rule statement', definition: dataset.activityRule.statement },
                ]}
              />
            </div>
          </Card>
        </Grid>
      </Section>

      <Section title="Where to go next">
        <Grid variant="2">
          <Card title="Understand the data" subtitle="How 13,445 raw records become 10,824 curated molecules">
            <ul style={{ margin: 0, paddingLeft: '1.1rem', color: 'var(--text-secondary)', fontSize: '0.875rem', lineHeight: 1.7 }}>
              <li>
                <Link to="/dataset">Dataset &amp; Curation</Link> — the seven-stage pipeline, the
                eight columns, the five frozen splits.
              </li>
              <li>
                <Link to="/features">Molecular Features</Link> — the seven representations and the
                training-only preprocessing policy.
              </li>
            </ul>
          </Card>

          <Card title="Understand the results" subtitle="What was measured, and how">
            <ul style={{ margin: 0, paddingLeft: '1.1rem', color: 'var(--text-secondary)', fontSize: '0.875rem', lineHeight: 1.7 }}>
              <li>
                <Link to="/classical">Classical ML</Link> — nine model families, feature ablation,
                the earlier and latest benchmark.
              </li>
              <li>
                <Link to="/quantum">Quantum ML</Link> — the four corrections and the before/after
                comparison.
              </li>
              <li>
                <Link to="/graph">Knowledge Graph</Link> — an interactive map of how the dataset,
                features, models and circuits relate.
              </li>
            </ul>
          </Card>
        </Grid>
      </Section>

      <Section title="Evaluation scope legend">
        <Grid variant="3">
          <Card>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.5rem' }}>
              <CheckCircle2 size={16} strokeWidth={2} style={{ color: 'var(--accent-ink)' }} aria-hidden="true" />
              <strong style={{ fontSize: '0.875rem' }}>Completed</strong>
            </div>
            <p className="text-secondary" style={{ margin: 0, fontSize: '0.8125rem' }}>
              The experiment ran and its result is committed to the repository. The number can be
              traced to a file path.
            </p>
          </Card>
          <Card>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.5rem' }}>
              <Clock size={16} strokeWidth={2} style={{ color: 'var(--accent-ink-butter)' }} aria-hidden="true" />
              <strong style={{ fontSize: '0.875rem' }}>Partial</strong>
            </div>
            <p className="text-secondary" style={{ margin: 0, fontSize: '0.8125rem' }}>
              A result exists but covers only part of the intended scope — one split, one
              configuration or one cohort.
            </p>
          </Card>
          <Card>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.5rem' }}>
              <CircleDashed size={16} strokeWidth={2} style={{ color: 'var(--text-muted)' }} aria-hidden="true" />
              <strong style={{ fontSize: '0.875rem' }}>Not run</strong>
            </div>
            <p className="text-secondary" style={{ margin: 0, fontSize: '0.8125rem' }}>
              Planned but not executed. No number is reported for it anywhere on this site.
            </p>
          </Card>
        </Grid>
      </Section>

      <div style={{ marginTop: 'var(--sp-6)' }}>
        <Link to="/dataset" className="button button--primary">
          Start with the dataset
          <ArrowRight size={15} strokeWidth={2} aria-hidden="true" />
        </Link>
      </div>
    </>
  )
}
