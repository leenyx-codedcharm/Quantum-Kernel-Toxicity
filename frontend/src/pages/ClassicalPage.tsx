import { useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { PageHeader } from '@/components/Layout'
import {
  Badge,
  Card,
  DataTable,
  DefinitionList,
  Grid,
  ScopeNote,
  Section,
  StatTile,
  fmt4,
  fmtMeanStd,
} from '@/components/ui'
import { ablation, classical } from '@/data'

const MODEL_TONE: Record<string, string> = {
  random_forest: 'var(--sage)',
  extra_trees: 'var(--sage)',
  lightgbm: 'var(--sage)',
  tanimoto_svm: 'var(--peach)',
  gradient_boosting: 'var(--peach)',
  mlp: 'var(--lavender)',
  logistic_regression: 'var(--lavender)',
  svm_rbf: 'var(--lavender)',
  class_prior: 'var(--butter)',
}

function modelLabel(model: string): string {
  return model.replace(/_/g, ' ')
}

function ChartTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean
  payload?: { name?: string; value?: number; color?: string; payload?: { split?: string } }[]
  label?: string
}) {
  if (!active || !payload?.length) return null
  return (
    <div className="chart-tooltip">
      <p className="chart-tooltip__label">{label}</p>
      {payload.map((entry) => (
        <p className="chart-tooltip__row" key={entry.name}>
          <span>{entry.name}</span>
          <span>{typeof entry.value === 'number' ? entry.value.toFixed(4) : entry.value}</span>
        </p>
      ))}
    </div>
  )
}

export default function ClassicalPage() {
  const [view, setView] = useState<'headline' | 'pooled'>('headline')

  const headlineByF1 = useMemo(
    () => [...classical.headline].sort((a, b) => b.f1 - a.f1),
    [],
  )
  const headlineByAuroc = useMemo(
    () => [...classical.headline].sort((a, b) => b.auroc - a.auroc),
    [],
  )
  const pooled = useMemo(
    () => [...classical.pooled].sort((a, b) => b.meanAuroc - a.meanAuroc),
    [],
  )

  const f1Chart = headlineByF1.map((row) => ({
    name: modelLabel(row.model),
    'Positive F1': Number(row.f1.toFixed(4)),
    split: row.split,
    fill: MODEL_TONE[row.model] ?? 'var(--blue)',
  }))

  const aurocChart = headlineByAuroc.map((row) => ({
    name: modelLabel(row.model),
    AUROC: Number(row.auroc.toFixed(4)),
    split: row.split,
    fill: MODEL_TONE[row.model] ?? 'var(--blue)',
  }))

  const earlier = classical.earlierRandomForest

  return (
    <>
      <PageHeader
        index="04"
        title="Classical Machine Learning"
        description="Nine model families benchmarked under scaffold-grouped cross-validation on the frozen splits."
      />

      <Section
        title="The benchmark"
        lede="Candidate configurations were evaluated under five-fold StratifiedGroupKFold inside each frozen training partition, with scaffold groups kept intact across folds."
      >
        <Grid variant="auto">
          <StatTile
            label="Candidate-fold evaluations"
            value={classical.totalCandidateFoldEvaluations.toLocaleString()}
            tone="sage"
            note="Summed across all four benchmark tiers."
          />
          <StatTile
            label="Best positive F1"
            value={fmt4(Math.max(...classical.headline.map((r) => r.f1)))}
            tone="sage"
            note="Best candidate configuration on its named split."
          />
          <StatTile
            label="Best AUROC"
            value={fmt4(Math.max(...classical.headline.map((r) => r.auroc)))}
            tone="sage"
            note="Best candidate configuration on its named split."
          />
          <StatTile
            label="Model families"
            value={classical.headline.length}
            tone="plain"
            note="Plus the class-prior baseline."
          />
        </Grid>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <Grid variant="4">
            {classical.tierCounts.map((tier) => (
              <Card key={tier.tier}>
                <p className="stat__label">{tier.tier.replace(/_/g, ' ')}</p>
                <p className="stat__value stat__value--sm">
                  {tier.candidateFoldEvaluations.toLocaleString()}
                </p>
                <p className="stat__note">candidate-fold evaluations</p>
              </Card>
            ))}
          </Grid>
        </div>
      </Section>

      <Section
        title="Model comparison"
        lede="Two views of the same data. The per-split view shows the best candidate for each model on the split it was measured on. The pooled view averages the same runs across all five partitions."
      >
        <Card
          title="Switch between per-split and pooled results"
          actions={
            <div className="segmented" role="group" aria-label="Result view">
              <button
                type="button"
                className={`segmented__option${view === 'headline' ? ' is-active' : ''}`}
                onClick={() => setView('headline')}
                aria-pressed={view === 'headline'}
              >
                Per split
              </button>
              <button
                type="button"
                className={`segmented__option${view === 'pooled' ? ' is-active' : ''}`}
                onClick={() => setView('pooled')}
                aria-pressed={view === 'pooled'}
              >
                Pooled over 5 partitions
              </button>
            </div>
          }
          flush
          footer={
            view === 'headline' ? (
              <>
                Each row is one model’s best candidate configuration on the split named in the
                row. Source: <code>{classical.source}</code>
              </>
            ) : (
              <>
                Mean over all five frozen partitions, computed from the same per-fold rows.
                Source: <code>{classical.source}</code>
              </>
            )
          }
        >
          {view === 'headline' ? (
            <DataTable
              caption="Best candidate per model, with the split it was measured on"
              columns={[
                {
                  key: 'model',
                  header: 'Model',
                  render: (row) => (
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.5rem' }}>
                      <span
                        aria-hidden="true"
                        style={{
                          width: 9,
                          height: 9,
                          borderRadius: '50%',
                          background: MODEL_TONE[row.model] ?? 'var(--blue)',
                          border: '1px solid var(--border-strong)',
                        }}
                      />
                      {modelLabel(row.model)}
                    </span>
                  ),
                },
                { key: 'split', header: 'Split', render: (row) => <code>{row.split}</code> },
                { key: 'rep', header: 'Representation', render: (row) => <code>{row.representation}</code> },
                { key: 'f1', header: 'Positive F1', numeric: true, render: (row) => fmt4(row.f1) },
                { key: 'f1std', header: 'F1 s.d.', numeric: true, render: (row) => fmt4(row.f1Std) },
                { key: 'auroc', header: 'AUROC', numeric: true, render: (row) => fmt4(row.auroc) },
                { key: 'aurocstd', header: 'AUROC s.d.', numeric: true, render: (row) => fmt4(row.aurocStd) },
                { key: 'macro', header: 'Macro F1', numeric: true, render: (row) => fmt4(row.macroF1) },
                { key: 'auprc', header: 'AUPRC', numeric: true, render: (row) => fmt4(row.auprc) },
                { key: 'mcc', header: 'MCC', numeric: true, render: (row) => fmt4(row.mcc) },
                { key: 'folds', header: 'Folds', numeric: true, render: (row) => row.foldCount },
              ]}
              rows={classical.headline}
              rowKey={(row) => `${row.model}-${row.split}-${row.candidateIndex}`}
              highlight={(row) => row.model === 'random_forest'}
            />
          ) : (
            <DataTable
              caption="Mean metrics pooled over the five frozen partitions"
              columns={[
                {
                  key: 'model',
                  header: 'Model',
                  render: (row) => (
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.5rem' }}>
                      <span
                        aria-hidden="true"
                        style={{
                          width: 9,
                          height: 9,
                          borderRadius: '50%',
                          background: MODEL_TONE[row.model] ?? 'var(--blue)',
                          border: '1px solid var(--border-strong)',
                        }}
                      />
                      {modelLabel(row.model)}
                    </span>
                  ),
                },
                { key: 'rep', header: 'Representation', render: (row) => <code>{row.representation}</code> },
                { key: 'auroc', header: 'Mean AUROC', numeric: true, render: (row) => fmt4(row.meanAuroc) },
                { key: 'spread', header: 'AUROC spread', numeric: true, render: (row) => fmt4(row.aurocSpread) },
                { key: 'f1', header: 'Mean F1', numeric: true, render: (row) => fmt4(row.meanF1) },
                { key: 'parts', header: 'Partitions', numeric: true, render: (row) => row.partitions },
              ]}
              rows={pooled}
              rowKey={(row) => row.model}
            />
          )}
        </Card>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <ScopeNote>
            <strong>Per-split and pooled figures are not interchangeable.</strong> A per-split
            row is the best candidate found on that split, so it is a selection maximum. The
            pooled row averages the same runs across partitions. Neither is a five-scaffold
            mean of independent replicates — the splits share molecules and are not
            statistically independent of one another.
          </ScopeNote>
        </div>
      </Section>

      <Section title="Rankings">
        <Grid variant="2">
          <Card title="Positive F1 ranking" subtitle="Best candidate per model, per split">
            <div className="chart-frame">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={f1Chart} layout="vertical" margin={{ left: 8, right: 16 }}>
                  <CartesianGrid strokeDasharray="2 4" stroke="var(--border-soft)" horizontal={false} />
                  <XAxis
                    type="number"
                    domain={[0, 1]}
                    tick={{ fontSize: 10, fill: 'var(--text-muted)' }}
                    stroke="var(--border)"
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={118}
                    tick={{ fontSize: 10, fill: 'var(--text-secondary)' }}
                    stroke="var(--border)"
                  />
                  <Tooltip content={<ChartTooltip />} cursor={{ fill: 'var(--surface-sunken)' }} />
                  <Bar dataKey="Positive F1" radius={[0, 2, 2, 0]} barSize={16}>
                    {f1Chart.map((entry) => (
                      <Cell key={entry.name} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card title="AUROC ranking" subtitle="Best candidate per model, per split">
            <div className="chart-frame">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={aurocChart} layout="vertical" margin={{ left: 8, right: 16 }}>
                  <CartesianGrid strokeDasharray="2 4" stroke="var(--border-soft)" horizontal={false} />
                  <XAxis
                    type="number"
                    domain={[0, 1]}
                    tick={{ fontSize: 10, fill: 'var(--text-muted)' }}
                    stroke="var(--border)"
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={118}
                    tick={{ fontSize: 10, fill: 'var(--text-secondary)' }}
                    stroke="var(--border)"
                  />
                  <Tooltip content={<ChartTooltip />} cursor={{ fill: 'var(--surface-sunken)' }} />
                  <Bar dataKey="AUROC" radius={[0, 2, 2, 0]} barSize={16}>
                    {aurocChart.map((entry) => (
                      <Cell key={entry.name} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </Grid>
      </Section>

      <Section
        title="The earlier Random Forest benchmark"
        lede="A separate, earlier benchmark run exists alongside the current one. The two used different evaluation procedures and their numbers are not comparable."
      >
        <Grid variant="2">
          <Card title="Earlier Random Forest result">
            <Grid variant="2">
              <StatTile label="Positive F1" value={fmtMeanStd(earlier.f1, earlier.f1Std)} tone="sage" small />
              <StatTile label="AUROC" value={fmtMeanStd(earlier.auroc, earlier.aurocStd)} tone="sage" small />
            </Grid>
            <div style={{ marginTop: 'var(--sp-4)' }}>
              <DefinitionList
                items={[
                  { term: 'Split', definition: <code>{earlier.split}</code> },
                  { term: 'Representation', definition: <code>{earlier.representation}</code> },
                  { term: 'Candidate', definition: `Index ${earlier.candidateIndex}` },
                  { term: 'Scope', definition: earlier.scope },
                  { term: 'Source', definition: <code>{earlier.source}</code> },
                ]}
              />
            </div>
          </Card>

          <Card title="Why the two benchmarks differ">
            <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.7 }}>
              The earlier benchmark was a single run over one frozen partition, reported as a
              mean and standard deviation across its inner folds. The current benchmark sweeps
              candidate configurations across all five frozen partitions and selects the best
              candidate per model by mean grouped-CV AUROC.
            </p>
            <p className="text-secondary" style={{ margin: 'var(--sp-3) 0 0', fontSize: '0.875rem', lineHeight: 1.7 }}>
              The earlier figure of 0.7630 ± 0.0158 therefore sits above the current
              per-split Random Forest figure of {fmt4(classical.headline.find((r) => r.model === 'random_forest')?.f1 ?? 0)}.
              That is a difference in procedure, not evidence that the current model is worse.
              The numbers are reported side by side and never averaged.
            </p>
            <div style={{ marginTop: 'var(--sp-4)' }}>
              <Badge tone="butter">Different procedures — do not compare directly</Badge>
            </div>
          </Card>
        </Grid>
      </Section>

      <Section
        title="Feature ablation"
        lede="Adding the quantum-chemical block to the fingerprint improves both tree ensembles, while the quantum block alone performs close to chance."
      >
        <Card
          title="ECFP4 versus ECFP4 + RDKit 2D + QM7"
          subtitle={ablation.scope.note}
          flush
          footer={<>Source: <code>{ablation.scope.source}</code></>}
        >
          <DataTable
            caption="Feature ablation AUROC comparison"
            columns={[
              { key: 'model', header: 'Model', render: (row) => modelLabel(row.model) },
              { key: 'base', header: 'ECFP4 AUROC', numeric: true, render: (row) => fmt4(row.baseAuroc) },
              {
                key: 'combined',
                header: 'ECFP4+RDKit+QM7 AUROC',
                numeric: true,
                render: (row) => fmt4(row.combinedAuroc),
              },
              {
                key: 'improvement',
                header: 'AUROC change',
                numeric: true,
                render: (row) => (
                  <span className="metric-positive">+{fmt4(row.aurocImprovement)}</span>
                ),
              },
              { key: 'qmonly', header: 'QM7 alone AUROC', numeric: true, render: (row) => fmt4(row.qmOnlyAuroc) },
            ]}
            rows={ablation.comparisons}
            rowKey={(row) => row.model}
          />
        </Card>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <ScopeNote>
            <strong>This ablation is partial.</strong> Tier 4 covers only{' '}
            <code>{ablation.scope.split}</code> and only the models shown above. The remaining
            feature ablations — MACCS in isolation, the pairwise combinations, and the full
            seven-representation sweep — have not been run. No AUROC is shown for them.
          </ScopeNote>
        </div>
      </Section>

      <Section title="What was and was not evaluated">
        <Grid variant="2">
          <Card title="Evaluation procedure">
            <DefinitionList
              items={[
                { term: 'Cross-validation', definition: classical.scope.procedure },
                { term: 'Selection', definition: classical.scope.selection },
              ]}
            />
          </Card>
          <Card title="Known gaps">
            <ul style={{ margin: 0, paddingLeft: '1.1rem', color: 'var(--text-secondary)', fontSize: '0.875rem', lineHeight: 1.7 }}>
              {classical.scope.caveats.map((caveat, index) => (
                <li key={index}>{caveat}</li>
              ))}
            </ul>
          </Card>
        </Grid>
      </Section>
    </>
  )
}
