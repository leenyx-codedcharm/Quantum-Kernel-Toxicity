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
} from '@/components/ui'
import { quantum } from '@/data'

function ChartTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean
  payload?: { name?: string; value?: number }[]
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

export default function QuantumPage() {
  const { previous, current, bestAuroc } = quantum.history

  const beforeAfter = [
    { stage: 'Previous VQC', 'Positive F1': previous.f1, AUROC: previous.auroc, tone: 'var(--butter)' },
    { stage: 'Optimised VQC', 'Positive F1': current.f1, AUROC: current.auroc, tone: 'var(--lavender)' },
  ]

  const architectureChart = [...quantum.architectures]
    .sort((a, b) => b.meanAuroc - a.meanAuroc)
    .map((row) => ({
      name: row.config.replace(/^A\d+_/, '').replace(/_/g, ' '),
      'Mean AUROC': Number(row.meanAuroc.toFixed(4)),
      'Mean F1': Number(row.meanF1.toFixed(4)),
      config: row.config,
      runs: row.runs,
    }))

  return (
    <>
      <PageHeader
        index="05"
        title="Quantum Machine Learning"
        description="A PennyLane hybrid VQC, the four corrections that rescued it, and the current development-cohort results."
      />

      <Section title="Framework">
        <Grid variant="auto">
          <StatTile label="Framework" value={quantum.framework.name} tone="lavender" note={`Version ${quantum.framework.version}`} />
          <StatTile
            label="Latest optimised VQC F1"
            value={fmt4(current.f1)}
            tone="lavender"
            note={`Seed ${current.seed}, ${current.qubits} qubits, ${current.layers} layers.`}
          />
          <StatTile
            label="Latest optimised VQC AUROC"
            value={fmt4(current.auroc)}
            tone="lavender"
            note="Same fit as the F1 figure above."
          />
          <StatTile
            label="Best VQC AUROC across seeds"
            value={fmt4(bestAuroc.auroc)}
            tone="lavender"
            note={`Seed ${bestAuroc.seed} — a different fit.`}
          />
        </Grid>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <ScopeNote>
            <strong>Development-cohort results.</strong> These figures come from the{' '}
            {quantum.cohort.train}-molecule training cohort and the {quantum.cohort.validation}-molecule
            validation cohort on <code>{quantum.cohort.split}</code>. {quantum.cohort.note}{' '}
            <strong>They are not final test performance.</strong>
          </ScopeNote>
        </div>
      </Section>

      <Section
        title="Circuit architecture"
        lede="Eight stages carry a molecule from a fingerprint to a binary hERG prediction."
      >
        <Card flush>
          <DataTable
            caption="The eight stages of the hybrid VQC pipeline"
            columns={[
              { key: 'n', header: '#', width: '3ch', render: (_row, i) => <span className="data-table__rank">{i + 1}</span> },
              { key: 'stage', header: 'Stage', render: (row) => <strong>{row.stage}</strong> },
              { key: 'detail', header: 'What happens', render: (row) => <span className="text-secondary">{row.detail}</span> },
            ]}
            rows={quantum.architecture}
            rowKey={(row) => row.stage}
          />
        </Card>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <Card title="Gates and components">
            <DefinitionList
              items={quantum.gates.map((gate) => ({ term: gate.name, definition: gate.detail }))}
            />
          </Card>
        </div>
      </Section>

      <Section
        title="The four corrections"
        lede="The first version of the circuit did not learn. Four architectural changes fixed it, in this order."
      >
        <Grid variant="2">
          {quantum.corrections.map((correction) => (
            <Card
              key={correction.number}
              title={`${correction.number}. ${correction.title}`}
              subtitle={correction.number === 4 ? 'Threshold locking' : 'Architecture'}
            >
              <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.7 }}>
                {correction.detail}
              </p>
            </Card>
          ))}
        </Grid>
      </Section>

      <Section
        title="Before and after"
        lede="The same task, the same cohort, before and after the corrections were applied."
      >
        <Grid variant="2">
          <Card title="Positive F1 and AUROC, before and after">
            <div className="chart-frame chart-frame--tall">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={beforeAfter} margin={{ left: -12, right: 12 }}>
                  <CartesianGrid strokeDasharray="2 4" stroke="var(--border-soft)" vertical={false} />
                  <XAxis dataKey="stage" tick={{ fontSize: 10, fill: 'var(--text-secondary)' }} stroke="var(--border)" />
                  <YAxis
                    domain={[0, 1]}
                    tick={{ fontSize: 10, fill: 'var(--text-muted)' }}
                    stroke="var(--border)"
                  />
                  <Tooltip content={<ChartTooltip />} cursor={{ fill: 'var(--surface-sunken)' }} />
                  <Bar dataKey="Positive F1" radius={[2, 2, 0, 0]} barSize={34}>
                    {beforeAfter.map((entry) => (
                      <Cell key={entry.stage} fill={entry.tone} />
                    ))}
                  </Bar>
                  <Bar dataKey="AUROC" radius={[2, 2, 0, 0]} barSize={34}>
                    {beforeAfter.map((entry) => (
                      <Cell key={entry.stage} fill="var(--blue)" />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card title="The two configurations compared">
            <DefinitionList
              items={[
                {
                  term: 'Previous',
                  definition: (
                    <>
                      F1 <strong>{fmt4(previous.f1)}</strong>, AUROC{' '}
                      <strong>{fmt4(previous.auroc)}</strong>. {previous.note}
                    </>
                  ),
                },
                {
                  term: 'Optimised',
                  definition: (
                    <>
                      F1 <strong>{fmt4(current.f1)}</strong>, AUROC{' '}
                      <strong>{fmt4(current.auroc)}</strong>. Configuration{' '}
                      <code>{current.config}</code>, seed {current.seed}. {current.note}
                    </>
                  ),
                },
                {
                  term: 'Best AUROC',
                  definition: (
                    <>
                      <strong>{fmt4(bestAuroc.auroc)}</strong> from configuration{' '}
                      <code>{bestAuroc.config}</code>, seed {bestAuroc.seed}. {bestAuroc.note}
                    </>
                  ),
                },
              ]}
            />
            <div style={{ marginTop: 'var(--sp-4)' }}>
              <ScopeNote>
                <strong>The two seeds are different fits.</strong> The best-F1 run uses seed{' '}
                {current.seed}; the best-AUROC run uses seed {bestAuroc.seed}. Reporting a
                single “best VQC” number combining them would overstate the result.
              </ScopeNote>
            </div>
          </Card>
        </Grid>
      </Section>

      <Section title="Latest optimised VQC, full metrics">
        <Grid variant="2">
          <Card title="Configuration and metrics">
            <DefinitionList
              items={[
                { term: 'Configuration', definition: <code>{current.config}</code> },
                { term: 'Seed', definition: String(current.seed) },
                { term: 'Qubits', definition: String(current.qubits) },
                { term: 'Layers', definition: String(current.layers) },
                { term: 'Re-uploads', definition: String(current.reUploads) },
                { term: 'Locked threshold', definition: fmt4(current.lockedThreshold) },
                { term: 'Positive F1', definition: fmt4(current.f1) },
                { term: 'Macro F1', definition: fmt4(current.macroF1) },
                { term: 'Precision', definition: fmt4(current.precision) },
                { term: 'Recall', definition: fmt4(current.recall) },
                { term: 'MCC', definition: fmt4(current.mcc) },
                { term: 'AUROC', definition: fmt4(current.auroc) },
                { term: 'AUPRC', definition: fmt4(current.auprc) },
              ]}
            />
          </Card>

          <Card title="Readout comparison" subtitle="Mean over the seeds run for each architecture">
            <div className="chart-frame chart-frame--tall">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={architectureChart} margin={{ left: -12, right: 12 }}>
                  <CartesianGrid strokeDasharray="2 4" stroke="var(--border-soft)" vertical={false} />
                  <XAxis
                    dataKey="name"
                    angle={-32}
                    textAnchor="end"
                    height={78}
                    tick={{ fontSize: 9, fill: 'var(--text-secondary)' }}
                    stroke="var(--border)"
                  />
                  <YAxis
                    domain={[0, 1]}
                    tick={{ fontSize: 10, fill: 'var(--text-muted)' }}
                    stroke="var(--border)"
                  />
                  <Tooltip content={<ChartTooltip />} cursor={{ fill: 'var(--surface-sunken)' }} />
                  <Bar dataKey="Mean AUROC" fill="var(--lavender)" radius={[2, 2, 0, 0]} barSize={22} />
                  <Bar dataKey="Mean F1" fill="var(--peach)" radius={[2, 2, 0, 0]} barSize={22} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </Grid>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <Card
            title="All completed runs"
            subtitle="Every run in the optimisation experiment that completed successfully."
            flush
            footer={<>Source: <code>{quantum.source}</code></>}
          >
            <DataTable
              caption="All completed VQC runs with their locked-threshold metrics"
              columns={[
                { key: 'config', header: 'Configuration', render: (row) => <code>{row.config}</code> },
                { key: 'seed', header: 'Seed', numeric: true, render: (row) => String(row.seed) },
                { key: 'stage', header: 'Stage', render: (row) => row.stage },
                { key: 'readout', header: 'Readout', render: (row) => row.readout },
                { key: 'perturbation', header: 'Perturbation', render: (row) => row.perturbation },
                { key: 'auroc', header: 'Locked AUROC', numeric: true, render: (row) => fmt4(row.lockedAuroc) },
                { key: 'f1', header: 'Locked F1', numeric: true, render: (row) => fmt4(row.lockedF1) },
                { key: 'fixed', header: 'Fixed-0.5 F1', numeric: true, render: (row) => fmt4(row.fixedF1) },
                { key: 'threshold', header: 'Threshold', numeric: true, render: (row) => fmt4(row.lockedThreshold) },
                { key: 'loss', header: 'Train loss', numeric: true, render: (row) => fmt4(row.finalTrainLoss) },
                { key: 'grad', header: 'Mean |∇|', numeric: true, render: (row) => fmt4(row.meanGradientNorm) },
                { key: 'runtime', header: 'Runtime (s)', numeric: true, render: (row) => row.runtimeSeconds.toFixed(1) },
              ]}
              rows={quantum.runs}
              rowKey={(row) => `${row.config}-${row.seed}-${row.stage}-${row.perturbation}`}
              highlight={(row) => row.config === current.config && row.seed === current.seed}
            />
          </Card>
        </div>
      </Section>

      <Section title="Negative results">
        <Card subtitle="Things that were tried and did not work. They are reported because they constrain the design.">
          <ul style={{ margin: 0, paddingLeft: '1.1rem', color: 'var(--text-secondary)', fontSize: '0.875rem', lineHeight: 1.75 }}>
            {quantum.negativeResults.map((result, index) => (
              <li key={index}>{result}</li>
            ))}
          </ul>
        </Card>
      </Section>

      <Section title="Training regimes">
        <Card
          title="Mean metrics per perturbation regime"
          subtitle="The regime column is expanded on the Perturbation Research page."
          flush
        >
          <DataTable
            caption="Mean AUROC and F1 for each perturbation regime"
            columns={[
              { key: 'regime', header: 'Regime', render: (row) => row.regime },
              { key: 'runs', header: 'Runs', numeric: true, render: (row) => row.runs },
              { key: 'auroc', header: 'Mean AUROC', numeric: true, render: (row) => fmt4(row.meanAuroc) },
              { key: 'f1', header: 'Mean F1', numeric: true, render: (row) => fmt4(row.meanF1) },
            ]}
            rows={quantum.regimes}
            rowKey={(row) => row.regime}
          />
        </Card>
      </Section>

      <Section title="How to read these numbers">
        <Grid variant="2">
          <Card>
            <div style={{ marginBottom: 'var(--sp-3)' }}>
              <Badge tone="lavender">Development cohort</Badge>
            </div>
            <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.7 }}>
              The {quantum.cohort.validation}-molecule validation set was used to select the
              configuration, the seed and the threshold. Any metric computed on it is therefore
              optimistic. It is a screening result, not a held-out evaluation.
            </p>
          </Card>
          <Card>
            <div style={{ marginBottom: 'var(--sp-3)' }}>
              <Badge tone="butter">Not a superiority claim</Badge>
            </div>
            <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.7 }}>
              The quantum arm has not been shown to outperform the classical models. On the
              matched cohort its AUROC is below every classical control, and its F1 advantage
              depends on threshold-selection parity that has not been verified. The full
              comparison is on the Benchmark Comparison page.
            </p>
          </Card>
        </Grid>
      </Section>
    </>
  )
}
