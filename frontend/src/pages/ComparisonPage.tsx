import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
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
  Section,
  fmt4,
} from '@/components/ui'
import { classical, quantum } from '@/data'

function ChartTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean
  payload?: { name?: string; value?: number; color?: string }[]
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

export default function ComparisonPage() {
  const vqc = quantum.history.current
  const rf = classical.headline.find((row) => row.model === 'random_forest')

  /**
   * The matched-cohort controls are recorded once per feature representation.
   * The headline comparison uses the full ECFP4 fingerprint controls, which are
   * the ones cited alongside the VQC; the reduced ANOVA-8 feature controls are
   * kept as a separate, clearly-labelled group.
   */
  const ecfpControls = quantum.matchedControls.filter((c) => c.representation === 'ecfp4_2048')
  const anovaControls = quantum.matchedControls.filter((c) => c.representation === 'anova_8d')

  const control = (model: string) =>
    ecfpControls.find((c) => c.model === model) ??
    quantum.matchedControls.find((c) => c.model === model)

  const broad = [
    {
      name: 'Random Forest',
      'Positive F1': rf ? Number(rf.f1.toFixed(4)) : 0,
      AUROC: rf ? Number(rf.auroc.toFixed(4)) : 0,
      tone: 'var(--sage)',
    },
    {
      name: 'Latest optimised VQC',
      'Positive F1': vqc.f1,
      AUROC: vqc.auroc,
      tone: 'var(--lavender)',
    },
  ]

  const matched = [
    {
      name: 'VQC',
      'Positive F1': vqc.f1,
      AUROC: vqc.auroc,
      representation: 'multi_projected_8d',
      tone: 'var(--lavender)',
    },
    ...ecfpControls.map((entry) => ({
      name: entry.model.replace(/_/g, ' '),
      'Positive F1': Number(entry.f1.toFixed(4)),
      AUROC: Number(entry.auroc.toFixed(4)),
      representation: entry.representation,
      tone: 'var(--sage)',
    })),
  ]

  const sortedMatched = [...matched].sort((a, b) => b.AUROC - a.AUROC)

  return (
    <>
      <PageHeader
        index="09"
        title="Classical vs Quantum Comparison"
        description="The broad benchmark and the matched 512/869 development cohort, reported side by side."
      />

      <Section
        title="Two comparisons, kept apart"
        lede="The two tables below use different data and different procedures. They are not alternatives to each other and their numbers are never mixed."
      >
        <Grid variant="2">
          <Card title="A. Broad classical benchmark">
            <p className="text-secondary" style={{ margin: '0 0 var(--sp-4)', fontSize: '0.875rem', lineHeight: 1.7 }}>
              The strongest classical model from the full benchmark against the latest
              optimised VQC. These come from different evaluation procedures, so this table
              establishes rough parity of interest, not a controlled comparison.
            </p>
            <DefinitionList
              items={[
                {
                  term: 'Random Forest',
                  definition: rf
                    ? `F1 ${fmt4(rf.f1)}, AUROC ${fmt4(rf.auroc)} — best candidate on ${rf.split}.`
                    : '—',
                },
                {
                  term: 'Latest optimised VQC',
                  definition: `F1 ${fmt4(vqc.f1)}, AUROC ${fmt4(vqc.auroc)} — ${quantum.cohort.train}/${quantum.cohort.validation} development cohort on ${quantum.cohort.split}.`,
                },
              ]}
            />
          </Card>

          <Card title="B. Matched 512/869 cohort">
            <p className="text-secondary" style={{ margin: '0 0 var(--sp-4)', fontSize: '0.875rem', lineHeight: 1.7 }}>
              Every model below was trained on the same {quantum.cohort.train} molecules and
              evaluated on the same {quantum.cohort.validation} molecules. This is the
              controlled comparison.
            </p>
            <DefinitionList
              items={[
                { term: 'Training molecules', definition: String(quantum.cohort.train) },
                { term: 'Validation molecules', definition: String(quantum.cohort.validation) },
                { term: 'Split', definition: <code>{quantum.cohort.split}</code> },
                { term: 'Status', definition: quantum.cohort.status },
              ]}
            />
          </Card>
        </Grid>
      </Section>

      <Section
        title="Matched cohort, all models"
        lede="The VQC and the classical controls on the same data. The headline comparison uses the full-fingerprint controls; the reduced-feature controls are listed separately below."
      >
        <Card
          title="Positive F1 and AUROC on the matched cohort"
          subtitle="Classically trained controls are shown in sage; the quantum model in lavender."
          flush
          footer={<>Source: <code>{quantum.source}</code></>}
        >
          <DataTable
            caption="The VQC and the ECFP4 classical controls on the matched 512/869 development cohort"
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
                        background: row.tone,
                        border: '1px solid var(--border-strong)',
                      }}
                    />
                    {row.name}
                  </span>
                ),
              },
              {
                key: 'rep',
                header: 'Representation',
                render: (row) => <code>{row.representation}</code>,
              },
              { key: 'f1', header: 'Positive F1', numeric: true, render: (row) => fmt4(row['Positive F1']) },
              { key: 'auroc', header: 'AUROC', numeric: true, render: (row) => fmt4(row.AUROC) },
            ]}
            rows={sortedMatched}
            rowKey={(row) => row.name}
            highlight={(row) => row.name === 'VQC'}
          />
        </Card>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <Card
            title="Additional controls on the reduced 8-feature representation"
            subtitle="The same models trained on the ANOVA-selected 8-dimensional block. These are a stricter test than the full-fingerprint controls."
            flush
          >
            <DataTable
              caption="Classical controls trained on the ANOVA 8-feature representation"
              columns={[
                { key: 'model', header: 'Model', render: (row) => row.model.replace(/_/g, ' ') },
                { key: 'rep', header: 'Representation', render: (row) => <code>{row.representation}</code> },
                { key: 'f1', header: 'Positive F1', numeric: true, render: (row) => fmt4(row.f1) },
                { key: 'auroc', header: 'AUROC', numeric: true, render: (row) => fmt4(row.auroc) },
                { key: 'mcc', header: 'MCC', numeric: true, render: (row) => fmt4(row.mcc) },
              ]}
              rows={anovaControls}
              rowKey={(row) => `${row.model}-${row.representation}`}
            />
          </Card>
        </div>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <Grid variant="2">
            <Card title="AUROC on the matched cohort">
              <div className="chart-frame chart-frame--tall">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={sortedMatched} margin={{ left: -12, right: 12 }}>
                    <CartesianGrid strokeDasharray="2 4" stroke="var(--border-soft)" vertical={false} />
                    <XAxis
                      dataKey="name"
                      angle={-34}
                      textAnchor="end"
                      height={96}
                      tick={{ fontSize: 9, fill: 'var(--text-secondary)' }}
                      stroke="var(--border)"
                    />
                    <YAxis
                      domain={[0, 1]}
                      tick={{ fontSize: 10, fill: 'var(--text-muted)' }}
                      stroke="var(--border)"
                    />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: 'var(--surface-sunken)' }} />
                    <Bar dataKey="AUROC" radius={[2, 2, 0, 0]} barSize={26}>
                      {sortedMatched.map((entry) => (
                        <Cell key={entry.name} fill={entry.tone} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card title="What the comparison shows">
              <ul style={{ margin: 0, paddingLeft: '1.1rem', color: 'var(--text-secondary)', fontSize: '0.875rem', lineHeight: 1.75 }}>
                <li>
                  The VQC reaches the <strong>highest reported positive F1</strong> in this
                  development cohort ({fmt4(vqc.f1)}), ahead of LightGBM at{' '}
                  {fmt4(control('lightgbm')?.f1 ?? 0)} and Logistic Regression at{' '}
                  {fmt4(control('logistic_regression')?.f1 ?? 0)}.
                </li>
                <li>
                  Its AUROC is <strong>lower than every classical control</strong>. The best
                  classical AUROC here is {fmt4(control('random_forest')?.auroc ?? 0)} for
                  Random Forest.
                </li>
                <li>
                  The VQC&apos;s threshold was selected using training-side scaffold-grouped
                  out-of-fold predictions. Whether the classical controls used the same
                  threshold-selection procedure has not been verified, so the F1 advantage is
                  <strong> not a like-for-like win</strong>.
                </li>
                <li>
                  All models shown here were trained on {quantum.cohort.train} molecules and
                  scored on {quantum.cohort.validation}. This is a development cohort, not a
                  test partition.
                </li>
              </ul>
            </Card>
          </Grid>
        </div>
      </Section>

      <Section title="The broad comparison, visually">
        <Card title="Strongest classical model versus the latest optimised VQC">
          <div className="chart-frame chart-frame--tall">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={broad} margin={{ left: -12, right: 12 }}>
                <CartesianGrid strokeDasharray="2 4" stroke="var(--border-soft)" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: 'var(--text-secondary)' }} stroke="var(--border)" />
                <YAxis
                  domain={[0, 1]}
                  tick={{ fontSize: 10, fill: 'var(--text-muted)' }}
                  stroke="var(--border)"
                />
                <Tooltip content={<ChartTooltip />} cursor={{ fill: 'var(--surface-sunken)' }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="Positive F1" radius={[2, 2, 0, 0]} barSize={48}>
                  {broad.map((entry) => (
                    <Cell key={entry.name} fill={entry.tone} />
                  ))}
                </Bar>
                <Bar dataKey="AUROC" radius={[2, 2, 0, 0]} barSize={48}>
                  {broad.map((entry) => (
                    <Cell key={entry.name} fill="var(--blue)" />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </Section>

      <Section title="How to read this honestly">
        <Grid variant="2">
          <Card>
            <div style={{ marginBottom: 'var(--sp-3)' }}>
              <Badge tone="sage">What is established</Badge>
            </div>
            <ul style={{ margin: 0, paddingLeft: '1.1rem', color: 'var(--text-secondary)', fontSize: '0.875rem', lineHeight: 1.75 }}>
              <li>Classical models are strong on this task, reaching AUROC above 0.85 on their best split.</li>
              <li>
                The corrected VQC learned the task: F1 rose from {fmt4(quantum.history.previous.f1)}{' '}
                to {fmt4(vqc.f1)}.
              </li>
              <li>
                On the matched cohort, the VQC&apos;s ranking depends on the metric — first on
                positive F1, last on AUROC.
              </li>
            </ul>
          </Card>

          <Card>
            <div style={{ marginBottom: 'var(--sp-3)' }}>
              <Badge tone="butter">What is not established</Badge>
            </div>
            <ul style={{ margin: 0, paddingLeft: '1.1rem', color: 'var(--text-secondary)', fontSize: '0.875rem', lineHeight: 1.75 }}>
              <li>That quantum learning improves toxicity prediction. It has not been shown.</li>
              <li>
                That the F1 advantage is real: threshold-selection parity between the quantum
                and classical arms has not been verified.
              </li>
              <li>
                That any of these numbers hold on a held-out test partition. None have been
                measured there.
              </li>
            </ul>
          </Card>
        </Grid>
      </Section>
    </>
  )
}
