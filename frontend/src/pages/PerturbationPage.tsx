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
  Card,
  DataTable,
  DefinitionList,
  Grid,
  ScopeNote,
  Section,
  StatTile,
  fmt4,
} from '@/components/ui'
import { perturbation } from '@/data'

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

export default function PerturbationPage() {
  const regimes = perturbation.trainingRegimes
  const none = regimes.find((r) => r.regime === 'none')

  const regimeChart = regimes.map((regime) => ({
    name: regime.regime,
    'Positive F1': Number(regime.f1.toFixed(4)),
    AUROC: Number(regime.auroc.toFixed(4)),
    fill:
      regime.regime === 'none'
        ? 'var(--sage)'
        : regime.regime === 'aware'
          ? 'var(--lavender)'
          : 'var(--peach)',
  }))

  return (
    <>
      <PageHeader
        index="06"
        title="Perturbation & Robustness Research"
        description="Parameter, input, perturbation-aware and noise experiments, including the shot-matched noise baseline."
      />

      <Section
        title="The question"
        lede="Does perturbing the circuit — or training it to tolerate perturbation — make the quantum model more robust without costing accuracy?"
      >
        <ScopeNote>{perturbation.conclusion}</ScopeNote>
      </Section>

      <Section title="Four mechanisms">
        <Grid variant="2">
          {perturbation.mechanisms.map((mechanism, index) => (
            <Card key={mechanism.name} title={`${index + 1}. ${mechanism.name}`}>
              <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.7 }}>
                {mechanism.detail}
              </p>
            </Card>
          ))}
        </Grid>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <Card title="Consistency penalty">
            <p
              className="mono-value"
              style={{
                margin: 0,
                fontSize: '0.8125rem',
                background: 'var(--surface-sunken)',
                border: '1px solid var(--border-soft)',
                borderRadius: 'var(--radius-sm)',
                padding: 'var(--sp-3) var(--sp-4)',
                overflowX: 'auto',
              }}
            >
              {perturbation.consistencyPenalty}
            </p>
            <p className="text-secondary" style={{ margin: 'var(--sp-4) 0 0', fontSize: '0.875rem', lineHeight: 1.7 }}>
              The penalty ties the clean and perturbed losses together so the optimiser
              prefers solutions whose predictions do not move much under perturbation.
            </p>
          </Card>
        </div>
      </Section>

      <Section
        title="Training regimes"
        lede="Each regime was run over the same seeds on the same cohort."
      >
        <Grid variant="2">
          <Card title="Positive F1 by regime" subtitle="The AUROC for each regime is in the table alongside.">
            <div className="chart-frame">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={regimeChart} margin={{ left: -12, right: 12 }}>
                  <CartesianGrid strokeDasharray="2 4" stroke="var(--border-soft)" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 10, fill: 'var(--text-secondary)' }} stroke="var(--border)" />
                  <YAxis
                    domain={[0, 1]}
                    tick={{ fontSize: 10, fill: 'var(--text-muted)' }}
                    stroke="var(--border)"
                  />
                  <Tooltip content={<ChartTooltip />} cursor={{ fill: 'var(--surface-sunken)' }} />
                  <Bar dataKey="Positive F1" radius={[2, 2, 0, 0]} barSize={44}>
                    {regimeChart.map((entry) => (
                      <Cell key={entry.name} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card title="The numbers">
            <DataTable
              caption="AUROC and positive F1 for each training regime"
              columns={[
                { key: 'regime', header: 'Regime', render: (row) => row.regime },
                { key: 'auroc', header: 'AUROC', numeric: true, render: (row) => fmt4(row.auroc) },
                { key: 'f1', header: 'Positive F1', numeric: true, render: (row) => fmt4(row.f1) },
                { key: 'note', header: 'Condition', render: (row) => <span className="text-secondary">{row.note}</span> },
              ]}
              rows={regimes}
              rowKey={(row) => row.regime}
            />
            <div style={{ marginTop: 'var(--sp-4)' }}>
              <ScopeNote tone="info">
                Every perturbed regime scores <strong>below</strong> the unperturbed baseline —
                {fmt4(none?.f1 ?? 0)} positive F1 and {fmt4(none?.auroc ?? 0)} AUROC.
                Perturbation-aware training was intended to help, and in this configuration it
                hurt on both metrics.
              </ScopeNote>
            </div>
          </Card>
        </Grid>
      </Section>

      <Section
        title="Parameter versus input perturbation"
        lede="How far does a prediction move when the circuit's parameters are perturbed, compared with when the input molecule is perturbed?"
      >
        <Grid variant="2">
          <Card title="Parameter perturbation by scale" flush>
            <DataTable
              caption="Probability change under parameter perturbation at each scale"
              columns={[
                {
                  key: 'scale',
                  header: 'Scale',
                  render: (row) => <code>{row.scale || 'baseline'}</code>,
                },
                {
                  key: 'mean',
                  header: 'Mean |Δp|',
                  numeric: true,
                  render: (row) => row.meanAbsoluteProbabilityChange.toFixed(6),
                },
                {
                  key: 'max',
                  header: 'Max |Δp|',
                  numeric: true,
                  render: (row) => row.maxAbsoluteProbabilityChange.toFixed(6),
                },
                {
                  key: 'cos',
                  header: 'SPSA cos. sim.',
                  numeric: true,
                  render: (row) =>
                    row.spsaCosineSimilarity === null ? '—' : row.spsaCosineSimilarity.toFixed(4),
                },
                {
                  key: 'relerr',
                  header: 'SPSA rel. error',
                  numeric: true,
                  render: (row) =>
                    row.spsaRelativeError === null ? '—' : row.spsaRelativeError.toFixed(4),
                },
              ]}
              rows={perturbation.parameterByScale}
              rowKey={(row) => `param-${row.scale}`}
            />
          </Card>

          <Card title="Input perturbation by scale" flush>
            <DataTable
              caption="Probability change under input perturbation at each scale"
              columns={[
                { key: 'scale', header: 'Scale', render: (row) => <code>{row.scale}</code> },
                {
                  key: 'mean',
                  header: 'Mean |Δp|',
                  numeric: true,
                  render: (row) => row.meanAbsoluteProbabilityChange.toFixed(6),
                },
                {
                  key: 'max',
                  header: 'Max |Δp|',
                  numeric: true,
                  render: (row) => row.maxAbsoluteProbabilityChange.toFixed(6),
                },
                { key: 'auroc', header: 'Baseline AUROC', numeric: true, render: (row) => fmt4(row.baselineAuroc) },
              ]}
              rows={perturbation.inputByScale}
              rowKey={(row) => `input-${row.scale}`}
            />
          </Card>
        </Grid>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <Card title="The finding">
            <Grid variant="2">
              <StatTile
                label="Input-to-parameter ratio"
                value={`${perturbation.inputToParameterRatio.toFixed(2)}×`}
                tone="peach"
                note="Larger probability change under input perturbation than under parameter perturbation."
              />
              <StatTile
                label="Maximum measured noise AUROC effect"
                value={fmt4(perturbation.noise.maxAbsAurocEffect)}
                tone="butter"
                note={`Shot-matched baseline over ${perturbation.noise.rows} runs.`}
              />
            </Grid>
            <p className="text-secondary" style={{ margin: 'var(--sp-4) 0 0', fontSize: '0.875rem', lineHeight: 1.7 }}>
              The circuit is far more sensitive to a change in the molecule than to a change in
              its own parameters. That is a statement about where the model's fragility lives,
              not about whether perturbation training works.
            </p>
          </Card>
        </div>
      </Section>

      <Section
        title="Noise channels"
        lede="Three noise channels were measured against a shot-matched reference."
      >
        <Card title="Shot-matched noise baseline">
          <DefinitionList
            items={[
              { term: 'Channels', definition: perturbation.noise.channels.join(', ') },
              { term: 'Runs', definition: String(perturbation.noise.rows) },
              {
                term: 'Max |ΔAUROC|',
                definition: (
                  <strong>{fmt4(perturbation.noise.maxAbsAurocEffect)}</strong>
                ),
              },
              { term: 'Why shot-matched', definition: perturbation.noise.note },
            ]}
          />
          <div style={{ marginTop: 'var(--sp-4)' }}>
            <ScopeNote tone="success">
              <strong>The measurement itself was corrected.</strong> An earlier version of this
              experiment compared an analytic baseline against a shot-based perturbed run. That
              mismatch produced a flat, artificially large AUROC drop of 0.021. The reference is
              now the same device, the same shot count and the same measurement path with noise
              probability zero. The maximum measured effect is{' '}
              {fmt4(perturbation.noise.maxAbsAurocEffect)}.
            </ScopeNote>
          </div>
        </Card>
      </Section>

      <Section title="Source">
        <Card>
          <DefinitionList items={[{ term: 'Perturbation results', definition: <code>{perturbation.source}</code> }]} />
        </Card>
      </Section>
    </>
  )
}
