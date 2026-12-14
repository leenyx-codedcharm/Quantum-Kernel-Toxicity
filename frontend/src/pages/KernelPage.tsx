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
import { kernel } from '@/data'

export default function KernelPage() {
  const classicalRbf = kernel.kernels.find((k) => k.kernel === 'classical_rbf')
  const fidelity = kernel.kernels.filter((k) => k.kernel !== 'classical_rbf')

  return (
    <>
      <PageHeader
        index="07"
        title="Quantum Kernel"
        description="Fidelity kernels over molecular feature maps, their relationship to Tanimoto-SVM, and their current status."
      />

      <Section
        title="Status"
        lede="The quantum kernel track is the least complete part of this project. That is stated rather than hidden."
      >
        <ScopeNote tone="info">
          <strong>{kernel.status.toUpperCase()}.</strong> {kernel.statusNote}
        </ScopeNote>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <Grid variant="auto">
            <StatTile
              label="Complete kernel benchmarks"
              value={kernel.kernels.filter((k) => k.splits.length === 5).length}
              tone="sage"
              note="Kernels with a result on all five frozen splits."
            />
            <StatTile
              label="Classical RBF reference AUROC"
              value={classicalRbf ? fmt4(classicalRbf.meanAuroc) : '—'}
              tone="sage"
              note="Five splits, mean AUROC."
            />
            <StatTile
              label="Classical RBF reference F1"
              value={classicalRbf ? fmt4(classicalRbf.meanF1) : '—'}
              tone="sage"
              note="Five splits, mean positive F1."
            />
          </Grid>
        </div>
      </Section>

      <Section
        title="The fidelity-kernel idea"
        lede="A quantum kernel measures how similar two molecules are by preparing their feature states and taking the fidelity of the resulting quantum states."
      >
        <Card>
          <p
            className="mono-value"
            style={{
              margin: '0 0 var(--sp-4)',
              fontSize: '0.8125rem',
              background: 'var(--surface-sunken)',
              border: '1px solid var(--border-soft)',
              borderRadius: 'var(--radius-sm)',
              padding: 'var(--sp-3) var(--sp-4)',
              overflowX: 'auto',
            }}
          >
            K(x, x′) = |⟨ψ(x) | ψ(x′)⟩|²
          </p>
          <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.75 }}>
            {kernel.relationship}
          </p>
        </Card>
      </Section>

      <Section
        title="Relationship to Tanimoto-SVM"
        lede="The classical reference this work is measured against, and why it is a strong baseline."
      >
        <Card>
          <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.75 }}>
            A Tanimoto kernel and a fidelity kernel are structurally similar: both define a
            similarity between molecules and feed it to a support-vector machine. The
            difference is how the similarity is computed — one from fingerprint bit overlap,
            the other from quantum state overlap. Because the fingerprint overlap is already
            a strong chemical-similarity measure, a fidelity kernel has to beat a well-tuned
            SVM on the same data to justify the quantum implementation. That is the bar the
            incomplete benchmark is meant to clear.
          </p>
        </Card>
      </Section>

      <Section
        title="Kernel results"
        lede="Only kernels with a complete five-split result are reported as complete."
      >
        <Card
          title="Benchmarked kernels"
          flush
          footer={<>Source: <code>{kernel.source}</code></>}
        >
          <DataTable
            caption="Kernel benchmark results by kernel type"
            columns={[
              { key: 'kernel', header: 'Kernel', render: (row) => <code>{row.kernel}</code> },
              { key: 'splits', header: 'Splits', render: (row) => row.splits.join(', ') },
              { key: 'runs', header: 'Runs', numeric: true, render: (row) => row.runs },
              { key: 'auroc', header: 'Mean AUROC', numeric: true, render: (row) => fmt4(row.meanAuroc) },
              { key: 'f1', header: 'Mean F1', numeric: true, render: (row) => fmt4(row.meanF1) },
              { key: 'qubits', header: 'Qubits', render: (row) => row.qubits.join(', ') },
              { key: 'maps', header: 'Feature maps', render: (row) => row.featureMaps.join(', ') },
            ]}
            rows={kernel.kernels}
            rowKey={(row) => row.kernel}
          />
        </Card>

        {fidelity.length > 0 && (
          <div style={{ marginTop: 'var(--sp-4)' }}>
            <ScopeNote>
              <strong>Fidelity-kernel rows are partial.</strong> Where a fidelity kernel appears
              above with fewer than five splits, that is the actual scope of the measurement.
              No number is extrapolated to the missing splits.
            </ScopeNote>
          </div>
        )}
      </Section>

      <Section
        title="A known defect that was found and fixed"
        lede="The quantum kernel track produced an early result that looked like a failure, and the cause turned out to be an encoding bug rather than a limitation of quantum kernels."
      >
        <Card>
          <ScopeNote tone="info">{kernel.knownDefect}</ScopeNote>
          <div style={{ marginTop: 'var(--sp-4)' }}>
            <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.75 }}>
              The fix — a random projection of the fingerprint before amplitude encoding —
              restores a Tanimoto-level AUROC to the quantum kernel. The lesson carried into
              the VQC work was that a quantum model measuring at the base rate is usually
              measuring an encoding bug, not a fundamental limit.
            </p>
          </div>
        </Card>
      </Section>

      <Section title="What remains">
        <Card>
          <div style={{ marginBottom: 'var(--sp-3)' }}>
            <Badge tone="butter">Incomplete</Badge>
          </div>
          <DefinitionList
            items={[
              {
                term: 'Full fidelity-kernel sweep',
                definition:
                  'Every fidelity-kernel configuration run across all five frozen splits, so it can be compared with the classical RBF reference on equal footing.',
              },
              {
                term: 'Qubit-count scaling',
                definition:
                  'How the fidelity kernel behaves as the number of qubits and the feature map complexity increase.',
              },
              {
                term: 'Quantum-classical ensemble',
                definition:
                  'Whether a quantum kernel combined with a classical model beats either alone. Not run.',
              },
            ]}
          />
        </Card>
      </Section>
    </>
  )
}
