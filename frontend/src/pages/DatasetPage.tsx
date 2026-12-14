import { PageHeader } from '@/components/Layout'
import { MoleculeExplorer } from '@/components/MoleculeExplorer'
import {
  Badge,
  Card,
  DataTable,
  DefinitionList,
  Grid,
  ScopeNote,
  Section,
  StatTile,
} from '@/components/ui'
import { dataset } from '@/data'

export default function DatasetPage() {
  const counts = dataset.counts

  return (
    <>
      <PageHeader
        index="02"
        title="Dataset & Curation"
        description="How 13,445 raw records become a curated, identity-resolved, scaffold-split molecular dataset."
      />

      <Section
        title="The dataset"
        lede={dataset.identity.citation}
      >
        <Grid variant="auto">
          <StatTile label="Raw records" value={counts.rawRecords.toLocaleString()} tone="sage" />
          <StatTile label="Curated molecules" value={counts.curatedMolecules.toLocaleString()} tone="sage" />
          <StatTile label="Positive blockers" value={counts.blockers.toLocaleString()} tone="peach" />
          <StatTile label="Negative non-blockers" value={counts.nonBlockers.toLocaleString()} tone="blue" />
          <StatTile label="Distinct scaffolds" value={counts.scaffolds.toLocaleString()} tone="plain" />
          <StatTile label="Acyclic molecules" value={counts.acyclic} tone="plain" note="No ring system, so no scaffold." />
        </Grid>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <Card title="Identity">
            <DefinitionList
              items={[
                { term: 'Name', definition: dataset.identity.name },
                { term: 'Source', definition: dataset.identity.source },
                { term: 'License', definition: dataset.identity.license },
                { term: 'DOI', definition: dataset.identity.doi },
                { term: 'Curated table', definition: <code>data/processed/herg_karim.csv</code> },
              ]}
            />
          </Card>
        </div>
      </Section>

      <Section
        title="Data cleaning flow"
        lede="Seven stages run in order. The row count and the number of records removed at each stage are taken from the committed cleaning report."
      >
        <Card flush>
          <DataTable
            caption="Cleaning stages in execution order with row counts"
            columns={[
              { key: 'n', header: '#', width: '3ch', render: (_row, i) => <span className="data-table__rank">{i + 1}</span> },
              { key: 'name', header: 'Stage', render: (row) => <strong>{row.name}</strong> },
              { key: 'rows', header: 'Rows remaining', numeric: true, render: (row) => row.rows.toLocaleString() },
              {
                key: 'removed',
                header: 'Removed here',
                numeric: true,
                render: (row) => (row.removed > 0 ? <span className="metric-negative">{row.removed.toLocaleString()}</span> : '0'),
              },
              { key: 'detail', header: 'What happens', render: (row) => <span className="text-secondary">{row.detail}</span> },
            ]}
            rows={dataset.stages}
            rowKey={(row) => row.id}
          />
        </Card>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <ScopeNote>
            <strong>On record-removal reasons.</strong> Only the removal counts that the committed
            cleaning report actually records are shown. No per-reason breakdown is presented for
            the difference between 13,445 and 10,824 beyond the identity-resolution stage,
            because the underlying artefacts do not attribute those 2,621 rows to individual
            sub-reasons.
          </ScopeNote>
        </div>
      </Section>

      <Section
        title="Structure standardisation"
        lede="Eight RDKit steps turn a raw SMILES string into a canonical, sanitised, identity-resolved structure."
      >
        <Card>
          <DefinitionList
            items={dataset.standardisationSteps.map((step) => ({
              term: step.step,
              definition: step.detail,
            }))}
          />
        </Card>
      </Section>

      <Section
        title="Identity and duplicate checks"
        lede="Duplicates are detected at five levels, from the exact input string through to the shared scaffold."
      >
        <Card
          title="Duplicate detection by level"
          subtitle="“Distinct” is the number of unique values at that level; “excess” is how many rows collapse once that level is used as the identity key."
          flush
        >
          <DataTable
            caption="Duplicate counts at each identity level"
            columns={[
              { key: 'level', header: 'Level', render: (row) => <code>{row.level}</code> },
              { key: 'distinct', header: 'Distinct values', numeric: true, render: (row) => row.distinct.toLocaleString() },
              { key: 'repeated', header: 'Repeated groups', numeric: true, render: (row) => row.repeated.toLocaleString() },
              { key: 'rows', header: 'Rows involved', numeric: true, render: (row) => row.rows.toLocaleString() },
              { key: 'excess', header: 'Excess rows', numeric: true, render: (row) => row.excess.toLocaleString() },
            ]}
            rows={dataset.duplicateLevels}
            rowKey={(row) => row.level}
          />
        </Card>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <Card
            title="Conflicting labels"
            subtitle="Records where the same identity carries both labels are removed rather than resolved arbitrarily."
            flush
          >
            <DataTable
              caption="Conflicting-label groups removed per identity level"
              columns={[
                { key: 'level', header: 'Level', render: (row) => <code>{row.level}</code> },
                { key: 'groups', header: 'Conflicting groups', numeric: true, render: (row) => row.groups.toLocaleString() },
                { key: 'rows', header: 'Rows affected', numeric: true, render: (row) => row.rows.toLocaleString() },
              ]}
              rows={dataset.conflicts}
              rowKey={(row) => row.level}
            />
          </Card>
        </div>
      </Section>

      <Section
        title="Activity labelling"
        lede="The upstream publisher's rule, and the limits of what can be verified from this repository."
      >
        <Card title="Published threshold">
          <DefinitionList
            items={[
              { term: 'Threshold', definition: dataset.activityRule.threshold },
              { term: 'Upstream wording', definition: dataset.activityRule.upstreamWording },
              { term: 'Rule', definition: dataset.activityRule.statement },
              { term: 'Verified locally', definition: dataset.activityRule.verifiedLocally ? 'Yes' : 'No' },
            ]}
          />
          <div style={{ marginTop: 'var(--sp-4)' }}>
            <ScopeNote>
              <strong>This threshold cannot be independently confirmed here.</strong>{' '}
              {dataset.activityRule.caveat}
            </ScopeNote>
          </div>
        </Card>
      </Section>

      <Section title="The curated table">
        <Card
          title="Columns"
          subtitle="Eight columns, explained in plain language."
          flush
        >
          <DataTable
            caption="Column meanings in the curated dataset"
            columns={[
              { key: 'name', header: 'Column', render: (row) => <code>{row.name}</code> },
              { key: 'description', header: 'Meaning', render: (row) => row.description },
            ]}
            rows={dataset.columns}
            rowKey={(row) => row.name}
          />
        </Card>
      </Section>

      <Section
        title="Scaffold assignment and splits"
        lede="Molecules sharing a Bemis-Murcko scaffold are always kept in the same partition, so a model cannot memorise a scaffold and be tested on its close analogues."
      >
        <Card
          title="Five frozen splits"
          subtitle="Created once and frozen. The partitions are not re-drawn between experiments."
          flush
        >
          <DataTable
            caption="Row counts for each frozen scaffold split"
            columns={[
              { key: 'id', header: 'Split', render: (row) => <code>{row.id}</code> },
              { key: 'train', header: 'Train', numeric: true, render: (row) => row.train.toLocaleString() },
              { key: 'val', header: 'Validation', numeric: true, render: (row) => row.val.toLocaleString() },
              { key: 'test', header: 'Test', numeric: true, render: (row) => row.test.toLocaleString() },
              {
                key: 'total',
                header: 'Total',
                numeric: true,
                render: (row) => (row.train + row.val + row.test).toLocaleString(),
              },
            ]}
            rows={dataset.splits}
            rowKey={(row) => row.id}
          />
        </Card>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <ScopeNote tone="info">
            <strong>Four different evaluation contexts.</strong> Grouped cross-validation runs
            inside the training partition. The frozen validation partition is the development
            cohort used by the quantum arm. The frozen test partition is held for the final
            locked evaluation, which <em>has not been run</em>. External validation against a
            separate cohort is a fourth context and is not independent of this dataset.
          </ScopeNote>
        </div>
      </Section>

      <Section title="Row ordering">
        <Card>
          <DefinitionList
            items={[
              { term: 'Rule', definition: dataset.rowOrdering.rule },
              { term: 'Why it matters', definition: dataset.rowOrdering.note },
            ]}
          />
        </Card>
      </Section>

      <Section
        title="hERG-Karim is not UnihERG_DB"
        lede="These two datasets are easy to conflate and are never mixed in the results shown on this site."
      >
        <Card>
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', marginBottom: 'var(--sp-4)' }}>
            <Badge tone="sage">{dataset.distinction.primary}</Badge>
            <span className="text-muted" aria-hidden="true">≠</span>
            <Badge tone="lavender">{dataset.distinction.other}</Badge>
          </div>
          <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.65 }}>
            {dataset.distinction.note}
          </p>
        </Card>
      </Section>

      <Section title="Audit findings">
        <Card title={`${dataset.auditFindings.count} findings (${dataset.auditFindings.scope})`}>
          <p style={{ margin: '0 0 var(--sp-3)', fontSize: '0.875rem', color: 'var(--text-secondary)', lineHeight: 1.65 }}>
            {dataset.auditFindings.summary}
          </p>
          <DefinitionList
            items={[
              { term: 'Rows affected', definition: String(dataset.auditFindings.rowsAffected) },
              { term: 'Handling', definition: dataset.auditFindings.handled },
            ]}
          />
        </Card>
      </Section>

      <Section
        title="Genuine molecular structures"
        lede="A gallery of real molecules drawn from this dataset, rendered by RDKit. Every structure below is a genuine depiction of a curated record — nothing is generated or substituted."
      >
        <MoleculeExplorer />
      </Section>

      <Section title="Sources">
        <Card>
          <DefinitionList
            items={[
              { term: 'Cleaning report', definition: <code>{dataset.sources.cleaning}</code> },
              { term: 'Provenance report', definition: <code>{dataset.sources.provenance}</code> },
              { term: 'Split audit', definition: <code>{dataset.sources.splitAudit}</code> },
            ]}
          />
        </Card>
      </Section>
    </>
  )
}
