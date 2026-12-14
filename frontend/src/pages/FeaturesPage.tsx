import { PageHeader } from '@/components/Layout'
import {
  Card,
  DataTable,
  DefinitionList,
  Grid,
  ScopeNote,
  Section,
} from '@/components/ui'
import { features } from '@/data'

export default function FeaturesPage() {
  return (
    <>
      <PageHeader
        index="03"
        title="Molecular Features"
        description="Seven molecular representations, the quantum-chemical descriptors, and the preprocessing policy."
      />

      <Section
        title="Representations"
        lede="Each representation encodes the same molecules differently. A fingerprint records which substructures are present; a descriptor block records bulk physical properties."
      >
        <Grid variant="auto-lg">
          {features.representations.map((representation) => (
            <Card
              key={representation.id}
              title={representation.name}
              subtitle={`${representation.size.toLocaleString()} features · ${representation.category}`}
            >
              <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.65 }}>
                {representation.detail}
              </p>
            </Card>
          ))}
        </Grid>
      </Section>

      <Section
        title="RDKit 2D descriptors"
        lede="Fourteen descriptors computed directly from the molecular graph. These are the names recorded in the feature manifest."
      >
        <Card flush>
          <DataTable
            caption="The fourteen RDKit 2D descriptors"
            columns={[
              { key: 'n', header: '#', width: '3ch', render: (_row, i) => <span className="data-table__rank">{i + 1}</span> },
              { key: 'name', header: 'Descriptor', render: (row) => <code>{row}</code> },
            ]}
            rows={features.rdkitDescriptors}
            rowKey={(row) => row}
          />
        </Card>
      </Section>

      <Section
        title="Quantum-chemical descriptors"
        lede="Seven descriptors computed with GFN2-xTB from a single ETKDGv3 conformer per molecule."
      >
        <Card flush>
          <DataTable
            caption="The seven GFN2-xTB quantum-chemical descriptors"
            columns={[
              { key: 'name', header: 'Descriptor', render: (row) => row.name },
              { key: 'field', header: 'Feature field', render: (row) => <code>{row.field}</code> },
            ]}
            rows={features.qmDescriptorsDisplay}
            rowKey={(row) => row.field}
          />
        </Card>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <ScopeNote>
            <strong>Two modules, two descriptor sets.</strong> The QM descriptor set is defined
            independently in two places in the codebase and the two sets are not identical: the
            quantum kernel module includes <code>heavy_atom_count</code> and excludes raw{' '}
            <code>total_energy_hartree</code>, while the xTB parser module produces the
            opposite. Both variants are documented; they are never merged into one list.
            Descriptor values are not published on this site because they are not committed as
            per-molecule values in the repository.
          </ScopeNote>
        </div>
      </Section>

      <Section
        title="Feature engineering pipeline"
        lede="Five transformations sit between the raw representations and the models."
      >
        <Card>
          <DefinitionList
            items={features.methods.map((method) => ({
              term: method.name,
              definition: method.detail,
            }))}
          />
        </Card>
      </Section>

      <Section title="Training-only preprocessing">
        <Card>
          <ScopeNote tone="success">
            {features.trainingOnlyPolicy}
          </ScopeNote>
          <div style={{ marginTop: 'var(--sp-4)' }}>
            <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.65 }}>
              This is the single most important safeguard in the benchmark. Imputation,
              scaling, feature selection and dimensionality reduction are all fitted inside
              the training partition and then applied to the validation partition. Fitting
              them on the full table before the split would leak information across the
              scaffold boundary and inflate every number on this site.
            </p>
          </div>
        </Card>
      </Section>

      <Section title="Source">
        <Card>
          <DefinitionList
            items={[{ term: 'Feature manifest', definition: <code>{features.source}</code> }]}
          />
        </Card>
      </Section>
    </>
  )
}
