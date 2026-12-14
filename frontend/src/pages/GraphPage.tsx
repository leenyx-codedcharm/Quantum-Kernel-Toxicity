import { PageHeader } from '@/components/Layout'
import { KnowledgeGraph } from '@/components/KnowledgeGraph'
import { ScopeNote, Section } from '@/components/ui'

export default function GraphPage() {
  return (
    <>
      <PageHeader
        index="08"
        title="Research Knowledge Graph"
        description="Explore how molecular structures connect to molecular features, machine-learning models, quantum circuits and evaluation results."
      />

      <Section>
        <ScopeNote tone="info">
          <strong>A research knowledge graph, not an inferred one.</strong> Each node is a
          component that exists in the project and each edge is a relationship the pipeline
          actually has. The measured value shown against a node is the one recorded in the
          committed result files.
        </ScopeNote>
      </Section>

      <KnowledgeGraph />
    </>
  )
}
