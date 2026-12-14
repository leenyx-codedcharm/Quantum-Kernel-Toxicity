import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import cytoscape, {
  type Core,
  type ElementDefinition,
  type LayoutOptions,
  type NodeSingular,
} from 'cytoscape'
import { RefreshCw, Search } from 'lucide-react'

import { Badge, Card, EmptyState } from '@/components/ui'
import {
  CATEGORY_META,
  GRAPH_EDGES,
  GRAPH_NODES,
  type NodeCategory,
} from '@/data/knowledgeGraph'

type LayoutName = 'cose' | 'breadthfirst' | 'concentric' | 'grid'

const LAYOUTS: { id: LayoutName; label: string }[] = [
  { id: 'cose', label: 'Force-directed' },
  { id: 'breadthfirst', label: 'Hierarchical' },
  { id: 'concentric', label: 'By category' },
  { id: 'grid', label: 'Grid' },
]

const CATEGORY_ORDER: NodeCategory[] = [
  'dataset',
  'features',
  'classical',
  'quantum',
  'evaluation',
]

export function KnowledgeGraph() {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const cyRef = useRef<Core | null>(null)

  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [hiddenCategories, setHiddenCategories] = useState<Set<NodeCategory>>(new Set())
  const [layoutName, setLayoutName] = useState<LayoutName>('cose')
  const [ready, setReady] = useState(false)

  const elements = useMemo<ElementDefinition[]>(() => {
    const visible = new Set(
      GRAPH_NODES.filter((node) => !hiddenCategories.has(node.category)).map((node) => node.id),
    )
    return [
      ...GRAPH_NODES.filter((node) => visible.has(node.id)).map((node) => ({
        data: {
          id: node.id,
          label: node.label,
          category: node.category,
          colour: CATEGORY_META[node.category].colour,
          ink: CATEGORY_META[node.category].ink,
        },
      })),
      ...GRAPH_EDGES.filter(
        (edge) => visible.has(edge.source) && visible.has(edge.target),
      ).map((edge) => ({
        data: {
          id: edge.id,
          source: edge.source,
          target: edge.target,
          label: edge.label,
        },
      })),
    ]
  }, [hiddenCategories])

  /** Run the current layout over the graph. */
  const applyLayout = useCallback((name: LayoutName) => {
    const cy = cyRef.current
    if (!cy) return
    let options: LayoutOptions
    switch (name) {
      case 'breadthfirst':
        options = {
          name: 'breadthfirst',
          directed: true,
          spacingFactor: 1.05,
          padding: 24,
          animate: false,
          roots: ['#herg_karim'],
        }
        break
      case 'concentric':
        options = {
          name: 'concentric',
          padding: 24,
          animate: false,
          minNodeSpacing: 60,
          concentric: (node: NodeSingular) =>
            CATEGORY_ORDER.length - CATEGORY_ORDER.indexOf(node.data('category') as NodeCategory),
          levelWidth: () => 1,
        }
        break
      case 'grid':
        options = { name: 'grid', padding: 24, animate: false, avoidOverlap: true }
        break
      default:
        options = {
          name: 'cose',
          animate: false,
          padding: 24,
          nodeRepulsion: () => 9000,
          idealEdgeLength: () => 110,
          edgeElasticity: () => 90,
          gravity: 0.4,
          numIter: 1200,
          randomize: true,
        }
    }
    cy.layout(options as never).run()
  }, [])

  // Create the graph once, then keep it in step with the element list.
  useEffect(() => {
    if (!containerRef.current) return

    const cy = cytoscape({
      container: containerRef.current,
      elements,
      wheelSensitivity: 0.2,
      minZoom: 0.25,
      maxZoom: 2.6,
      style: [
        {
          selector: 'node',
          style: {
            'background-color': 'data(colour)',
            'border-color': 'data(ink)',
            'border-width': 1.4,
            label: 'data(label)',
            color: '#1A242B',
            'font-family': 'Inter Variable, Inter, system-ui, sans-serif',
            'font-size': 9.5,
            'text-valign': 'bottom',
            'text-margin-y': 5,
            'text-wrap': 'wrap',
            'text-max-width': '92px',
            'text-background-color': '#FAF9F6',
            'text-background-opacity': 0.86,
            'text-background-shape': 'roundrectangle',
            width: 22,
            height: 22,
            'overlay-opacity': 0,
          },
        },
        {
          selector: 'node:selected',
          style: {
            'border-width': 3.2,
            'border-color': '#1A242B',
            width: 30,
            height: 30,
            'font-size': 11,
            'font-weight': 700,
            'text-background-opacity': 1,
            'z-index': 99,
          },
        },
        {
          selector: 'node.dimmed',
          style: { opacity: 0.16, 'text-opacity': 0.16 },
        },
        {
          selector: 'node.neighbour',
          style: { 'border-width': 2.4 },
        },
        {
          selector: 'node.searchHit',
          style: {
            'border-width': 3.4,
            'border-color': '#1A242B',
            'font-weight': 700,
            'text-background-opacity': 1,
          },
        },
        {
          selector: 'edge',
          style: {
            width: 1,
            'line-color': '#C8C4BB',
            'curve-style': 'bezier',
            'target-arrow-shape': 'triangle',
            'target-arrow-color': '#C8C4BB',
            'arrow-scale': 0.75,
            opacity: 0.72,
            label: 'data(label)',
            'font-family': 'Inter Variable, Inter, system-ui, sans-serif',
            'font-size': 7,
            color: '#4A555C',
            'text-rotation': 'autorotate',
            'text-background-color': '#FAF9F6',
            'text-background-opacity': 0.8,
          },
        },
        {
          selector: 'edge.dimmed',
          style: { opacity: 0.08, 'text-opacity': 0.06 },
        },
        {
          selector: 'edge.highlighted',
          style: {
            width: 2,
            'line-color': '#7C8B93',
            'target-arrow-color': '#7C8B93',
            opacity: 1,
            'font-size': 8,
            color: '#1A242B',
          },
        },
      ],
    })

    cyRef.current = cy

    cy.on('tap', 'node', (event) => {
      setSelectedId(event.target.id())
    })
    cy.on('tap', (event) => {
      if (event.target === cy) setSelectedId(null)
    })

    setReady(true)
    applyLayout('cose')

    return () => {
      cy.destroy()
      cyRef.current = null
    }
    // The graph is created once; element changes are handled by the effect below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Replace the elements when the category filter changes.
  useEffect(() => {
    const cy = cyRef.current
    if (!cy || !ready) return
    cy.elements().remove()
    cy.add(elements)
    applyLayout(layoutName)
    setSelectedId(null)
  }, [elements, ready, layoutName, applyLayout])

  // Highlight the selected node and its neighbours.
  useEffect(() => {
    const cy = cyRef.current
    if (!cy || !ready) return
    cy.elements().removeClass('dimmed neighbour highlighted searchHit')
    if (!selectedId) return
    const node = cy.getElementById(selectedId)
    if (node.empty()) return
    const neighbourhood = node.neighborhood()
    cy.elements().addClass('dimmed')
    node.removeClass('dimmed').addClass('neighbour')
    neighbourhood.removeClass('dimmed').addClass('neighbour')
    neighbourhood.edges().addClass('highlighted')
  }, [selectedId, ready])

  // Highlight search matches.
  useEffect(() => {
    const cy = cyRef.current
    if (!cy || !ready) return
    cy.elements().removeClass('searchHit')
    const needle = query.trim().toLowerCase()
    if (!needle) return
    cy.nodes().forEach((node) => {
      const label = String(node.data('label') ?? '').toLowerCase()
      if (label.includes(needle)) node.addClass('searchHit')
    })
  }, [query, ready])

  const selectedNode = useMemo(
    () => GRAPH_NODES.find((node) => node.id === selectedId) ?? null,
    [selectedId],
  )

  const relations = useMemo(() => {
    if (!selectedId) return { incoming: [], outgoing: [] }
    const incoming = GRAPH_EDGES.filter((edge) => edge.target === selectedId).map((edge) => ({
      edge,
      other: GRAPH_NODES.find((node) => node.id === edge.source),
    }))
    const outgoing = GRAPH_EDGES.filter((edge) => edge.source === selectedId).map((edge) => ({
      edge,
      other: GRAPH_NODES.find((node) => node.id === edge.target),
    }))
    return { incoming, outgoing }
  }, [selectedId])

  const toggleCategory = (category: NodeCategory) => {
    setHiddenCategories((previous) => {
      const next = new Set(previous)
      if (next.has(category)) next.delete(category)
      else next.add(category)
      return next
    })
  }

  return (
    <>
      <div className="kg-toolbar">
        <div className="search-field" style={{ minWidth: 220 }}>
          <Search size={14} strokeWidth={2} className="search-field__icon" aria-hidden="true" />
          <input
            className="input"
            type="search"
            placeholder="Find a node…"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            aria-label="Search knowledge graph nodes"
          />
        </div>

        <div className="segmented" role="group" aria-label="Graph layout">
          {LAYOUTS.map((layout) => (
            <button
              key={layout.id}
              type="button"
              className={`segmented__option${layoutName === layout.id ? ' is-active' : ''}`}
              onClick={() => setLayoutName(layout.id)}
              aria-pressed={layoutName === layout.id}
            >
              {layout.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="button button--sm"
          onClick={() => {
            applyLayout(layoutName)
            setSelectedId(null)
          }}
        >
          <RefreshCw size={13} strokeWidth={2} aria-hidden="true" />
          Reset layout
        </button>

        <span className="kg-toolbar__spacer" />

        <div className="kg-legend">
          {CATEGORY_ORDER.map((category) => {
            const meta = CATEGORY_META[category]
            const hidden = hiddenCategories.has(category)
            return (
              <button
                key={category}
                type="button"
                className="kg-legend__item"
                onClick={() => toggleCategory(category)}
                aria-pressed={!hidden}
                style={{
                  background: 'none',
                  border: 'none',
                  cursor: 'pointer',
                  padding: 0,
                  opacity: hidden ? 0.35 : 1,
                  textDecoration: hidden ? 'line-through' : 'none',
                }}
              >
                <span
                  className="kg-legend__swatch"
                  style={{ background: meta.colour, borderColor: meta.ink }}
                  aria-hidden="true"
                />
                {meta.label}
              </button>
            )
          })}
        </div>
      </div>

      <div className="kg-layout">
        <div>
          <div className="kg-canvas">
            <div className="kg-canvas__inner" ref={containerRef} />
            {!ready && (
              <p className="kg-empty-state">
                <span className="spinner" aria-hidden="true" /> Building the graph…
              </p>
            )}
          </div>

          <p className="text-muted" style={{ margin: 'var(--sp-3) 0 0', fontSize: '0.75rem' }}>
            Drag to pan, scroll to zoom, drag a node to reposition it. Select a node to
            highlight its connections and open its details. Click a legend entry to show or
            hide that category.
          </p>
        </div>

        <aside className="kg-panel" aria-label="Node details">
          <div className="kg-panel__header">
            <p className="kg-panel__title">
              {selectedNode ? selectedNode.label : 'Node details'}
            </p>
            {selectedNode && (
              <Badge tone={toneFor(selectedNode.category)}>
                {CATEGORY_META[selectedNode.category].label}
              </Badge>
            )}
          </div>

          <div className="kg-panel__body">
            {!selectedNode ? (
              <>
                <p className="kg-panel__empty">
                  Select a node in the graph to see its description, measured values and
                  relationships.
                </p>
                <p className="kg-panel__empty" style={{ marginTop: 'var(--sp-4)' }}>
                  This is a <strong>research knowledge graph</strong> of the concepts,
                  artefacts and relationships that make up the project. It is not a trained,
                  automatically discovered or inferred graph database — every node and edge
                  corresponds to something that exists in the repository.
                </p>
              </>
            ) : (
              <>
                <p
                  className="text-secondary"
                  style={{ margin: 0, fontSize: '0.8125rem', lineHeight: 1.65 }}
                >
                  {selectedNode.description}
                </p>

                {selectedNode.metric && (
                  <div
                    style={{
                      marginTop: 'var(--sp-4)',
                      padding: 'var(--sp-3) var(--sp-4)',
                      background: CATEGORY_META[selectedNode.category].colour,
                      borderRadius: 'var(--radius-sm)',
                      border: `1px solid ${CATEGORY_META[selectedNode.category].ink}33`,
                    }}
                  >
                    <p className="stat__label">{selectedNode.metric.label}</p>
                    <p
                      className="mono-value"
                      style={{
                        margin: 0,
                        fontSize: '1.375rem',
                        fontWeight: 600,
                        color: CATEGORY_META[selectedNode.category].ink,
                      }}
                    >
                      {selectedNode.metric.value}
                    </p>
                  </div>
                )}

                {selectedNode.source && (
                  <p
                    className="mono-value text-muted"
                    style={{ margin: 'var(--sp-4) 0 0', fontSize: '0.6875rem', overflowWrap: 'anywhere' }}
                  >
                    {selectedNode.source}
                  </p>
                )}

                {selectedNode.page && (
                  <div style={{ marginTop: 'var(--sp-4)' }}>
                    <Link to={selectedNode.page} className="button button--sm">
                      Open the page covering this
                    </Link>
                  </div>
                )}

                {(relations.incoming.length > 0 || relations.outgoing.length > 0) && (
                  <>
                    <h3 className="kg-panel__title" style={{ marginTop: 'var(--sp-5)', fontSize: '0.875rem' }}>
                      Relationships
                    </h3>
                    <ul className="kg-relations">
                      {relations.incoming.map(({ edge, other }) => (
                        <li className="kg-relations__item" key={`in-${edge.id}`}>
                          <span className="kg-relations__direction">in</span>
                          <span className="kg-relations__label">
                            {edge.label} <span className="kg-relations__node">{other?.label}</span>
                          </span>
                        </li>
                      ))}
                      {relations.outgoing.map(({ edge, other }) => (
                        <li className="kg-relations__item" key={`out-${edge.id}`}>
                          <span className="kg-relations__direction">out</span>
                          <span className="kg-relations__label">
                            {edge.label} <span className="kg-relations__node">{other?.label}</span>
                          </span>
                        </li>
                      ))}
                    </ul>
                  </>
                )}
              </>
            )}
          </div>
        </aside>
      </div>

      <div className="grid grid--2" style={{ marginTop: 'var(--sp-5)' }}>
        <Card title="What this graph is">
          <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.7 }}>
            Every node corresponds to a component that exists in this project — a dataset
            artefact, a feature representation, a benchmarked model, a gate in the circuit, or
            a metric that is computed and stored. Every edge corresponds to a relationship the
            pipeline actually has. Nothing here is inferred, scored or auto-generated.
          </p>
        </Card>
        <Card title="What this graph is not">
          <p className="text-secondary" style={{ margin: 0, fontSize: '0.875rem', lineHeight: 1.7 }}>
            It is not a trained graph embedding, a knowledge graph mined from literature, or a
            database of automatically discovered relationships. It is a hand-built map of the
            research itself, maintained alongside the code.
          </p>
        </Card>
      </div>
    </>
  )
}

function toneFor(category: NodeCategory): 'sage' | 'blue' | 'lavender' | 'peach' | 'butter' {
  switch (category) {
    case 'dataset':
      return 'sage'
    case 'features':
      return 'blue'
    case 'classical':
      return 'peach'
    case 'quantum':
      return 'lavender'
    case 'evaluation':
      return 'butter'
  }
}

/** Exported for the page wrapper so it can report a usable message when empty. */
export function KnowledgeGraphEmpty() {
  return <EmptyState title="Graph unavailable" detail="The knowledge graph could not be built." />
}
