import { useEffect, useMemo, useRef, useState } from 'react'
import { Check, Copy, Download, Search, X } from 'lucide-react'

import { Badge, Card, EmptyState, ErrorState, LoadingState, ScopeNote } from '@/components/ui'
import { loadGallery, type GalleryMolecule } from '@/data'

/**
 * The Molecular Structure Explorer.
 *
 * Every structure shown here is a genuine 2D depiction produced by RDKit from a
 * real SMILES string in the curated hERG-Karim dataset. No structure is
 * generated, drawn from memory or substituted with stock imagery.
 */

/** Copy text to the clipboard and report success for a short while. */
function useCopy() {
  const [copied, setCopied] = useState<string | null>(null)
  const timer = useRef<number | undefined>(undefined)

  useEffect(() => () => window.clearTimeout(timer.current), [])

  const copy = async (value: string, key: string) => {
    try {
      await navigator.clipboard.writeText(value)
    } catch {
      // Clipboard access can be blocked; fall back to a selection-based copy.
      const area = document.createElement('textarea')
      area.value = value
      area.style.position = 'fixed'
      area.style.opacity = '0'
      document.body.appendChild(area)
      area.select()
      try {
        document.execCommand('copy')
      } catch {
        /* nothing more we can do */
      }
      document.body.removeChild(area)
    }
    setCopied(key)
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => setCopied(null), 1600)
  }

  return { copied, copy }
}

export function MoleculeExplorer() {
  const [molecules, setMolecules] = useState<GalleryMolecule[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [source, setSource] = useState<{
    license: string
    citation: string
    doi: string
    dataset: string
    activityRule: string
    method: string
    note: string
    blockers: number
    nonBlockers: number
  } | null>(null)

  const [query, setQuery] = useState('')
  const [labelFilter, setLabelFilter] = useState<'all' | '1' | '0'>('all')
  const [scaffoldFilter, setScaffoldFilter] = useState('all')
  const [selected, setSelected] = useState<GalleryMolecule | null>(null)
  const { copied, copy } = useCopy()

  useEffect(() => {
    const controller = new AbortController()
    loadGallery(controller.signal)
      .then((gallery) => {
        setMolecules(gallery.molecules)
        setSource({
          license: gallery.source.license,
          citation: gallery.source.citation,
          doi: gallery.source.doi,
          dataset: gallery.source.dataset,
          activityRule: gallery.source.activityRule,
          method: gallery.selection.method,
          note: gallery.selection.note,
          blockers: gallery.selection.blockers,
          nonBlockers: gallery.selection.nonBlockers,
        })
      })
      .catch((cause: unknown) => {
        if (controller.signal.aborted) return
        setError(
          cause instanceof Error ? cause.message : 'The molecule gallery could not be loaded.',
        )
      })
    return () => controller.abort()
  }, [])

  const scaffolds = useMemo(() => {
    if (!molecules) return []
    return [...new Set(molecules.map((molecule) => molecule.scaffold))].map((scaffold) => ({
      scaffold,
      count: molecules.filter((molecule) => molecule.scaffold === scaffold).length,
    }))
  }, [molecules])

  const filtered = useMemo(() => {
    if (!molecules) return []
    const needle = query.trim().toLowerCase()
    return molecules.filter((molecule) => {
      if (labelFilter !== 'all' && String(molecule.label) !== labelFilter) return false
      if (scaffoldFilter !== 'all' && molecule.scaffold !== scaffoldFilter) return false
      if (!needle) return true
      return (
        molecule.id.toLowerCase().includes(needle) ||
        molecule.smiles.toLowerCase().includes(needle) ||
        molecule.inchikey.toLowerCase().includes(needle) ||
        molecule.parentKey.toLowerCase().includes(needle)
      )
    })
  }, [molecules, query, labelFilter, scaffoldFilter])

  if (error) {
    return (
      <Card title="Molecular Structure Explorer">
        <ErrorState message={error} />
      </Card>
    )
  }

  if (!molecules) {
    return (
      <Card title="Molecular Structure Explorer">
        <LoadingState message="Loading genuine molecular structures…" />
      </Card>
    )
  }

  return (
    <>
      <Card
        title="Molecular Structure Explorer"
        subtitle="Genuine 2D depictions rendered by RDKit from real SMILES strings in the curated hERG-Karim dataset."
      >
        <div className="grid grid--3">
          <div className="field">
            <label className="field__label" htmlFor="mol-search">
              Search by ID, SMILES or InChIKey
            </label>
            <div className="search-field">
              <Search size={14} strokeWidth={2} className="search-field__icon" aria-hidden="true" />
              <input
                id="mol-search"
                className="input"
                type="search"
                placeholder="herg_karim_… or CC…"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
            </div>
          </div>

          <div className="field">
            <label className="field__label" htmlFor="mol-label">
              hERG label
            </label>
            <select
              id="mol-label"
              className="select"
              value={labelFilter}
              onChange={(event) => setLabelFilter(event.target.value as 'all' | '1' | '0')}
            >
              <option value="all">All molecules</option>
              <option value="1">Blockers (label 1)</option>
              <option value="0">Non-blockers (label 0)</option>
            </select>
          </div>

          <div className="field">
            <label className="field__label" htmlFor="mol-scaffold">
              Scaffold
            </label>
            <select
              id="mol-scaffold"
              className="select"
              value={scaffoldFilter}
              onChange={(event) => setScaffoldFilter(event.target.value)}
            >
              <option value="all">All scaffolds</option>
              {scaffolds.map((entry) => (
                <option key={entry.scaffold} value={entry.scaffold}>
                  {entry.scaffold.slice(0, 46)}… ({entry.count})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div style={{ marginTop: 'var(--sp-4)' }}>
          <ScopeNote tone="success">
            <strong>Genuine structures.</strong> Each depiction is generated by RDKit from the
            molecule&apos;s own SMILES, preserving its actual atom connectivity, bond orders,
            aromaticity and ring systems. The gallery holds {source?.blockers} blockers and{' '}
            {source?.nonBlockers} non-blockers, one molecule per Bemis-Murcko scaffold.
          </ScopeNote>
        </div>
      </Card>

      <div style={{ marginTop: 'var(--sp-4)' }}>
        {filtered.length === 0 ? (
          <EmptyState
            title="No matching molecules"
            detail="Adjust the search text or the label and scaffold filters."
          />
        ) : (
          <div className="molecule-grid">
            {filtered.map((molecule) => (
              <button
                type="button"
                key={molecule.id}
                className={`molecule-card${selected?.id === molecule.id ? ' is-selected' : ''}`}
                onClick={() => setSelected(molecule)}
                aria-label={`Open details for ${molecule.id}`}
              >
                <span className="molecule-card__figure">
                  <MoleculeSvg file={molecule.svgFile} alt={`2D structure of ${molecule.id}`} />
                </span>
                <span className="molecule-card__body">
                  <span className="molecule-card__id">{molecule.id}</span>
                  <span className="molecule-card__meta">
                    {molecule.label === 1 ? (
                      <Badge tone="peach">Blocker</Badge>
                    ) : (
                      <Badge tone="blue">Non-blocker</Badge>
                    )}
                    <span>{molecule.formula}</span>
                    <span>{molecule.numRings} rings</span>
                  </span>
                </span>
              </button>
            ))}
          </div>
        )}
      </div>

      {selected && (
        <MoleculeDrawer
          molecule={selected}
          onClose={() => setSelected(null)}
          copied={copied}
          onCopy={copy}
        />
      )}
    </>
  )
}

/** Renders a single pre-generated SVG depiction from the public assets folder. */
function MoleculeSvg({ file, alt }: { file: string; alt: string }) {
  const [markup, setMarkup] = useState<string | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    const controller = new AbortController()
    fetch(`${import.meta.env.BASE_URL}molecules/${file}`, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(String(response.status))
        return response.text()
      })
      .then(setMarkup)
      .catch(() => {
        if (!controller.signal.aborted) setFailed(true)
      })
    return () => controller.abort()
  }, [file])

  if (failed) {
    return (
      <span className="text-muted" style={{ fontSize: '0.6875rem' }}>
        Structure unavailable
      </span>
    )
  }
  if (markup === null) {
    return <span className="spinner" aria-label="Loading structure" />
  }
  return <span dangerouslySetInnerHTML={{ __html: markup }} role="img" aria-label={alt} />
}

function MoleculeDrawer({
  molecule,
  onClose,
  copied,
  onCopy,
}: {
  molecule: GalleryMolecule
  onClose: () => void
  copied: string | null
  onCopy: (value: string, key: string) => void
}) {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKeyDown)
    const previous = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      document.body.style.overflow = previous
    }
  }, [onClose])

  const svgUrl = `${import.meta.env.BASE_URL}molecules/${molecule.svgFile}`

  return (
    <>
      <div className="drawer-overlay" role="presentation" onClick={onClose} />
      <aside className="molecule-drawer" role="dialog" aria-modal="true" aria-label={`Details for ${molecule.id}`}>
        <header className="molecule-drawer__header">
          <div style={{ flex: 1, minWidth: 0 }}>
            <h2 className="card__title" style={{ fontSize: 'var(--fs-md)' }}>
              {molecule.id}
            </h2>
            <p className="card__subtitle">
              {molecule.label === 1 ? 'hERG blocker' : 'hERG non-blocker'} · {molecule.formula}
            </p>
          </div>
          <button type="button" className="icon-button" onClick={onClose} aria-label="Close details">
            <X size={18} strokeWidth={1.75} aria-hidden="true" />
          </button>
        </header>

        <div className="molecule-drawer__body">
          <div className="molecule-drawer__figure">
            <MoleculeSvg file={molecule.svgFile} alt={`2D structure of ${molecule.id}`} />
          </div>

          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', marginBottom: 'var(--sp-5)' }}>
            {molecule.label === 1 ? (
              <Badge tone="peach">Blocker</Badge>
            ) : (
              <Badge tone="blue">Non-blocker</Badge>
            )}
            {molecule.acyclic && <Badge tone="butter">Acyclic</Badge>}
            <Badge tone="neutral">{molecule.numRings} rings</Badge>
          </div>

          <dl className="definitions">
            <div className="definitions__row">
              <dt className="definitions__term">Original ID</dt>
              <dd className="definitions__desc">{molecule.origId}</dd>
            </div>

            <div className="definitions__row">
              <dt className="definitions__term">Canonical SMILES</dt>
              <dd className="definitions__desc">
                <div className="copy-row">
                  <span className="copy-row__text">{molecule.smiles}</span>
                  <button
                    type="button"
                    className="icon-button"
                    style={{ width: 28, height: 28, flex: '0 0 auto' }}
                    onClick={() => onCopy(molecule.smiles, 'smiles')}
                    aria-label="Copy canonical SMILES"
                  >
                    {copied === 'smiles' ? (
                      <Check size={13} strokeWidth={2.2} aria-hidden="true" />
                    ) : (
                      <Copy size={13} strokeWidth={2} aria-hidden="true" />
                    )}
                  </button>
                </div>
              </dd>
            </div>

            <div className="definitions__row">
              <dt className="definitions__term">InChIKey</dt>
              <dd className="definitions__desc">
                <div className="copy-row">
                  <span className="copy-row__text">{molecule.inchikey}</span>
                  <button
                    type="button"
                    className="icon-button"
                    style={{ width: 28, height: 28, flex: '0 0 auto' }}
                    onClick={() => onCopy(molecule.inchikey, 'inchikey')}
                    aria-label="Copy InChIKey"
                  >
                    {copied === 'inchikey' ? (
                      <Check size={13} strokeWidth={2.2} aria-hidden="true" />
                    ) : (
                      <Copy size={13} strokeWidth={2} aria-hidden="true" />
                    )}
                  </button>
                </div>
              </dd>
            </div>

            <div className="definitions__row">
              <dt className="definitions__term">Parent key</dt>
              <dd className="definitions__desc">{molecule.parentKey}</dd>
            </div>

            <div className="definitions__row">
              <dt className="definitions__term">Bemis-Murcko scaffold</dt>
              <dd className="definitions__desc">
                <div className="copy-row">
                  <span className="copy-row__text">{molecule.scaffold}</span>
                  <button
                    type="button"
                    className="icon-button"
                    style={{ width: 28, height: 28, flex: '0 0 auto' }}
                    onClick={() => onCopy(molecule.scaffold, 'scaffold')}
                    aria-label="Copy scaffold SMILES"
                  >
                    {copied === 'scaffold' ? (
                      <Check size={13} strokeWidth={2.2} aria-hidden="true" />
                    ) : (
                      <Copy size={13} strokeWidth={2} aria-hidden="true" />
                    )}
                  </button>
                </div>
              </dd>
            </div>
          </dl>

          <h3 className="card__title" style={{ fontSize: 'var(--fs-md)', margin: 'var(--sp-5) 0 var(--sp-3)' }}>
            RDKit 2D descriptors
          </h3>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Descriptor</th>
                  <th scope="col" className="numeric">
                    Value
                  </th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(molecule.descriptors).map(([name, value]) => (
                  <tr key={name}>
                    <td>
                      <code>{name}</code>
                    </td>
                    <td className="numeric">{value}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div style={{ marginTop: 'var(--sp-5)' }}>
            <a className="button button--sm" href={svgUrl} download={`${molecule.id}.svg`}>
              <Download size={13} strokeWidth={2} aria-hidden="true" />
              Download structure SVG
            </a>
          </div>

          <div style={{ marginTop: 'var(--sp-5)' }}>
            <ScopeNote tone="neutral">
              The depictions in this gallery are published under the CC BY 4.0 licence of the
              hERG-Karim dataset, with attribution to Karim et al. (2021), DOI
              10.1186/s13321-021-00541-z.
            </ScopeNote>
          </div>
        </div>
      </aside>
    </>
  )
}
