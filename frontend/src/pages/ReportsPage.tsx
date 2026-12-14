import { useMemo, useState } from 'react'
import { FileText, FolderOpen, Search } from 'lucide-react'

import { PageHeader } from '@/components/Layout'
import {
  Badge,
  Card,
  EmptyState,
  Grid,
  ScopeNote,
  Section,
  fmtBytes,
} from '@/components/ui'
import { reports } from '@/data'

const REPO_BLOB = 'https://github.com/leenyx-codedcharm/Quantum-Kernel-Toxicity/blob/main/'

const KIND_TONE: Record<string, 'sage' | 'blue' | 'lavender' | 'peach' | 'butter' | 'neutral'> = {
  md: 'blue',
  csv: 'sage',
  json: 'butter',
  dir: 'lavender',
  pdf: 'peach',
}

export default function ReportsPage() {
  const [query, setQuery] = useState('')
  const [kind, setKind] = useState<'all' | 'md' | 'csv' | 'json' | 'dir'>('all')

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return reports.reports.filter((report) => {
      if (kind !== 'all' && report.kind !== kind) return false
      if (!needle) return true
      return (
        report.title.toLowerCase().includes(needle) ||
        report.path.toLowerCase().includes(needle) ||
        report.description.toLowerCase().includes(needle)
      )
    })
  }, [query, kind])

  const filteredDocs = useMemo(() => {
    const needle = query.trim().toLowerCase()
    if (!needle) return reports.docs
    return reports.docs.filter(
      (doc) =>
        doc.title.toLowerCase().includes(needle) || doc.path.toLowerCase().includes(needle),
    )
  }, [query])

  return (
    <>
      <PageHeader
        index="11"
        title="Publications & Reports"
        description="Every report, protocol document and result table committed to the repository."
      />

      <ScopeNote tone="info">
        {reports.note} Each link below opens the file in the GitHub repository at the path
        shown. No path on this page is a placeholder, and no link points at a file that does
        not exist.
      </ScopeNote>

      <Section title="Find a document">
        <Card>
          <div className="grid grid--2">
            <div className="field">
              <label className="field__label" htmlFor="report-search">
                Search
              </label>
              <div className="search-field">
                <Search size={14} strokeWidth={2} className="search-field__icon" aria-hidden="true" />
                <input
                  id="report-search"
                  className="input"
                  type="search"
                  placeholder="Title, path or description…"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                />
              </div>
            </div>
            <div className="field">
              <span className="field__label" id="report-kind-label">
                File type
              </span>
              <div className="segmented" role="group" aria-labelledby="report-kind-label">
                {(['all', 'md', 'csv', 'json', 'dir'] as const).map((option) => (
                  <button
                    key={option}
                    type="button"
                    className={`segmented__option${kind === option ? ' is-active' : ''}`}
                    onClick={() => setKind(option)}
                    aria-pressed={kind === option}
                  >
                    {option === 'all' ? 'All' : option.toUpperCase()}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </Card>
      </Section>

      <Section
        title={`Result tables and reports (${filtered.length})`}
        lede="The committed artefacts behind every number shown on this site."
      >
        {filtered.length === 0 ? (
          <EmptyState
            title="No matching reports"
            detail="Clear the search field or choose a different file type."
          />
        ) : (
          <Grid variant="auto-lg">
            {filtered.map((report) => (
              <Card
                key={report.path}
                title={report.title}
                actions={
                  <Badge tone={KIND_TONE[report.kind] ?? 'neutral'}>{report.kind.toUpperCase()}</Badge>
                }
              >
                <p className="text-secondary" style={{ margin: '0 0 var(--sp-3)', fontSize: '0.8125rem', lineHeight: 1.65 }}>
                  {report.description}
                </p>
                <p
                  className="mono-value"
                  style={{
                    margin: '0 0 var(--sp-3)',
                    fontSize: '0.6875rem',
                    color: 'var(--text-muted)',
                    overflowWrap: 'anywhere',
                  }}
                >
                  {report.path}
                </p>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
                  <a
                    className="button button--sm"
                    href={`${REPO_BLOB}${report.path}`}
                    target="_blank"
                    rel="noreferrer noopener"
                  >
                    <FileText size={13} strokeWidth={2} aria-hidden="true" />
                    Open in GitHub
                  </a>
                  {report.kind === 'dir' ? (
                    <span className="text-muted" style={{ fontSize: '0.6875rem' }}>
                      <FolderOpen size={12} strokeWidth={2} style={{ verticalAlign: '-2px' }} aria-hidden="true" />{' '}
                      directory
                    </span>
                  ) : (
                    <span className="text-muted" style={{ fontSize: '0.6875rem' }}>
                      {fmtBytes(report.sizeBytes)}
                    </span>
                  )}
                </div>
              </Card>
            ))}
          </Grid>
        )}
      </Section>

      <Section
        title={`Documentation (${filteredDocs.length})`}
        lede="The written protocols, methods and audits that explain how the results were produced."
      >
        {filteredDocs.length === 0 ? (
          <EmptyState title="No matching documents" detail="Clear the search field to see all documents." />
        ) : (
          <Grid variant="auto-lg">
            {filteredDocs.map((doc) => (
              <Card key={doc.path} title={doc.title.replace(/_/g, ' ')}>
                <p className="text-secondary" style={{ margin: '0 0 var(--sp-3)', fontSize: '0.8125rem', lineHeight: 1.65 }}>
                  {doc.description}
                </p>
                <p
                  className="mono-value"
                  style={{
                    margin: '0 0 var(--sp-3)',
                    fontSize: '0.6875rem',
                    color: 'var(--text-muted)',
                    overflowWrap: 'anywhere',
                  }}
                >
                  {doc.path}
                </p>
                <a
                  className="button button--sm"
                  href={`${REPO_BLOB}${doc.path}`}
                  target="_blank"
                  rel="noreferrer noopener"
                >
                  <FileText size={13} strokeWidth={2} aria-hidden="true" />
                  Open in GitHub
                </a>
              </Card>
            ))}
          </Grid>
        )}
      </Section>

      <Section title="The primary citation">
        <Card>
          <p style={{ margin: '0 0 var(--sp-3)', fontSize: '0.9375rem', lineHeight: 1.7 }}>
            Karim, A., et al. (2021). CardioTox net: a robust predictor of hERG blockers.
            <em> Journal of Cheminformatics</em> 13, 60.
          </p>
          <p className="mono-value text-muted" style={{ margin: '0 0 var(--sp-4)', fontSize: '0.75rem' }}>
            DOI 10.1186/s13321-021-00541-z — dataset licensed CC BY 4.0.
          </p>
          <ScopeNote tone="success">
            The molecule gallery on this site renders genuine structures from this dataset,
            published under the CC BY 4.0 licence with the attribution above. The full curated
            table is not distributed through the website.
          </ScopeNote>
        </Card>
      </Section>
    </>
  )
}
