import type { ReactNode } from 'react'
import { Info } from 'lucide-react'

/* ------------------------------------------------------------------ */
/* Cards                                                              */
/* ------------------------------------------------------------------ */

export function Card({
  title,
  subtitle,
  actions,
  footer,
  flush = false,
  children,
  className = '',
}: {
  title?: ReactNode
  subtitle?: ReactNode
  actions?: ReactNode
  footer?: ReactNode
  flush?: boolean
  children?: ReactNode
  className?: string
}) {
  return (
    <section className={`card ${className}`.trim()}>
      {(title || actions) && (
        <header className="card__header">
          <div>
            {title && <h2 className="card__title">{title}</h2>}
            {subtitle && <p className="card__subtitle">{subtitle}</p>}
          </div>
          {actions && <div style={{ marginLeft: 'auto' }}>{actions}</div>}
        </header>
      )}
      <div className={`card__body${flush ? ' card__body--flush' : ''}`}>{children}</div>
      {footer && <div className="card__footer">{footer}</div>}
    </section>
  )
}

export function Section({
  title,
  lede,
  children,
}: {
  title?: ReactNode
  lede?: ReactNode
  children: ReactNode
}) {
  return (
    <section className="section">
      {title && <h2 className="section__title">{title}</h2>}
      {lede && <p className="section__lede">{lede}</p>}
      {children}
    </section>
  )
}

export function Grid({
  variant = 'auto',
  children,
}: {
  variant?: '2' | '3' | '4' | 'auto' | 'auto-lg'
  children: ReactNode
}) {
  const className =
    variant === 'auto' ? 'grid grid--auto' : variant === 'auto-lg' ? 'grid grid--auto-lg' : `grid grid--${variant}`
  return <div className={className}>{children}</div>
}

/* ------------------------------------------------------------------ */
/* Statistics                                                         */
/* ------------------------------------------------------------------ */

export type StatTone = 'sage' | 'blue' | 'lavender' | 'peach' | 'butter' | 'plain'

export function StatTile({
  label,
  value,
  unit,
  note,
  tone = 'plain',
  small = false,
}: {
  label: string
  value: string | number
  unit?: string
  note?: ReactNode
  tone?: StatTone
  small?: boolean
}) {
  const toneClass = tone === 'plain' ? '' : ` stat--${tone}`
  return (
    <div className={`stat${toneClass}`}>
      <p className="stat__label">{label}</p>
      <p className={`stat__value${small ? ' stat__value--sm' : ''}`}>
        {value}
        {unit && <span style={{ fontSize: '0.6em', marginLeft: '0.25em' }}>{unit}</span>}
      </p>
      {note && <p className="stat__note">{note}</p>}
    </div>
  )
}

export function StatGrid({ children }: { children: ReactNode }) {
  return <div className="grid grid--auto">{children}</div>
}

/* ------------------------------------------------------------------ */
/* Scope notes and badges                                             */
/* ------------------------------------------------------------------ */

export type ScopeTone = 'info' | 'neutral' | 'success'

/**
 * A note that qualifies the scope of a number: which split, which cohort and
 * which procedure produced it. Used to keep development-cohort results from
 * being read as final test performance.
 */
export function ScopeNote({
  children,
  tone = 'info',
}: {
  children: ReactNode
  tone?: ScopeTone
}) {
  return (
    <p className={`scope-note scope-note--${tone}`}>
      <Info size={14} strokeWidth={2} className="scope-note__icon" aria-hidden="true" />
      <span>{children}</span>
    </p>
  )
}

export type BadgeTone = 'sage' | 'blue' | 'lavender' | 'peach' | 'butter' | 'neutral'

export function Badge({
  children,
  tone = 'neutral',
}: {
  children: ReactNode
  tone?: BadgeTone
}) {
  return <span className={`badge badge--${tone}`}>{children}</span>
}

/* ------------------------------------------------------------------ */
/* Tables                                                             */
/* ------------------------------------------------------------------ */

export interface Column<T> {
  key: string
  header: ReactNode
  /** Cell renderer. */
  render: (row: T, index: number) => ReactNode
  /** Right-align the column and use tabular numerals. */
  numeric?: boolean
  /** Column width hint. */
  width?: string
}

export function DataTable<T>({
  columns,
  rows,
  rowKey,
  caption,
  emptyMessage = 'No rows match the current filters.',
  highlight,
}: {
  columns: readonly Column<T>[]
  rows: readonly T[]
  rowKey: (row: T, index: number) => string
  caption?: ReactNode
  emptyMessage?: string
  /** Optional predicate marking a row as the headline row. */
  highlight?: (row: T) => boolean
}) {
  if (rows.length === 0) {
    return <EmptyState title="Nothing to show" detail={emptyMessage} />
  }
  return (
    <div className="table-wrap">
      <table className="data-table">
        {caption && <caption className="sr-only">{caption}</caption>}
        <thead>
          <tr>
            {columns.map((column) => (
              <th
                key={column.key}
                scope="col"
                style={column.width ? { width: column.width } : undefined}
                className={column.numeric ? 'numeric' : undefined}
              >
                {column.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr
              key={rowKey(row, index)}
              style={highlight?.(row) ? { background: 'var(--surface-sunken)' } : undefined}
            >
              {columns.map((column) => (
                <td key={column.key} className={column.numeric ? 'numeric' : undefined}>
                  {column.render(row, index)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* Definition lists                                                   */
/* ------------------------------------------------------------------ */

export function DefinitionList({
  items,
}: {
  items: readonly { term: ReactNode; definition: ReactNode }[]
}) {
  return (
    <dl className="definitions">
      {items.map((item, index) => (
        <div className="definitions__row" key={index}>
          <dt className="definitions__term">{item.term}</dt>
          <dd className="definitions__desc">{item.definition}</dd>
        </div>
      ))}
    </dl>
  )
}

/* ------------------------------------------------------------------ */
/* Timeline                                                           */
/* ------------------------------------------------------------------ */

export type TimelineState = 'done' | 'partial' | 'pending'

export function Timeline({
  items,
}: {
  items: readonly { title: string; detail: ReactNode; state: TimelineState }[]
}) {
  return (
    <ol className="timeline">
      {items.map((item, index) => (
        <li className="timeline__item" key={index}>
          <span
            className={`timeline__marker timeline__marker--${item.state}`}
            aria-hidden="true"
          />
          <div>
            <p className="timeline__title">{item.title}</p>
            <p className="timeline__detail">{item.detail}</p>
          </div>
        </li>
      ))}
    </ol>
  )
}

/* ------------------------------------------------------------------ */
/* States                                                             */
/* ------------------------------------------------------------------ */

export function EmptyState({
  title,
  detail,
}: {
  title: string
  detail?: ReactNode
}) {
  return (
    <div className="empty-state" role="status">
      <p className="empty-state__title">{title}</p>
      {detail && <p className="empty-state__detail">{detail}</p>}
    </div>
  )
}

export function LoadingState({ message = 'Loading…' }: { message?: string }) {
  return (
    <p className="loading-row" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      {message}
    </p>
  )
}

export function ErrorState({ message }: { message: string }) {
  return (
    <div className="empty-state" role="alert">
      <p className="empty-state__title">Could not load this data</p>
      <p className="empty-state__detail">{message}</p>
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* Formatting helpers                                                 */
/* ------------------------------------------------------------------ */

/** Format a metric to four decimal places. */
export function fmt4(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return value.toFixed(4)
}

/** Format a metric to three decimal places. */
export function fmt3(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return value.toFixed(3)
}

/** Format a mean ± standard deviation pair. */
export function fmtMeanStd(
  mean: number | null | undefined,
  std: number | null | undefined,
  digits = 4,
): string {
  if (mean === null || mean === undefined || Number.isNaN(mean)) return '—'
  const m = mean.toFixed(digits)
  if (std === null || std === undefined || Number.isNaN(std)) return m
  return `${m} ± ${std.toFixed(digits)}`
}

/** Turn a snake_case or kebab-case identifier into a readable label. */
export function humanise(value: string): string {
  const spaced = value.replace(/[_-]+/g, ' ').trim()
  if (!spaced) return value
  return spaced.charAt(0).toUpperCase() + spaced.slice(1)
}

/** Format a byte count for the reports page. */
export function fmtBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
