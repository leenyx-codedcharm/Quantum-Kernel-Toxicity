import { useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import {
  Atom,
  BarChart3,
  Database,
  FileText,
  Fingerprint,
  GitCompare,
  Grid3x3,
  LayoutDashboard,
  Menu,
  Route,
  Share2,
  Waves,
} from 'lucide-react'

import { PAGES, findPage } from '@/app/navigation'

const ICONS = {
  LayoutDashboard,
  Database,
  Fingerprint,
  BarChart3,
  Atom,
  Waves,
  Grid3x3,
  Share2,
  GitCompare,
  Route,
  FileText,
} as const

type IconName = keyof typeof ICONS

function NavIcon({ name }: { name: string }) {
  const Icon = ICONS[name as IconName]
  return Icon ? <Icon size={16} strokeWidth={1.75} className="sidebar-nav__icon" aria-hidden="true" /> : null
}

export function Layout() {
  const location = useLocation()
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [isMobile, setIsMobile] = useState(false)
  const page = findPage(location.pathname)

  // Track the breakpoint so the drawer is only rendered on small screens.
  // Rendering both copies unconditionally would duplicate every navigation
  // link in the accessibility tree.
  useEffect(() => {
    const query = window.matchMedia('(max-width: 900px)')
    const update = () => setIsMobile(query.matches)
    update()
    query.addEventListener('change', update)
    return () => query.removeEventListener('change', update)
  }, [])

  // Close the mobile drawer whenever the route changes.
  useEffect(() => {
    setDrawerOpen(false)
  }, [location.pathname])

  // Lock body scroll while the drawer is open.
  useEffect(() => {
    if (!drawerOpen) return
    const previous = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      document.body.style.overflow = previous
    }
  }, [drawerOpen])

  // Keep the document title in step with the page.
  useEffect(() => {
    document.title = page
      ? `${page.title} — hERG Toxicity Prediction`
      : 'hERG Toxicity Prediction — Quantum Kernel Toxicity'
  }, [page])

  // Close the drawer on Escape.
  useEffect(() => {
    if (!drawerOpen) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setDrawerOpen(false)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [drawerOpen])

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>

      {/* Persistent sidebar on desktop */}
      <aside className="app-sidebar" aria-label="Primary">
        <SidebarContent />
      </aside>

      {/* Collapsible drawer on mobile */}
      {isMobile && (
        <>
          <aside
            className={`app-sidebar is-drawer${drawerOpen ? ' is-open' : ''}`}
            aria-label="Primary"
            aria-modal="true"
            aria-hidden={!drawerOpen}
          >
            <SidebarContent />
          </aside>
          <button
            type="button"
            className={`drawer-scrim${drawerOpen ? ' is-open' : ''}`}
            onClick={() => setDrawerOpen(false)}
            tabIndex={drawerOpen ? 0 : -1}
            aria-label="Close navigation"
          />
        </>
      )}

      <div className="app-main">
        <header className="app-topbar">
          <button
            type="button"
            className="icon-button"
            onClick={() => setDrawerOpen(true)}
            aria-label="Open navigation"
            aria-expanded={drawerOpen}
          >
            <Menu size={20} strokeWidth={1.75} aria-hidden="true" />
          </button>
          <span className="app-topbar__title">hERG Toxicity Prediction</span>
          <span className="app-topbar__spacer" />
        </header>

        <main id="main-content" className="app-content" tabIndex={-1}>
          <Outlet />
        </main>

        <footer className="card__footer" style={{ borderTop: '1px solid var(--border)' }}>
          <p>
            Built from the committed research artefacts of the Quantum Kernel Toxicity
            repository. Every metric on this site is traceable to a file path shown
            alongside it.
          </p>
          <p className="sidebar-footer__license">
            Dataset: hERG-Karim — Karim et al., J Cheminform 13, 60 (2021), DOI
            10.1186/s13321-021-00541-z. Licensed CC BY 4.0.
          </p>
        </footer>
      </div>
    </div>
  )
}

function SidebarContent() {
  return (
    <>
      <div className="sidebar-brand">
        <Link to="/" className="sidebar-brand__title" style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <Atom size={18} strokeWidth={1.75} aria-hidden="true" />
          hERG Toxicity
        </Link>
        <span className="sidebar-brand__subtitle">Quantum Kernel Toxicity</span>
      </div>

      <nav className="sidebar-nav" aria-label="Sections">
        <p className="sidebar-nav__group-label">Research Platform</p>
        <ul style={{ listStyle: 'none', margin: 0, padding: 0 }}>
          {PAGES.map((item) => (
            <li key={item.path}>
              <NavLink
                to={item.path}
                end={item.path === '/'}
                className={({ isActive }) => `sidebar-nav__link${isActive ? ' is-active' : ''}`}
              >
                <NavIcon name={item.icon} />
                <span>{item.label}</span>
                <span className="sidebar-nav__index">{item.index}</span>
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>

      <div className="sidebar-footer">
        <p style={{ margin: '0 0 4px', fontWeight: 600, color: 'var(--text-secondary)' }}>
          Evaluation scope
        </p>
        <p style={{ margin: 0 }}>
          Headline numbers are development-cohort results on frozen scaffold splits. No
          locked test-partition evaluation has been performed.
        </p>
      </div>
    </>
  )
}

/** Breadcrumb trail shown above the page title. */
export function Breadcrumb({ current }: { current: string }) {
  return (
    <nav className="breadcrumb" aria-label="Breadcrumb">
      <Link to="/" className="breadcrumb__link">
        Overview
      </Link>
      <span className="breadcrumb__sep" aria-hidden="true">
        /
      </span>
      <span className="breadcrumb__current" aria-current="page">
        {current}
      </span>
    </nav>
  )
}

/** Page title block with breadcrumb and description. */
export function PageHeader({
  index,
  title,
  description,
}: {
  index: string
  title: string
  description: string
}) {
  return (
    <header className="page-header">
      <Breadcrumb current={title} />
      <div style={{ display: 'flex', alignItems: 'baseline', gap: '0.75rem' }}>
        <h1 className="page-header__title">{title}</h1>
        <span
          className="mono-value text-muted"
          style={{ fontSize: '0.75rem', marginBottom: 'var(--sp-2)' }}
          aria-hidden="true"
        >
          {index}
        </span>
      </div>
      <p className="page-header__description">{description}</p>
    </header>
  )
}
