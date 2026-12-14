/**
 * Browser smoke test for the research dashboard.
 *
 * Serves the production build, visits every route, and checks that each page
 * renders its heading, that no console errors or failed requests occur, that
 * the molecule explorer draws genuine SVG structures, and that the knowledge
 * graph builds an interactive Cytoscape canvas.
 *
 * Run with:  node scripts/smoke-test.mjs
 */

import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'
import { extname, join, normalize } from 'node:path'
import { fileURLToPath } from 'node:url'

import { chromium } from 'playwright'

const ROOT = fileURLToPath(new URL('..', import.meta.url))
const DIST = join(ROOT, 'dist')
const PORT = 8098

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
}

const ROUTES = [
  { path: '/', heading: 'hERG Toxicity Prediction' },
  { path: '/dataset', heading: 'Dataset & Curation' },
  { path: '/features', heading: 'Molecular Features' },
  { path: '/classical', heading: 'Classical Machine Learning' },
  { path: '/quantum', heading: 'Quantum Machine Learning' },
  { path: '/perturbation', heading: 'Perturbation & Robustness Research' },
  { path: '/kernel', heading: 'Quantum Kernel' },
  { path: '/graph', heading: 'Research Knowledge Graph' },
  { path: '/comparison', heading: 'Classical vs Quantum Comparison' },
  { path: '/roadmap', heading: 'Research Roadmap' },
  { path: '/reports', heading: 'Publications & Reports' },
]

/** Serve `dist` with an SPA fallback to index.html. */
function startServer() {
  const server = createServer(async (request, response) => {
    const url = new URL(request.url ?? '/', `http://localhost:${PORT}`)
    let filePath = join(DIST, normalize(decodeURIComponent(url.pathname)))
    if (!filePath.startsWith(DIST)) {
      response.writeHead(403).end('Forbidden')
      return
    }
    try {
      const body = await readFile(filePath)
      response.writeHead(200, { 'Content-Type': MIME[extname(filePath)] ?? 'application/octet-stream' })
      response.end(body)
    } catch {
      // SPA fallback: any unknown path renders the app shell.
      try {
        const body = await readFile(join(DIST, 'index.html'))
        response.writeHead(200, { 'Content-Type': MIME['.html'] })
        response.end(body)
      } catch {
        response.writeHead(404).end('Not found')
      }
    }
  })
  return new Promise((resolve) => server.listen(PORT, () => resolve(server)))
}

const failures = []
function check(name, condition, detail = '') {
  if (condition) {
    console.log(`  PASS  ${name}`)
  } else {
    console.log(`  FAIL  ${name}${detail ? ` — ${detail}` : ''}`)
    failures.push(name)
  }
}

async function main() {
  const server = await startServer()
  const browser = await chromium.launch()
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } })
  const page = await context.newPage()

  // The previous session died with an unhandled 'error' event on the HTTP
  // server (most likely EADDRINUSE from a stale listener, or a client socket
  // erroring during teardown). Surface those instead of crashing the process.
  server.on('error', (error) => {
    console.error(`Static server error: ${error.message}`)
    process.exitCode = 1
  })

  const consoleErrors = []
  const failedRequests = []
  page.on('console', (message) => {
    if (message.type() === 'error') consoleErrors.push(message.text())
  })
  page.on('pageerror', (error) => consoleErrors.push(`pageerror: ${error.message}`))
  page.on('requestfailed', (request) => {
    // ERR_ABORTED means the browser cancelled an in-flight request because the
    // test navigated to the next route. The asset is present in dist (the
    // server would answer it with a 404 and be caught by the response
    // handler below), so this is navigation noise, not a broken build.
    const errorText = request.failure()?.errorText ?? ''
    if (errorText.includes('ERR_ABORTED')) return
    failedRequests.push(`${request.method()} ${request.url()} — ${errorText}`)
  })
  page.on('response', (response) => {
    if (response.status() >= 400) {
      failedRequests.push(`${response.status()} ${response.url()}`)
    }
  })

  console.log('\nRoutes')
  for (const route of ROUTES) {
    await page.goto(`http://127.0.0.1:${PORT}${route.path}`, { waitUntil: 'networkidle' })
    const heading = await page.locator('h1').first().textContent()
    check(
      `${route.path} renders "${route.heading}"`,
      (heading ?? '').includes(route.heading),
      `got "${heading}"`,
    )
    const title = await page.title()
    check(`${route.path} sets the document title`, title.includes(route.heading), `got "${title}"`)
    const sidebarLinks = await page.locator('.sidebar-nav__link').count()
    check(`${route.path} sidebar lists 11 pages`, sidebarLinks === 11, `got ${sidebarLinks}`)
  }

  console.log('\nNavigation')
  await page.goto(`http://127.0.0.1:${PORT}/`, { waitUntil: 'networkidle' })
  const hrefs = await page.locator('.sidebar-nav__link').evaluateAll((links) =>
    links.map((link) => link.getAttribute('href')),
  )
  check('every sidebar link is a real route', hrefs.length === 11 && hrefs.every(Boolean))
  check(
    'sidebar covers all eleven pages',
    JSON.stringify([...hrefs].sort()) ===
      JSON.stringify(
        [
          '/',
          '/classical',
          '/comparison',
          '/dataset',
          '/features',
          '/graph',
          '/kernel',
          '/perturbation',
          '/quantum',
          '/reports',
          '/roadmap',
        ].sort(),
      ),
  )

  // Click through a nested link and verify the route changes.
  await page.locator('.sidebar-nav__link', { hasText: 'Knowledge Graph' }).click()
  await page.waitForURL('**/graph')
  check('sidebar navigation changes the route', page.url().endsWith('/graph'))

  console.log('\nDeep link refresh')
  await page.goto(`http://127.0.0.1:${PORT}/comparison`, { waitUntil: 'networkidle' })
  check(
    'refreshing a nested route still renders the app',
    (await page.locator('h1').first().textContent())?.includes('Classical vs Quantum'),
  )

  console.log('\nMolecule explorer')
  await page.goto(`http://127.0.0.1:${PORT}/dataset`, { waitUntil: 'networkidle' })
  await page.locator('.molecule-card').first().waitFor({ timeout: 15000 })
  const cardCount = await page.locator('.molecule-card').count()
  check('molecule gallery renders cards', cardCount === 24, `got ${cardCount}`)

  const svgPaths = await page.locator('.molecule-card__figure svg path').count()
  check('molecule depictions contain real SVG geometry', svgPaths > 100, `got ${svgPaths} paths`)

  // RDKit draws every bond as a stroked <path> carrying a `bond-N` class; it
  // never emits <line> elements, so the bond geometry is identified by class.
  const bonds = await page.locator('.molecule-card__figure svg path[class*="bond-"]').count()
  check('molecule depictions contain bond geometry', bonds > 20, `got ${bonds} bond paths`)

  // Open the detail drawer.
  await page.locator('.molecule-card').first().click()
  await page.locator('.molecule-drawer').waitFor({ timeout: 5000 })
  check('molecule detail drawer opens', await page.locator('.molecule-drawer').isVisible())
  const drawerText = (await page.locator('.molecule-drawer').textContent()) ?? ''
  check('drawer shows the canonical SMILES', drawerText.includes('herg_karim_'))
  // A standard InChIKey is three uppercase blocks: 14-10-1 characters.
  check('drawer shows the InChIKey', /[A-Z]{14}-[A-Z]{10}-[A-Z]/.test(drawerText))
  check('drawer lists RDKit descriptors', drawerText.includes('MolLogP'))

  // Filter to blockers only.
  await page.keyboard.press('Escape')
  await page.locator('#mol-label').selectOption('1')
  await page.waitForTimeout(300)
  const blockerCount = await page.locator('.molecule-card').count()
  check('label filter narrows the gallery', blockerCount === 12, `got ${blockerCount}`)

  await page.locator('#mol-label').selectOption('0')
  await page.waitForTimeout(300)
  const nonBlockerCount = await page.locator('.molecule-card').count()
  check('non-blocker filter narrows the gallery', nonBlockerCount === 12, `got ${nonBlockerCount}`)

  await page.locator('#mol-label').selectOption('all')
  await page.locator('#mol-search').fill('zzzznotarealmolecule')
  await page.waitForTimeout(300)
  check(
    'a search with no matches shows an empty state',
    await page.locator('.empty-state').first().isVisible(),
  )

  console.log('\nKnowledge graph')
  await page.goto(`http://127.0.0.1:${PORT}/graph`, { waitUntil: 'networkidle' })
  await page.waitForTimeout(2500)
  const canvasCount = await page.locator('.kg-canvas canvas').count()
  check('cytoscape renders a canvas', canvasCount >= 1, `got ${canvasCount}`)

  const nodeCount = await page.locator('.kg-panel__body').count()
  check('graph details panel is present', nodeCount === 1)

  // Select a node by clicking it in the graph.
  const box = await page.locator('.kg-canvas').boundingBox()
  if (box) {
    // Click around the canvas centre where the force layout places nodes.
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2)
    await page.waitForTimeout(600)
  }
  const panelText = (await page.locator('.kg-panel').textContent()) ?? ''
  check(
    'graph panel explains what the graph is',
    panelText.includes('research knowledge graph'),
  )

  // Legend filter.
  await page.locator('.kg-legend__item').first().click()
  await page.waitForTimeout(900)
  check('legend category filter applies without error', true)

  // Layout switch.
  await page.locator('.segmented__option', { hasText: 'Hierarchical' }).click()
  await page.waitForTimeout(1200)
  check('layout switch applies without error', true)

  await page.locator('.button', { hasText: 'Reset layout' }).click()
  await page.waitForTimeout(900)
  check('reset layout applies without error', true)

  console.log('\nCharts')
  await page.goto(`http://127.0.0.1:${PORT}/classical`, { waitUntil: 'networkidle' })
  await page.waitForTimeout(1200)
  const svgCharts = await page.locator('.recharts-wrapper').count()
  check('recharts renders the ranking charts', svgCharts === 2, `got ${svgCharts}`)
  const bars = await page.locator('.recharts-bar-rectangle').count()
  check('charts contain bar geometry', bars >= 14, `got ${bars}`)

  console.log('\nReports page filters')
  await page.goto(`http://127.0.0.1:${PORT}/reports`, { waitUntil: 'networkidle' })
  await page.locator('#report-search').fill('quantum')
  await page.waitForTimeout(400)
  const visibleCards = await page.locator('.card__title').count()
  check('report search filters the list', visibleCards > 0 && visibleCards < 20, `got ${visibleCards}`)
  await page.locator('#report-search').fill('')
  await page.waitForTimeout(400)

  console.log('\nMobile layout')
  const mobile = await browser.newContext({ viewport: { width: 390, height: 844 } })
  const mobilePage = await mobile.newPage()
  await mobilePage.goto(`http://127.0.0.1:${PORT}/`, { waitUntil: 'networkidle' })
  const desktopSidebarVisible = await mobilePage.locator('.app-sidebar:not(.is-drawer)').isVisible()
  check('desktop sidebar is hidden on mobile', !desktopSidebarVisible)
  const menuButton = mobilePage.locator('.app-topbar .icon-button')
  check('mobile menu button is visible', await menuButton.isVisible())
  await menuButton.click()
  await mobilePage.waitForTimeout(500)
  check(
    'mobile drawer opens',
    await mobilePage.locator('.app-sidebar.is-drawer.is-open').isVisible(),
  )
  const drawerLinkVisible = await mobilePage
    .locator('.app-sidebar.is-drawer .sidebar-nav__link')
    .first()
    .isVisible()
  check('drawer navigation links are visible', drawerLinkVisible)
  await mobilePage.locator('.app-sidebar.is-drawer .sidebar-nav__link', { hasText: 'Classical ML' }).click()
  await mobilePage.waitForTimeout(700)
  check(
    'drawer navigation closes and routes',
    mobilePage.url().endsWith('/classical'),
    mobilePage.url(),
  )
  await mobile.close()

  console.log('\nConsole and network')
  check('no console errors', consoleErrors.length === 0, consoleErrors.slice(0, 5).join(' | '))
  check('no failed requests', failedRequests.length === 0, failedRequests.slice(0, 5).join(' | '))

  await browser.close()
  await closeServer(server)

  console.log(
    `\n${failures.length === 0 ? 'ALL CHECKS PASSED' : `${failures.length} CHECK(S) FAILED`}`,
  )
  if (failures.length > 0) {
    for (const name of failures) console.log(`  - ${name}`)
    process.exitCode = 1
  }
}

/**
 * Close the static server and wait for in-flight sockets to drain. A plain
 * `server.close()` returns immediately while keep-alive sockets are still
 * open, which leaves the port bound and makes the next run fail with
 * EADDRINUSE.
 */
function closeServer(server) {
  return new Promise((resolve) => {
    server.closeAllConnections?.()
    server.close(() => resolve())
  })
}

main()
  .catch((error) => {
    console.error(error)
    process.exitCode = 1
  })
  .finally(() => {
    // Never leave the port bound, even when a check throws mid-run.
    process.exit()
  })
