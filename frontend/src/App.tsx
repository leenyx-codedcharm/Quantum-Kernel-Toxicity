import { lazy, Suspense } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'

import { Layout } from '@/components/Layout'
import { LoadingState } from '@/components/ui'

import OverviewPage from '@/pages/OverviewPage'

// The knowledge graph pulls in Cytoscape and the chart pages pull in Recharts.
// Splitting them keeps the initial payload of the other pages small.
const DatasetPage = lazy(() => import('@/pages/DatasetPage'))
const FeaturesPage = lazy(() => import('@/pages/FeaturesPage'))
const ClassicalPage = lazy(() => import('@/pages/ClassicalPage'))
const QuantumPage = lazy(() => import('@/pages/QuantumPage'))
const PerturbationPage = lazy(() => import('@/pages/PerturbationPage'))
const KernelPage = lazy(() => import('@/pages/KernelPage'))
const GraphPage = lazy(() => import('@/pages/GraphPage'))
const ComparisonPage = lazy(() => import('@/pages/ComparisonPage'))
const RoadmapPage = lazy(() => import('@/pages/RoadmapPage'))
const ReportsPage = lazy(() => import('@/pages/ReportsPage'))

export function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<OverviewPage />} />
        <Route
          path="dataset"
          element={
            <Suspense fallback={<LoadingState message="Loading dataset…" />}>
              <DatasetPage />
            </Suspense>
          }
        />
        <Route
          path="features"
          element={
            <Suspense fallback={<LoadingState message="Loading features…" />}>
              <FeaturesPage />
            </Suspense>
          }
        />
        <Route
          path="classical"
          element={
            <Suspense fallback={<LoadingState message="Loading benchmark…" />}>
              <ClassicalPage />
            </Suspense>
          }
        />
        <Route
          path="quantum"
          element={
            <Suspense fallback={<LoadingState message="Loading quantum results…" />}>
              <QuantumPage />
            </Suspense>
          }
        />
        <Route
          path="perturbation"
          element={
            <Suspense fallback={<LoadingState message="Loading perturbation results…" />}>
              <PerturbationPage />
            </Suspense>
          }
        />
        <Route
          path="kernel"
          element={
            <Suspense fallback={<LoadingState message="Loading kernel results…" />}>
              <KernelPage />
            </Suspense>
          }
        />
        <Route
          path="graph"
          element={
            <Suspense fallback={<LoadingState message="Loading knowledge graph…" />}>
              <GraphPage />
            </Suspense>
          }
        />
        <Route
          path="comparison"
          element={
            <Suspense fallback={<LoadingState message="Loading comparison…" />}>
              <ComparisonPage />
            </Suspense>
          }
        />
        <Route
          path="roadmap"
          element={
            <Suspense fallback={<LoadingState message="Loading roadmap…" />}>
              <RoadmapPage />
            </Suspense>
          }
        />
        <Route
          path="reports"
          element={
            <Suspense fallback={<LoadingState message="Loading reports…" />}>
              <ReportsPage />
            </Suspense>
          }
        />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}
