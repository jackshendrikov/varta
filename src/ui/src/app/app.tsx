import { lazy, Suspense } from 'react'
import { Navigate, Route, Routes } from 'react-router'
import { LoadingState } from '@/components/states'
import { AppShell } from './app-shell'
import { MethodologyPage, NotFoundPage, WorkspacePage } from './pages'
import { navigation } from './navigation'

const ComponentPreview = import.meta.env.DEV
  ? lazy(() => import('@/dev/component-preview'))
  : null

export function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<Navigate to="/dashboard" replace />} />
        {navigation
          .filter(({ to }) => to !== '/methodology')
          .map(({ to }) => (
            <Route key={to} path={`${to}/*`} element={<WorkspacePage />} />
          ))}
        <Route path="/methodology" element={<MethodologyPage />} />
        <Route path="/login" element={<WorkspacePage />} />
        {ComponentPreview && (
          <Route
            path="/dev/components"
            element={
              <Suspense fallback={<LoadingState />}>
                <ComponentPreview />
              </Suspense>
            }
          />
        )}
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  )
}
