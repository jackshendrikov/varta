import { lazy, Suspense } from 'react'
import { Navigate, Route, Routes } from 'react-router'
import { LoadingState } from '@/components/states'
import { LoginPage } from '@/features/auth/login-page'
import { RequireSession } from '@/features/auth/require-session'
import { DashboardPage } from '@/features/dashboard/dashboard-page'
import { OnboardingPage } from '@/features/onboarding/onboarding-page'
import { TendersPage } from '@/features/tenders/tenders-page'
import { BuyerPage } from '@/features/buyers/buyer-page'
import { BuyersPage } from '@/features/buyers/buyers-page'
import { TenderPage } from '@/features/tender-detail/tender-page'
import { AppShell } from './app-shell'
import { MethodologyPage, NotFoundPage, WorkspacePage } from './pages'
import { navigation } from './navigation'

const ComponentPreview = import.meta.env.DEV
  ? lazy(() => import('@/dev/component-preview'))
  : null

// Розділи, які ще готуються; свої сторінки мають окремі маршрути вище.
const placeholderRoutes = navigation.filter(
  ({ to }) =>
    !['/dashboard', '/tenders', '/buyers', '/methodology'].includes(to),
)

export function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<Navigate to="/dashboard" replace />} />
        <Route path="/login" element={<LoginPage />} />
        <Route path="/methodology" element={<MethodologyPage />} />
        <Route element={<RequireSession />}>
          <Route path="/onboarding" element={<OnboardingPage />} />
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/tenders" element={<TendersPage />} />
          <Route path="/tenders/:id" element={<TenderPage />} />
          <Route path="/buyers" element={<BuyersPage />} />
          <Route path="/buyers/:id" element={<BuyerPage />} />
          {placeholderRoutes.map(({ to }) => (
            <Route key={to} path={`${to}/*`} element={<WorkspacePage />} />
          ))}
        </Route>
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
