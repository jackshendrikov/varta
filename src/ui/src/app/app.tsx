import { Navigate, Route, Routes } from 'react-router'
import { LoginPage } from '@/features/auth/login-page'
import { RequireSession } from '@/features/auth/require-session'
import { DashboardPage } from '@/features/dashboard/dashboard-page'
import { OnboardingPage } from '@/features/onboarding/onboarding-page'
import { TendersPage } from '@/features/tenders/tenders-page'
import { BuyerPage } from '@/features/buyers/buyer-page'
import { BuyersPage } from '@/features/buyers/buyers-page'
import { TenderPage } from '@/features/tender-detail/tender-page'
import { CasePage } from '@/features/cases/case-page'
import { CasesPage } from '@/features/cases/cases-page'
import { SavedSearchesPage } from '@/features/saved-searches/saved-searches-page'
import { AppShell } from './app-shell'
import { AnalyticsPage } from '@/features/analytics/analytics-page'
import { MethodologyPage } from '@/features/methodology/methodology-page'
import { WatchlistPage } from '@/features/watchlist/watchlist-page'
import { NotFoundPage } from './pages'

export function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route element={<AppShell />}>
        <Route index element={<Navigate to="/dashboard" replace />} />
        <Route path="/methodology" element={<MethodologyPage />} />
        <Route element={<RequireSession />}>
          <Route path="/onboarding" element={<OnboardingPage />} />
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/tenders" element={<TendersPage />} />
          <Route path="/tenders/:id" element={<TenderPage />} />
          <Route path="/watchlist" element={<WatchlistPage />} />
          <Route path="/buyers" element={<BuyersPage />} />
          <Route path="/buyers/:id" element={<BuyerPage />} />
          <Route path="/cases" element={<CasesPage />} />
          <Route path="/cases/:id" element={<CasePage />} />
          <Route path="/saved-searches" element={<SavedSearchesPage />} />
          <Route path="/analytics" element={<AnalyticsPage />} />
        </Route>
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  )
}
