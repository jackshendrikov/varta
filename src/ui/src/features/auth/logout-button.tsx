import { useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate } from 'react-router'
import { LogOut } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { resetCsrfToken } from '@/lib/api/csrf'
import { api } from '@/lib/api/client'
import { clearAllDrafts, hasUnsavedDrafts } from '@/features/cases/draft-store'
import { startNewSession } from '@/lib/session-epoch'
import { currentUserQuery } from './session'

/** Відкликає сесію на сервері й лише потім очищає приватний кеш. */
export function LogoutButton() {
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const me = useQuery(currentUserQuery)
  const [failed, setFailed] = useState(false)
  const [confirming, setConfirming] = useState(false)

  if (!me.data) return null

  // Кеш очищається лише після підтвердження відкликання або якщо сесії вже немає (401).
  async function logout() {
    setFailed(false)
    setConfirming(false)
    try {
      const { response } = await api.POST('/api/v1/auth/logout')
      if (!response.ok && response.status !== 401) {
        setFailed(true)
        return
      }
    } catch {
      setFailed(true)
      return
    }
    startNewSession()
    queryClient.clear()
    clearAllDrafts()
    resetCsrfToken()
    navigate('/login', { replace: true })
  }

  return (
    <div className="flex items-center gap-2">
      {failed && (
        <span role="alert" className="text-xs text-attention">
          Не вдалося завершити сеанс. Спробуйте ще раз.
        </span>
      )}
      {confirming ? (
        <div role="alert" className="flex flex-wrap items-center gap-2 text-xs">
          <span>Є незбережені чернетки. Вони зникнуть після виходу.</span>
          <Button variant="outline" onClick={() => void logout()} className="text-sm">
            Вийти без збереження
          </Button>
          <Button variant="ghost" onClick={() => setConfirming(false)} className="text-sm">
            Залишитись
          </Button>
        </div>
      ) : (
        <Button
          variant="ghost"
          onClick={() => (hasUnsavedDrafts() ? setConfirming(true) : void logout())}
          className="text-sm"
        >
          <LogOut aria-hidden="true" />
          <span>Вийти</span>
        </Button>
      )}
    </div>
  )
}
