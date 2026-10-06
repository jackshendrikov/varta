import { useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate } from 'react-router'
import { LogOut } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { resetCsrfToken } from '@/lib/api/csrf'
import { api } from '@/lib/api/client'
import { currentUserQuery } from './session'

/** Відкликає сесію на сервері й лише потім очищає приватний кеш. */
export function LogoutButton() {
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const me = useQuery(currentUserQuery)
  const [failed, setFailed] = useState(false)

  if (!me.data) return null

  // Кеш очищається лише після підтвердження відкликання або якщо сесії вже немає (401).
  async function logout() {
    setFailed(false)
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
    queryClient.clear()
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
      <Button variant="ghost" onClick={() => void logout()} className="text-sm">
        <LogOut aria-hidden="true" />
        <span>Вийти</span>
      </Button>
    </div>
  )
}
