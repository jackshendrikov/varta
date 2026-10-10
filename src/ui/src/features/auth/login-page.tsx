import { useEffect, useState, type FormEvent } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useNavigate, useSearchParams } from 'react-router'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { api } from '@/lib/api/client'
import { ApiFailure, unwrap } from '@/lib/api/errors'
import { resetCsrfToken } from '@/lib/api/csrf'
import { startNewSession } from '@/lib/session-epoch'
import { currentUserQuery } from './session'
import { safeReturnTo } from './return-to'

type Challenge = { challengeId: string; retryAt: number }

export function LoginPage() {
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const [params] = useSearchParams()
  const returnTo = safeReturnTo(params.get('returnTo'))
  const [email, setEmail] = useState('')
  const [code, setCode] = useState('')
  const [challenge, setChallenge] = useState<Challenge | null>(null)
  const now = useNow(challenge !== null)

  const start = useMutation({
    mutationFn: async (address: string) =>
      unwrap(
        await api.POST('/api/v1/auth/email/start', {
          body: { email: address },
        }),
      ),
    onSuccess: (data) => {
      setChallenge({
        challengeId: data.challenge_id,
        retryAt: Date.now() + data.retry_after_seconds * 1000,
      })
      setCode('')
    },
  })

  const verify = useMutation({
    mutationFn: async (input: { challengeId: string; code: string }) =>
      unwrap(
        await api.POST('/api/v1/auth/email/verify', {
          body: { challenge_id: input.challengeId, code: input.code },
        }),
      ),
    onSuccess: async (data) => {
      // Кеш попереднього користувача не має пережити вхід нового.
      startNewSession()
      queryClient.removeQueries()
      resetCsrfToken()
      await queryClient.fetchQuery(currentUserQuery)
      navigate(data.onboarding_completed ? returnTo : '/onboarding', {
        replace: true,
      })
    },
  })

  function submitEmail(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    start.mutate(email.trim())
  }

  function submitCode(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!challenge) return
    verify.mutate({ challengeId: challenge.challengeId, code })
  }

  const startError = describeError(start.error, 'start')
  const verifyError = describeError(verify.error, 'verify')
  const secondsLeft = challenge ? Math.max(0, Math.ceil((challenge.retryAt - now) / 1000)) : 0

  return (
    <main className="login-layout">
      <div className="w-full max-w-md space-y-7">
        <div className="flex translate-y-6 justify-center">
          <img src="/varta-mark.svg" width="96" height="96" alt="Varta" />
        </div>
        <div className="text-center">
          <h1>Увійти до Varta</h1>
          <p className="page-description">
            Введіть робочу адресу електронної пошти. Ми надішлемо одноразовий шестизначний код. Пароль не потрібен.
          </p>
        </div>

        {!challenge ? (
          <Card>
            <form className="space-y-5" onSubmit={submitEmail} noValidate>
              <div className="space-y-2">
                <label className="text-sm font-semibold" htmlFor="login-email">
                  Електронна пошта
                </label>
                <input
                  id="login-email"
                  type="email"
                  name="email"
                  autoComplete="email"
                  required
                  maxLength={254}
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  aria-describedby={startError ? 'login-email-error' : undefined}
                  aria-invalid={startError ? true : undefined}
                  className="field"
                />
              </div>
              {startError && (
                <p id="login-email-error" role="alert" className="text-sm text-attention">
                  {startError}
                </p>
              )}
              <Button type="submit" disabled={start.isPending || email.trim() === ''}>
                {start.isPending ? 'Надсилаємо…' : 'Надіслати код'}
              </Button>
              <p className="text-xs leading-6 text-muted-foreground">
                Вхід доступний запрошеним користувачам. Якщо ваша адреса має доступ, лист із кодом надійде за кілька
                хвилин.
              </p>
            </form>
          </Card>
        ) : (
          <Card>
            <form className="space-y-5" onSubmit={submitCode} noValidate>
              <div className="space-y-2">
                <label className="text-sm font-semibold" htmlFor="login-code">
                  Код із листа
                </label>
                <input
                  id="login-code"
                  name="code"
                  inputMode="numeric"
                  autoComplete="one-time-code"
                  pattern="[0-9]{6}"
                  maxLength={6}
                  required
                  value={code}
                  onChange={(event) => setCode(event.target.value.replace(/\D/g, ''))}
                  aria-describedby={verifyError ? 'login-code-error' : 'login-code-hint'}
                  aria-invalid={verifyError ? true : undefined}
                  className="field text-center text-xl tracking-[0.3em]"
                />
                <p id="login-code-hint" className="text-xs text-muted-foreground">
                  Код дійсний 10 хвилин і діє для п'яти спроб.
                </p>
              </div>
              {verifyError && (
                <p id="login-code-error" role="alert" className="text-sm text-attention">
                  {verifyError}
                </p>
              )}
              <Button type="submit" disabled={verify.isPending || code.length !== 6}>
                {verify.isPending ? 'Перевіряємо…' : 'Увійти'}
              </Button>
              <div className="flex flex-wrap items-center gap-3">
                <Button
                  variant="ghost"
                  disabled={start.isPending || verify.isPending}
                  onClick={() => {
                    setChallenge(null)
                    setCode('')
                    start.reset()
                    verify.reset()
                  }}
                >
                  Змінити адресу
                </Button>
                <div className="flex items-center gap-2">
                  <Button
                    type="button"
                    variant="outline"
                    disabled={secondsLeft > 0 || start.isPending}
                    aria-describedby={secondsLeft > 0 ? 'login-resend-countdown' : undefined}
                    onClick={() => start.mutate(email.trim())}
                  >
                    Надіслати ще раз
                  </Button>
                  {secondsLeft > 0 && (
                    <span
                      id="login-resend-countdown"
                      className="whitespace-nowrap text-xs tabular-nums text-muted-foreground"
                    >
                      через {secondsLeft} с
                    </span>
                  )}
                </div>
              </div>
              {startError && (
                <p role="alert" className="text-sm text-attention">
                  {startError}
                </p>
              )}
            </form>
          </Card>
        )}
        <p className="text-center text-sm text-muted-foreground">Аналіз відкритих даних Prozorro</p>
      </div>
    </main>
  )
}

function describeError(error: unknown, step: 'start' | 'verify'): string | null {
  if (!error) return null
  if (!(error instanceof ApiFailure)) {
    return 'Немає зв’язку із сервісом. Перевірте з’єднання та спробуйте ще раз.'
  }
  if (error.status === 429) {
    const wait = error.retryAfterSeconds
    return wait ? `Забагато спроб. Спробуйте через ${wait} с.` : 'Забагато спроб. Спробуйте трохи пізніше.'
  }
  if (error.status === 503) return 'Вхід тимчасово недоступний. Спробуйте пізніше.'
  if (step === 'verify' && (error.status === 401 || error.status === 422)) {
    return 'Код неправильний або прострочений. Запросіть новий код.'
  }
  if (error.status === 422) return 'Перевірте адресу електронної пошти.'
  return 'Не вдалося виконати дію. Спробуйте ще раз.'
}

/** Поточний час, що оновлюється раз на секунду лише поки діє відлік. */
function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    const id = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(id)
  }, [active])
  return now
}
