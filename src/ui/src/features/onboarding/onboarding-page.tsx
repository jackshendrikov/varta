import { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate } from 'react-router'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { api } from '@/lib/api/client'
import { ApiFailure, unwrap } from '@/lib/api/errors'
import { currentUserQuery, type UserProfile } from '@/features/auth/session'

const steps = [
  {
    title: 'Звідки дані',
    body:
      'Varta працює з відкритими даними Prozorro про завершені закупівлі. Це не весь ' +
      'ринок: записів, яких немає у відкритому джерелі, тут немає. Період і дату ' +
      'отримання даних видно на головній сторінці.',
  },
  {
    title: 'Що означає пріоритет',
    body:
      'Група пріоритету (A, B, C) і місце серед схожих за сумою процедур показують, які процедури ' +
      'варто переглянути першими. Це не ймовірність порушення і не доказ. Для частини процедур ' +
      'модельного бала немає. Черга за предметними індикаторами впорядковує процедури поза областю ' +
      'моделі за правилами I1-I4 та рівнями I-1, I-2, I-3. Рівень не є балом. У картці є правовий ' +
      'контекст: поріг і режим оприлюднення за датою процедури.',
  },
  {
    title: 'Як фіксувати висновок',
    body:
      'Висновок означає вашу думку про сигнал, а не юридичне рішення. Для нього потрібне ' +
      'обґрунтування, а для підтвердженого ризику ще й доказ. Висновки приватні, ' +
      'зберігаються в розділі «Мої перевірки» і не є незалежною перевіркою моделі.',
  },
]

export function OnboardingPage() {
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const [step, setStep] = useState(0)
  const isLast = step === steps.length - 1

  const finish = useMutation({
    mutationFn: async (profile: UserProfile) =>
      unwrap(
        await api.PATCH('/api/v1/me/preferences', {
          body: {
            onboarding_completed: true,
            expected_revision: profile.preferences_revision,
          },
        }),
      ),
    onSuccess: (updated, profile) => {
      const current = queryClient.getQueryData(currentUserQuery.queryKey)
      if (current?.id !== profile.id || current.preferences_revision !== profile.preferences_revision) return
      queryClient.setQueryData(currentUserQuery.queryKey, updated)
      navigate('/dashboard', { replace: true })
    },
    onError: (error) => {
      if (error instanceof ApiFailure && error.status === 409) {
        void queryClient.invalidateQueries(currentUserQuery)
      }
    },
  })

  function complete() {
    const profile = queryClient.getQueryData(currentUserQuery.queryKey)
    if (profile) finish.mutate(profile)
  }

  const failure = finish.error ? describeFinishError(finish.error) : null
  const current = steps[step]
  if (!current) return null

  return (
    <div className="mx-auto max-w-2xl space-y-7">
      <div>
        <p className="eyebrow">Перед початком</p>
        <h1>Як читати Varta</h1>
        <p className="page-description">
          Три короткі пояснення. Їх можна повторно переглянути в розділі «Як працює Varta».
        </p>
      </div>

      <Card className="space-y-5" aria-live="polite">
        <p className="text-sm font-semibold text-primary">
          Крок {step + 1} з {steps.length}
        </p>
        <h2 className="text-xl font-semibold">{current.title}</h2>
        <p className="text-sm leading-7 text-muted-foreground">{current.body}</p>
        <ol className="flex gap-2" aria-label="Прогрес">
          {steps.map((item, index) => (
            <li
              key={item.title}
              aria-current={index === step ? 'step' : undefined}
              className={`h-1.5 flex-1 rounded-full ${index <= step ? 'bg-primary' : 'bg-muted'}`}
            />
          ))}
        </ol>
      </Card>

      {failure && (
        <p role="alert" className="text-sm text-attention">
          {failure}
        </p>
      )}

      <div className="flex flex-wrap items-center gap-3">
        <Button variant="outline" onClick={() => setStep((value) => Math.max(0, value - 1))} disabled={step === 0}>
          Назад
        </Button>
        {isLast ? (
          <Button onClick={complete} disabled={finish.isPending}>
            {finish.isPending ? 'Зберігаємо…' : 'Почати роботу'}
          </Button>
        ) : (
          <Button onClick={() => setStep((value) => value + 1)}>Далі</Button>
        )}
        <Button variant="ghost" onClick={complete} disabled={finish.isPending}>
          Пропустити
        </Button>
        <Link to="/methodology" className="ml-auto text-sm font-semibold text-primary">
          Як працює Varta
        </Link>
      </div>
    </div>
  )
}

function describeFinishError(error: unknown): string {
  if (error instanceof ApiFailure && error.status === 409) {
    return 'Налаштування змінилися в іншій вкладці. Спробуйте ще раз.'
  }
  return 'Не вдалося зберегти. Спробуйте ще раз.'
}
