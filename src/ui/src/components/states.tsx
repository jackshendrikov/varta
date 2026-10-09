import { AlertCircle, FolderSearch, LockKeyhole } from 'lucide-react'
import { Button } from './ui/button'
import { Card } from './ui/card'
import { Skeleton } from './ui/skeleton'

export function EmptyState({
  title = 'Поки немає даних',
  description,
  children,
}: {
  title?: string
  description: string
  children?: React.ReactNode
}) {
  return (
    <Card className="flex flex-col items-center gap-4 py-12 text-center">
      <span className="rounded-2xl bg-primary-soft p-4 text-primary">
        <FolderSearch aria-hidden="true" className="size-7" />
      </span>
      <h2 className="text-lg font-semibold">{title}</h2>
      <p className="max-w-2xl text-sm leading-7 text-muted-foreground">{description}</p>
      {children}
    </Card>
  )
}

export function ErrorState({
  title = 'Не вдалося завантажити дані',
  description = 'Спробуйте ще раз. Якщо помилка повториться, зверніться до адміністратора.',
  onRetry,
  correlationId,
}: {
  title?: string
  description?: string
  onRetry?: () => void
  correlationId?: string | null
}) {
  return (
    <Card role="alert" className="space-y-4">
      <AlertCircle aria-hidden="true" className="text-attention" />
      <h2 className="text-lg font-semibold">{title}</h2>
      <p className="text-sm leading-7 text-muted-foreground">{description}</p>
      {correlationId && <p className="break-all text-xs text-muted-foreground">Код звернення: {correlationId}</p>}
      {onRetry && (
        <Button variant="outline" onClick={onRetry}>
          Спробувати знову
        </Button>
      )}
    </Card>
  )
}

/** Публікації даних ще немає: `subject` - що саме з'явиться після неї ("Огляд", "Аналітика"). */
export function UnpublishedState({ subject }: { subject: string }) {
  return (
    <EmptyState
      title="Дані ще не опубліковано"
      description={`${subject} з’явиться після публікації даних. Тут не показуються тестові чи попередні числа.`}
    />
  )
}

/** Сховище тимчасово недоступне: це не відсутність даних, тож є повтор. */
export function StorageUnavailableState({
  onRetry,
  correlationId,
}: {
  onRetry?: () => void
  correlationId?: string | null
}) {
  return (
    <ErrorState
      title="Сховище тимчасово недоступне"
      description="Спробуйте пізніше. Якщо помилка повториться, зверніться до адміністратора."
      onRetry={onRetry}
      correlationId={correlationId}
    />
  )
}

export function LoadingState() {
  return (
    <Card role="status" aria-label="Завантаження даних" className="space-y-5">
      <span className="sr-only">Завантаження даних…</span>
      <Skeleton className="h-6 w-2/5" />
      <Skeleton className="h-4 w-full" />
      <Skeleton className="h-4 w-4/5" />
      <Skeleton className="h-20 w-full" />
    </Card>
  )
}

export function UnauthorizedState() {
  return (
    <Card className="space-y-4">
      <LockKeyhole aria-hidden="true" className="text-primary" />
      <h2 className="text-lg font-semibold">Потрібен вхід</h2>
      <p className="text-sm leading-7 text-muted-foreground">
        Увійдіть, щоб працювати з даними та власними перевірками.
      </p>
    </Card>
  )
}
