import { useId, useState, type ReactNode } from 'react'
import { ChevronDown } from 'lucide-react'
import { Card } from '@/components/ui/card'
import { cn } from '@/lib/utils'

const STORAGE_PREFIX = 'varta.section.'

function readOpen(storageKey: string): boolean {
  try {
    return sessionStorage.getItem(STORAGE_PREFIX + storageKey) !== 'closed'
  } catch {
    return true
  }
}

/**
 * Картка-секція, яку можна згорнути: заголовок завжди видимий і є кнопкою з aria-expanded.
 * Типово розгорнута; вибір користувача живе лише в межах вкладки браузера.
 */
export function CollapsibleCard({
  storageKey,
  title,
  headingId,
  className,
  headerAction,
  children,
}: {
  storageKey: string
  title: string
  headingId?: string
  className?: string
  headerAction?: ReactNode
  children: ReactNode
}) {
  const [open, setOpen] = useState(() => readOpen(storageKey))
  const bodyId = useId()

  function toggle() {
    const next = !open
    setOpen(next)
    try {
      if (next) sessionStorage.removeItem(STORAGE_PREFIX + storageKey)
      else sessionStorage.setItem(STORAGE_PREFIX + storageKey, 'closed')
    } catch {
      /* Сховище може бути заборонене браузером; тоді стан живе лише до перезавантаження. */
    }
  }

  return (
    <Card className={className}>
      <div className="relative flex items-center">
        <h2 id={headingId} className="min-w-0 flex-1 font-semibold">
          <button
            type="button"
            aria-expanded={open}
            aria-controls={bodyId}
            onClick={toggle}
            className="-my-2.5 flex min-h-11 w-full items-center justify-between gap-3 rounded-lg text-left"
          >
            <span className={headerAction ? 'pr-11' : undefined}>{title}</span>
            <ChevronDown
              aria-hidden="true"
              className={cn(
                'size-5 shrink-0 text-muted-foreground motion-safe:transition-transform',
                open && 'rotate-180',
              )}
            />
          </button>
        </h2>
        {headerAction && <div className="absolute right-6 top-1/2 -translate-y-1/2">{headerAction}</div>}
      </div>
      <div id={bodyId} hidden={!open} className="space-y-4 pt-4">
        {children}
      </div>
    </Card>
  )
}
