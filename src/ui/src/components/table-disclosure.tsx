import { useId, useState, type ReactNode } from 'react'
import { ChevronDown } from 'lucide-react'
import { cn } from '@/lib/utils'

/** Таблиця, що дублює графік: типово згорнута, розгортається кнопкою з aria-expanded. */
export function TableDisclosure({ label, children }: { label: string; children: ReactNode }) {
  const [open, setOpen] = useState(false)
  const bodyId = useId()
  return (
    <div className="space-y-3">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={bodyId}
        onClick={() => setOpen((value) => !value)}
        className="inline-flex min-h-11 items-center gap-2 rounded-lg text-sm font-semibold text-primary"
      >
        <ChevronDown
          aria-hidden="true"
          className={cn('size-4 motion-safe:transition-transform', open && 'rotate-180')}
        />
        {open ? 'Сховати таблицю' : 'Показати таблицю'}
        <span className="sr-only">: {label}</span>
      </button>
      <div id={bodyId} hidden={!open}>
        {children}
      </div>
    </div>
  )
}
