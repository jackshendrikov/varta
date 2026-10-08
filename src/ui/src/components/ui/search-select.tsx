import { useState } from 'react'
import * as Dialog from '@radix-ui/react-dialog'
import { Check, ChevronDown, Search, X } from 'lucide-react'
import { Button } from './button'
import { cn } from '@/lib/utils'

export type SearchOption = { value: string; label: string; description?: string }

/** Пошук у довіднику з короткими назвами, поясненнями й керуванням фокусом. */
export function SearchSelect({
  id,
  label,
  value,
  options,
  onValueChange,
  disabled,
  ...aria
}: {
  id: string
  label: string
  value: string
  options: SearchOption[]
  onValueChange: (value: string) => void
  disabled?: boolean
  'aria-describedby'?: string
  'aria-invalid'?: boolean
}) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const shown = options.filter((item) =>
    `${item.label} ${item.description ?? ''}`
      .toLocaleLowerCase('uk-UA')
      .includes(query.trim().toLocaleLowerCase('uk-UA')),
  )
  const selected = options.find((item) => item.value === value)
  return (
    <Dialog.Root
      open={open}
      onOpenChange={(next) => {
        setOpen(next)
        setQuery('')
      }}
    >
      <Dialog.Trigger asChild>
        <button
          type="button"
          id={id}
          {...aria}
          disabled={disabled}
          className="field select-trigger"
          aria-haspopup="dialog"
        >
          <span>{selected?.label ?? (value || 'Не обмежувати')}</span>
          <ChevronDown aria-hidden="true" className="size-4" />
        </button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-sidebar/30 backdrop-blur-sm" />
        <Dialog.Content
          className={cn(
            'fixed left-1/2 top-1/2 z-50 flex max-h-[85dvh] w-[calc(100%-32px)] max-w-lg',
            '-translate-x-1/2 -translate-y-1/2 flex-col rounded-2xl border border-border bg-card p-5 shadow-xl',
          )}
        >
          <div className="mb-4 flex items-center justify-between gap-3">
            <Dialog.Title className="text-lg font-semibold">{label}</Dialog.Title>
            <Dialog.Close asChild>
              <Button variant="ghost" size="icon" aria-label="Закрити вибір">
                <X />
              </Button>
            </Dialog.Close>
          </div>
          <Dialog.Description className="mb-4 text-sm text-muted-foreground">
            Знайдіть потрібний пункт за назвою або описом.
          </Dialog.Description>
          <label className="relative mb-3">
            <span className="sr-only">Пошук: {label}</span>
            <Search aria-hidden="true" className="absolute left-3 top-3.5 size-4 text-muted-foreground" />
            <input
              type="search"
              className="field pl-10"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Почніть вводити назву…"
            />
          </label>
          <div className="min-h-0 space-y-1 overflow-y-auto overscroll-contain">
            {shown.map((item) => (
              <button
                key={item.value}
                type="button"
                aria-pressed={item.value === value}
                className={cn(
                  'flex w-full items-start gap-3 rounded-lg p-3 text-left',
                  'hover:bg-primary-soft focus-visible:bg-primary-soft',
                )}
                onClick={() => {
                  onValueChange(item.value)
                  setOpen(false)
                }}
              >
                <span className="min-w-0 flex-1">
                  <span className="block text-sm font-medium">{item.label}</span>
                  {item.description && (
                    <span className="mt-1 block text-xs leading-5 text-muted-foreground">{item.description}</span>
                  )}
                </span>
                {item.value === value && <Check aria-hidden="true" className="mt-1 size-4 text-primary" />}
              </button>
            ))}
            {shown.length === 0 && (
              <p role="status" className="p-4 text-sm text-muted-foreground">
                Нічого не знайдено. Спробуйте іншу назву.
              </p>
            )}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}
