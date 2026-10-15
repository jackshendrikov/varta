import { useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'
import * as Dialog from '@radix-ui/react-dialog'
import { LoaderCircle, Trash2, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { isRevisionConflict } from '@/lib/api/errors'
import { cn } from '@/lib/utils'
import { useDeleteCase, type Case } from './use-cases'

export function DeleteCaseButton({ item, disabled = false }: { item: Case; disabled?: boolean }) {
  const [open, setOpen] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const [portalContainer, setPortalContainer] = useState<HTMLDialogElement | null>(null)
  const remove = useDeleteCase(item)
  const navigate = useNavigate()
  const location = useLocation()

  async function confirm() {
    try {
      await remove.mutateAsync()
      setOpen(false)
      if (location.pathname === `/cases/${item.id}`) void navigate('/cases', { replace: true })
    } catch {
      // Keep the dialog and the server error visible so the user can retry.
    }
  }

  return (
    <Dialog.Root
      open={open}
      onOpenChange={(next) => {
        if (!remove.isPending) {
          if (next) setPortalContainer(triggerRef.current?.closest('dialog') ?? null)
          setOpen(next)
          remove.reset()
        }
      }}
    >
      <Dialog.Trigger asChild>
        <Button ref={triggerRef} variant="destructive" disabled={disabled}>
          <Trash2 aria-hidden="true" />
          Видалити перевірку
        </Button>
      </Dialog.Trigger>
      <Dialog.Portal container={portalContainer ?? undefined}>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-sidebar/50" />
        <Dialog.Content
          className={cn(
            'fixed left-1/2 top-1/2 z-50 w-[calc(100%_-_32px)] max-w-md -translate-x-1/2 -translate-y-1/2',
            'space-y-5 rounded-xl border bg-card p-6 shadow-xl',
          )}
        >
          <Dialog.Title className="pr-8 text-lg font-semibold">Видалити перевірку?</Dialog.Title>
          <Dialog.Description className="text-sm leading-6 text-muted-foreground">
            Знімок процедури, приватна нотатка й усі висновки цієї перевірки будуть видалені. Відновити їх неможливо.
          </Dialog.Description>
          <Dialog.Close asChild>
            <Button
              variant="ghost"
              size="icon"
              aria-label="Закрити"
              disabled={remove.isPending}
              className="absolute right-2 top-2"
            >
              <X aria-hidden="true" />
            </Button>
          </Dialog.Close>
          {remove.isError && (
            <p role="alert" className="text-sm text-[#b42332]">
              {isRevisionConflict(remove.error)
                ? 'Перевірку змінено в іншій вкладці. Дані оновлено; перегляньте їх перед повторним видаленням.'
                : 'Не вдалося видалити перевірку. Спробуйте ще раз.'}
            </p>
          )}
          <div className="flex flex-wrap justify-end gap-2">
            <Dialog.Close asChild>
              <Button variant="outline" disabled={remove.isPending}>
                Скасувати
              </Button>
            </Dialog.Close>
            <Button
              variant="destructive"
              disabled={remove.isPending || isRevisionConflict(remove.error)}
              onClick={() => void confirm()}
            >
              {remove.isPending ? (
                <LoaderCircle aria-hidden="true" className="animate-spin" />
              ) : (
                <Trash2 aria-hidden="true" />
              )}
              {remove.isPending ? 'Видаляємо…' : 'Видалити перевірку'}
            </Button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}
