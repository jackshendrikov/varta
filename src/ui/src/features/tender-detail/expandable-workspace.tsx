import { useEffect, useRef, useState, type ReactNode } from 'react'
import { Maximize2, Minimize2 } from 'lucide-react'
import { CollapsibleCard } from '@/components/collapsible-card'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

/** Та сама форма в панелі та модалці: перемикання не перемонтовує поля й чернетки. */
export function ExpandableWorkspace({ children, enabled }: { children: ReactNode; enabled: boolean }) {
  const [expanded, setExpanded] = useState(false)
  const dialogRef = useRef<HTMLDialogElement>(null)
  const toggleRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!expanded || !enabled) return
    const dialog = dialogRef.current!
    const toggle = toggleRef.current
    const overflow = document.body.style.overflow
    const scrollTop = dialog.scrollTop
    dialog.close()
    dialog.showModal()
    toggle?.focus({ preventScroll: true })
    dialog.scrollTop = scrollTop
    document.body.style.overflow = 'hidden'
    return () => {
      const scrollTop = dialog.scrollTop
      dialog.close()
      dialog.show()
      dialog.scrollTop = scrollTop
      document.body.style.overflow = overflow
      toggle?.focus({ preventScroll: true })
    }
  }, [expanded, enabled])

  const modal = expanded && enabled
  return (
    <dialog
      ref={dialogRef}
      open
      role={modal ? 'dialog' : 'presentation'}
      aria-modal={modal ? true : undefined}
      aria-labelledby={modal ? 'expert-title' : undefined}
      onCancel={(event) => {
        event.preventDefault()
        setExpanded(false)
      }}
      className={
        modal
          ? cn(
              'fixed inset-0 m-auto max-h-[90dvh] w-[calc(100%-2rem)] max-w-5xl overflow-y-auto overscroll-contain',
              'rounded-xl border-0 bg-card p-0 text-foreground shadow-2xl',
              'backdrop:bg-sidebar/40 backdrop:backdrop-blur-sm',
            )
          : 'relative m-0 w-full max-w-none overflow-visible border-0 bg-transparent p-0 text-foreground'
      }
    >
      <CollapsibleCard
        storageKey="tender.workspace"
        title="Моя перевірка"
        headingId="expert-title"
        headerAction={
          enabled && (
            <Button
              ref={toggleRef}
              variant="ghost"
              size="icon"
              aria-label={modal ? 'Згорнути перевірку' : 'Розгорнути перевірку'}
              title={modal ? 'Згорнути перевірку' : 'Розгорнути перевірку'}
              onClick={() => setExpanded(!expanded)}
              className="-my-2.5 size-11 shrink-0 text-muted-foreground"
            >
              {modal ? <Minimize2 aria-hidden="true" /> : <Maximize2 aria-hidden="true" />}
            </Button>
          )
        }
      >
        {children}
      </CollapsibleCard>
    </dialog>
  )
}
