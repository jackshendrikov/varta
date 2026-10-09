import { useEffect, useRef } from 'react'
import { ChevronDown, LoaderCircle } from 'lucide-react'
import { Button } from '@/components/ui/button'

/**
 * Кнопка наступної сторінки. Коли сторінки скінчилися, кнопка зникає, а фокус
 * переходить на приховане від зору повідомлення для скрінрідерів, а не на body.
 */
export function LoadMore({
  visible,
  busy,
  count,
  onClick,
}: {
  visible: boolean
  busy: boolean
  count: number
  onClick: () => void
}) {
  const endRef = useRef<HTMLParagraphElement>(null)
  const wasVisible = useRef(visible)

  useEffect(() => {
    if (wasVisible.current && !visible) endRef.current?.focus()
    wasVisible.current = visible
  }, [visible])

  if (visible) {
    return (
      <Button type="button" variant="outline" disabled={busy} aria-busy={busy} onClick={onClick}>
        {busy ? <LoaderCircle aria-hidden="true" className="animate-spin" /> : <ChevronDown aria-hidden="true" />}
        Показати ще
      </Button>
    )
  }
  if (count === 0) return null
  return (
    <p ref={endRef} tabIndex={-1} role="status" className="sr-only outline-none">
      Усі записи показано.
    </p>
  )
}
