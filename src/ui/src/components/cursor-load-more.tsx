import { useEffect, useRef } from 'react'
import { Button } from '@/components/ui/button'

/**
 * Кнопка наступної сторінки. Коли сторінки скінчилися, кнопка зникає, тож фокус
 * переходить на повідомлення про повний список, а не на body.
 */
export function LoadMore({
  visible,
  busy,
  count,
  onClick,
  endMessage = 'Усі записи показано.',
}: {
  visible: boolean
  busy: boolean
  count: number
  onClick: () => void
  endMessage?: string | undefined
}) {
  const endRef = useRef<HTMLParagraphElement>(null)
  const wasVisible = useRef(visible)

  useEffect(() => {
    if (wasVisible.current && !visible) endRef.current?.focus()
    wasVisible.current = visible
  }, [visible])

  if (visible) {
    return (
      <Button type="button" variant="outline" disabled={busy} onClick={onClick}>
        Показати ще
      </Button>
    )
  }
  if (count === 0) return null
  return (
    <p ref={endRef} tabIndex={-1} role="status" className="text-sm text-muted-foreground">
      {endMessage}
    </p>
  )
}
