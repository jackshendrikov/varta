import { useEffect, useId, useRef, useState } from 'react'
import { ChevronDown, ChevronUp } from 'lucide-react'
import { Link } from 'react-router'
import { buyerPageHref } from '@/features/tenders/links'
import { cn } from '@/lib/utils'

export function BuyerName({
  name,
  id,
  compact = true,
  className,
}: {
  name: string
  id: string
  compact?: boolean
  className?: string
}) {
  const nameId = useId()
  const linkRef = useRef<HTMLAnchorElement>(null)
  const [expanded, setExpanded] = useState(false)
  const [truncated, setTruncated] = useState(false)
  const collapsed = compact && !expanded

  useEffect(() => {
    const link = linkRef.current
    if (!link || !collapsed) return
    let disposed = false
    const measure = () => {
      if (!disposed) setTruncated(link.scrollHeight > link.clientHeight + 1)
    }
    const frame = requestAnimationFrame(measure)
    const observer = new ResizeObserver(measure)
    observer.observe(link)
    // Заміна шрифту може змінити кількість рядків, не змінюючи висоту обрізаного блоку.
    void document.fonts?.ready.then(measure)
    return () => {
      disposed = true
      cancelAnimationFrame(frame)
      observer.disconnect()
    }
  }, [name, collapsed])

  return (
    <div className="min-w-0 space-y-1">
      <Link
        ref={linkRef}
        id={nameId}
        to={buyerPageHref(id)}
        className={cn(
          'block break-words font-medium text-primary underline-offset-4 hover:underline',
          collapsed && 'line-clamp-2',
          className,
        )}
      >
        {name}
      </Link>
      {compact && (truncated || expanded) && (
        <button
          type="button"
          aria-expanded={expanded}
          aria-controls={nameId}
          className={cn(
            'inline-flex min-h-11 items-center gap-1 text-xs font-medium md:min-h-9',
            'text-muted-foreground hover:text-primary',
          )}
          onClick={() => setExpanded((current) => !current)}
        >
          {expanded ? (
            <ChevronUp aria-hidden="true" className="size-3.5" />
          ) : (
            <ChevronDown aria-hidden="true" className="size-3.5" />
          )}
          {expanded ? 'Згорнути назву' : 'Показати повну назву'}
        </button>
      )}
    </div>
  )
}
