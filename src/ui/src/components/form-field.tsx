import { Children, cloneElement, isValidElement, type ReactNode } from 'react'

/** Підпис, підказка й помилка поля форми з правильними aria-зв'язками. */
export function Field({
  id,
  label,
  hint,
  error,
  announce = true,
  children,
}: {
  id: string
  label: string
  hint?: string
  error?: string
  /** false, коли форма вже оголошує помилки зведенням role=alert: інакше їх читають кілька разів. */
  announce?: boolean
  children: ReactNode
}) {
  const describedBy = [hint && !error && `${id}-hint`, error && `${id}-error`].filter(Boolean).join(' ')
  return (
    <div className="space-y-1.5">
      <label htmlFor={id} className="text-sm font-semibold">
        {label}
      </label>
      {Children.map(children, (child) =>
        isValidElement<{ id?: string; 'aria-describedby'?: string }>(child) && child.props.id === id
          ? cloneElement(child, {
              'aria-describedby': describedBy || undefined,
            })
          : child,
      )}
      {hint && !error && (
        <p id={`${id}-hint`} className="text-xs text-muted-foreground">
          {hint}
        </p>
      )}
      {error && (
        <p id={`${id}-error`} role={announce ? 'alert' : undefined} className="text-xs text-attention">
          {error}
        </p>
      )}
    </div>
  )
}
