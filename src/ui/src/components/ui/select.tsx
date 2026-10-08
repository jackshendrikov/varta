import { Children, isValidElement, type ComponentProps, type ReactNode } from 'react'
import * as Primitive from '@radix-ui/react-select'
import { Check, ChevronDown, ChevronUp } from 'lucide-react'
import { cn } from '@/lib/utils'

const EMPTY = '__empty_selection__'

/** Стилізований вибір із клавіатурною навігацією та меню в межах екрана. */
export function Select({
  value,
  onValueChange,
  children,
  className,
  ...props
}: Omit<ComponentProps<'button'>, 'value' | 'children'> & {
  value: string
  onValueChange: (value: string) => void
  children: ReactNode
}) {
  const options = Children.toArray(children).filter(isValidElement<ComponentProps<'option'>>)
  return (
    <Primitive.Root
      value={value || EMPTY}
      onValueChange={(next) => onValueChange(next === EMPTY ? '' : next)}
      disabled={props.disabled}
    >
      <Primitive.Trigger {...props} className={cn('field select-trigger', className)}>
        <Primitive.Value />
        <Primitive.Icon>
          <ChevronDown aria-hidden="true" className="size-4 text-muted-foreground" />
        </Primitive.Icon>
      </Primitive.Trigger>
      <Primitive.Portal>
        <Primitive.Content position="popper" sideOffset={6} collisionPadding={16} className="select-content">
          <Primitive.ScrollUpButton className="flex justify-center py-1">
            <ChevronUp className="size-4" />
          </Primitive.ScrollUpButton>
          <Primitive.Viewport>
            {options.map((option) => (
              <Primitive.Item
                key={String(option.props.value)}
                value={String(option.props.value || EMPTY)}
                disabled={option.props.disabled}
                className="select-option"
              >
                <Primitive.ItemText>{option.props.children}</Primitive.ItemText>
                <Primitive.ItemIndicator className="absolute right-2 top-3">
                  <Check className="size-4" />
                </Primitive.ItemIndicator>
              </Primitive.Item>
            ))}
          </Primitive.Viewport>
          <Primitive.ScrollDownButton className="flex justify-center py-1">
            <ChevronDown className="size-4" />
          </Primitive.ScrollDownButton>
        </Primitive.Content>
      </Primitive.Portal>
    </Primitive.Root>
  )
}
