import { useState } from 'react'
import { ArrowRight, Info } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  XAxis,
  YAxis,
} from 'recharts'
import {
  EmptyState,
  ErrorState,
  LoadingState,
  UnauthorizedState,
} from '@/components/states'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'

const example = [
  { name: 'Приклад А', count: 12 },
  { name: 'Приклад Б', count: 8 },
  { name: 'Приклад В', count: 5 },
]

export default function ComponentPreview() {
  const [retried, setRetried] = useState(false)
  return (
    <div className="space-y-8">
      <div
        role="note"
        className="flex gap-3 rounded-xl border border-attention/20 bg-attention-soft p-4 text-sm leading-6 text-attention"
      >
        <Info className="mt-1 size-5" aria-hidden="true" />
        <p>
          <strong>Демонстраційні дані.</strong> Галерея доступна лише в режимі
          розробки. Приклади не описують реальні закупівлі.
        </p>
      </div>
      <div>
        <p className="eyebrow">Дизайн-система</p>
        <h1>Компоненти Varta</h1>
        <p className="page-description">
          Типографіка, керування та стани інтерфейсу.
        </p>
      </div>
      <Card>
        <h2 className="mb-5 text-xl font-semibold">Дії та позначки</h2>
        <div className="flex flex-wrap gap-3">
          <Button onClick={() => setRetried(true)}>
            Основна дія <ArrowRight aria-hidden="true" />
          </Button>
          <Button variant="outline" onClick={() => setRetried(false)}>
            Скинути
          </Button>
          <Button disabled>Недоступна дія</Button>
        </div>
        <p role="status" className="mt-4 text-sm text-muted-foreground">
          {retried
            ? 'Демонстраційну дію виконано.'
            : 'Оберіть дію для перевірки.'}
        </p>
        <div className="mt-5 flex flex-wrap gap-3">
          <Badge className="bg-primary-soft text-primary">Дані доступні</Badge>
          <Badge className="bg-attention-soft text-attention">
            Часткові дані
          </Badge>
          <Badge>Немає оцінки</Badge>
        </div>
      </Card>
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="space-y-3">
          <h2 className="text-lg font-semibold">Завантаження</h2>
          <LoadingState />
        </div>
        <div className="space-y-3">
          <h2 className="text-lg font-semibold">Помилка</h2>
          <ErrorState
            onRetry={() => setRetried(true)}
            correlationId="demo-request"
          />
        </div>
      </div>
      <EmptyState description="За вибраними умовами немає процедур. Спробуйте змінити фільтри." />
      <UnauthorizedState />
      <Card>
        <h2 className="text-xl font-semibold">Приклад графіка</h2>
        <p className="mt-2 text-sm leading-7 text-muted-foreground">
          Синтетичні кількості для перевірки вигляду. Ті самі значення наведені
          в таблиці.
        </p>
        <div className="mt-6 h-56" aria-hidden="true">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={example} accessibilityLayer={false}>
              <CartesianGrid vertical={false} stroke="#e2e7ec" />
              <XAxis dataKey="name" tick={{ fontSize: 12 }} />
              <YAxis allowDecimals={false} width={30} tick={{ fontSize: 12 }} />
              <Bar
                dataKey="count"
                fill="#087f75"
                radius={[5, 5, 0, 0]}
                isAnimationActive={false}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <table className="mt-5 w-full text-left text-sm">
          <caption className="sr-only">
            Значення демонстраційного графіка
          </caption>
          <thead>
            <tr className="border-b border-border">
              <th scope="col" className="py-3">
                Приклад
              </th>
              <th scope="col" className="py-3 text-right">
                Кількість
              </th>
            </tr>
          </thead>
          <tbody>
            {example.map((row) => (
              <tr key={row.name} className="border-b border-border">
                <th scope="row" className="py-3 font-normal">
                  {row.name}
                </th>
                <td className="py-3 text-right">{row.count}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  )
}
