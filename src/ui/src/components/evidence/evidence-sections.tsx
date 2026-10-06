import { Link } from 'react-router'
import { Badge } from '@/components/ui/badge'
import { tenderPageHref } from '@/features/tenders/links'
import type { components } from '@/lib/api/schema'
import { formatDate } from '@/lib/format'

type Signal = components['schemas']['Signal']
type Monitoring = components['schemas']['Monitoring']
type RelatedTender = components['schemas']['RelatedTender']

const SIGNAL_STATES: Record<Signal['state'], string> = {
  observed: 'Спостережено',
  missing: 'Немає даних',
  censored: 'Обмежено періодом даних',
  not_applicable: 'Не застосовується',
}

// Сирий статус не змінюємо: підписи лише пояснюють його значення для читача.
const MONITORING_STATUSES: Record<Monitoring['status'], string> = {
  active: 'Активний',
  addressed: 'Враховано',
  declined: 'Відхилено',
  completed: 'Завершено',
  closed: 'Закрито',
  stopped: 'Зупинено',
  cancelled: 'Скасовано',
  draft: 'Чернетка',
  unknown: 'Статус невідомий',
}

const RELATIONS: Record<RelatedTender['relation'], string> = {
  series_member: 'Член серії',
  prior_pair: 'Попередня процедура тієї самої пари',
}

/** Додаткові сигнали поруч із поясненням: вони не є причинами бала. */
export function SignalsList({ signals }: { signals: Signal[] }) {
  if (signals.length === 0) {
    return (
      <p className="text-sm text-muted-foreground">
        Додаткових сигналів немає в поточних даних.
      </p>
    )
  }
  return (
    <ul className="divide-y divide-border">
      {signals.map((signal) => (
        <li key={signal.key} className="space-y-1 py-3">
          <p className="text-sm font-semibold">{signal.label}</p>
          <p className="text-xs text-muted-foreground">
            <Badge className="mr-2">{SIGNAL_STATES[signal.state]}</Badge>
            {signal.value !== null && (
              <span className="mr-2 font-semibold tabular-nums">
                {signal.value.toLocaleString('uk-UA', {
                  maximumFractionDigits: 4,
                })}
              </span>
            )}
            {signal.reason ??
              (signal.state === 'observed' ? null : 'Причину не вказано')}
          </p>
        </li>
      ))}
    </ul>
  )
}

/** Моніторинги розділені за датою процедури: лише до неї доступні моделі. */
export function MonitoringGroups({ items }: { items: Monitoring[] }) {
  const before = items.filter(
    ({ temporal_relation }) => temporal_relation === 'before_focal',
  )
  const after = items.filter(
    ({ temporal_relation }) => temporal_relation === 'on_or_after_focal',
  )
  const unknown = items.filter(
    ({ temporal_relation }) => temporal_relation === 'unknown',
  )
  return (
    <div className="space-y-6">
      <MonitoringRegion
        title="До дати процедури"
        description="Висновки, опубліковані до дати процедури."
        items={before}
      />
      <MonitoringRegion
        title="Після дати процедури"
        description="Пізніші події; модель їх не використовує."
        items={after}
      />
      <MonitoringRegion title="Час невідомий" description="" items={unknown} />
    </div>
  )
}

function MonitoringRegion({
  title,
  description,
  items,
}: {
  title: string
  description: string
  items: Monitoring[]
}) {
  if (items.length === 0) return null
  return (
    <section aria-label={title} className="space-y-3">
      <h3 className="text-sm font-semibold">{title}</h3>
      {description && (
        <p className="text-xs text-muted-foreground">{description}</p>
      )}
      <ul className="space-y-3">
        {items.map((monitoring) => (
          <li
            key={monitoring.id}
            className="space-y-1 rounded-xl border border-border p-4 text-sm"
          >
            <p className="font-semibold">
              {MONITORING_STATUSES[monitoring.status]}
              {monitoring.raw_status && (
                <span className="ml-2 font-mono text-xs font-normal text-muted-foreground">
                  у джерелі: {monitoring.raw_status}
                </span>
              )}
            </p>
            <p className="text-xs text-muted-foreground">
              {monitoring.scope === 'tender'
                ? 'Моніторинг процедури'
                : 'Моніторинг історії замовника'}
              {' · '}
              {monitoring.available_to_model === true
                ? 'Доступний моделі'
                : monitoring.available_to_model === false
                  ? 'Не доступний моделі'
                  : 'Доступність для моделі невідома'}
            </p>
            {monitoring.conclusion ? (
              <p>
                {monitoring.conclusion.violation_occurred === null
                  ? 'Висновок без відомості про порушення'
                  : monitoring.conclusion.violation_occurred
                    ? 'Порушення встановлено'
                    : 'Порушення не встановлено'}
                {monitoring.conclusion.violation_types.length > 0 &&
                  `: ${monitoring.conclusion.violation_types.join(', ')}`}
              </p>
            ) : (
              <p className="text-muted-foreground">Висновку немає</p>
            )}
            {monitoring.conclusion_published_at && (
              <p className="text-xs text-muted-foreground">
                Висновок опубліковано:{' '}
                {formatDate(monitoring.conclusion_published_at)}
              </p>
            )}
          </li>
        ))}
      </ul>
    </section>
  )
}

/** Пов'язані процедури з доказаним типом зв'язку; кожна веде до власної картки. */
export function RelatedList({ items }: { items: RelatedTender[] }) {
  if (items.length === 0) {
    return (
      <p className="text-sm text-muted-foreground">
        Пов’язаних процедур не знайдено.
      </p>
    )
  }
  return (
    <ul className="divide-y divide-border">
      {items.map(({ relation, series_id, tender }) => (
        <li key={`${relation}-${tender.id}`} className="py-3">
          <Link
            to={tenderPageHref(tender.id)}
            className="text-sm font-semibold text-primary"
          >
            {tender.title ?? `Закупівля ${tender.code}`}
          </Link>
          <p className="text-xs text-muted-foreground">
            {RELATIONS[relation]}
            {series_id && ` · серія ${series_id}`} ·{' '}
            {formatDate(tender.regime_date)}
          </p>
        </li>
      ))}
    </ul>
  )
}
