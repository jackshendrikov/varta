import { ExternalLink } from 'lucide-react'
import { Link } from 'react-router'
import { Badge } from '@/components/ui/badge'
import { StatusBadge } from '@/components/ui/status-badge'
import type { FactorValue, FactorValueTone } from '@/features/tenders/factor-help'
import { additionalSignalHelp, describeSignalValue } from '@/features/tenders/additional-signals'
import { INDICATOR_LABELS } from '@/features/tenders/indicator-labels'
import { VIOLATION_LABELS } from '@/features/tenders/codes'
import { useDictionary } from '@/features/tenders/dictionary'
import { tenderSubline, tenderTitle } from '@/features/tenders/format'
import { MONITORING_STATUSES } from '@/features/tenders/labels'
import { tenderPageHref } from '@/features/tenders/links'
import { riskToneClass, type RiskTone } from '@/features/tenders/risk-tone'
import type { components } from '@/lib/api/schema'
import { formatDate } from '@/lib/format'
import { monitoringHref } from './monitoring-href'

type Signal = components['schemas']['Signal']
type Monitoring = components['schemas']['Monitoring']
type RelatedTender = components['schemas']['RelatedTender']

const SIGNAL_STATES: Record<Exclude<Signal['state'], 'observed'>, { text: string; tone: RiskTone }> = {
  missing: { text: 'Немає даних', tone: 'neutral' },
  censored: { text: 'Обмежено періодом даних', tone: 'info' },
  not_applicable: { text: 'Не застосовується', tone: 'neutral' },
}

const VALUE_TONES: Record<FactorValueTone, RiskTone | null> = {
  alert: 'high',
  calm: 'neutral',
  none: 'neutral',
  plain: null,
}

// Сирий статус не змінюємо: підписи лише пояснюють його значення для читача.

const RELATIONS: Record<RelatedTender['relation'], string> = {
  series_member: 'Закупівля з тієї самої серії',
  prior_pair: 'Попередня закупівля цього замовника в того самого постачальника',
}

/** Статус сигналу: відсутнє значення, прапорець або число з одиницею; нуль прапорця не вважається «спостереженням». */
function SignalStatus({ signal, value }: { signal: Signal; value: FactorValue }) {
  if (signal.state !== 'observed') {
    const { text, tone } = SIGNAL_STATES[signal.state]
    return (
      <>
        <Badge className={riskToneClass(tone)}>{text}</Badge>
        {signal.value !== null && <span className="ml-2 text-sm font-semibold tabular-nums">{value.text}</span>}
      </>
    )
  }
  const { text, tone } = value
  const badge = VALUE_TONES[tone]
  if (badge) return <Badge className={riskToneClass(badge)}>{text}</Badge>
  return <span className="text-sm font-semibold tabular-nums">{text}</span>
}

/** Додаткові сигнали поруч із поясненням: вони не є причинами бала. */
export function SignalsList({ tender }: { tender: components['schemas']['TenderDetail'] }) {
  const dictionary = useDictionary()
  const signals = tender.signals
  if (signals.length === 0) {
    return <p className="text-sm text-muted-foreground">Додаткових сигналів немає в поточних даних.</p>
  }
  return (
    <ul className="grid gap-3 sm:grid-cols-2">
      {signals.map((signal) => {
        const help = additionalSignalHelp(signal.key)
        return (
          <li key={signal.key} className="space-y-2 rounded-xl border border-border bg-muted/30 p-4">
            <p className="text-sm font-semibold">{INDICATOR_LABELS[signal.key] ?? signal.label.split(/[.;]/)[0]}</p>
            <p className="text-xs text-muted-foreground">
              <SignalStatus signal={signal} value={describeSignalValue(signal, tender, dictionary)} />
            </p>
            <details className="text-xs leading-6 text-muted-foreground">
              <summary className="cursor-pointer text-primary">Що означає показник</summary>
              <div className="mt-2 space-y-2">
                {help ? (
                  <>
                    <p>{help.what}</p>
                    <p>{help.why}</p>
                  </>
                ) : (
                  <p>{signal.label}</p>
                )}
                {signal.reason && <p>{signal.reason}</p>}
                <p>Дата відліку: {formatDate(signal.as_of)}.</p>
              </div>
            </details>
          </li>
        )
      })}
    </ul>
  )
}

/** Процедура, на сторінці якої показано моніторинги: її код відомий і без окремого поля відповіді. */
type Focal = { tenderId: string; tenderCode: string }

/** Моніторинги розділені за датою процедури: лише до неї доступні моделі. */
export function MonitoringGroups({ items, ...focal }: { items: Monitoring[] } & Focal) {
  const before = items.filter(({ temporal_relation }) => temporal_relation === 'before_focal')
  const after = items.filter(({ temporal_relation }) => temporal_relation === 'on_or_after_focal')
  const unknown = items.filter(({ temporal_relation }) => temporal_relation === 'unknown')
  return (
    <div className="space-y-6">
      <MonitoringRegion
        title="До дати процедури"
        description="Висновки, опубліковані до дати процедури."
        items={before}
        focal={focal}
      />
      <MonitoringRegion
        title="Після дати процедури"
        description="Пізніші події; модель їх не використовує."
        items={after}
        focal={focal}
      />
      <MonitoringRegion title="Час невідомий" description="" items={unknown} focal={focal} />
    </div>
  )
}

function MonitoringRegion({
  title,
  description,
  items,
  focal,
}: {
  title: string
  description: string
  items: Monitoring[]
  focal: Focal
}) {
  if (items.length === 0) return null
  return (
    <section aria-label={title} className="space-y-3">
      <h3 className="text-sm font-semibold">{title}</h3>
      {description && <p className="text-xs text-muted-foreground">{description}</p>}
      <ul className="space-y-3">
        {items.map((monitoring) => (
          <li
            key={`${monitoring.scope}-${monitoring.tender_id}-${monitoring.id}`}
            className="space-y-1 rounded-xl border border-border p-4 text-sm"
          >
            <p className="font-semibold">
              <StatusBadge state={monitoring.status}>{MONITORING_STATUSES[monitoring.status]}</StatusBadge>
              {monitoring.raw_status && monitoring.raw_status !== monitoring.status && (
                <span className="ml-2 font-mono text-xs font-normal text-muted-foreground" title="Статус у даних ДАСУ">
                  у джерелі: {monitoring.raw_status}
                </span>
              )}
            </p>
            <p className="text-xs text-muted-foreground">
              {monitoring.scope === 'tender' ? 'Моніторинг процедури' : 'Моніторинг історії замовника'}
              {' · '}
              {monitoring.available_to_model === true
                ? 'Модель могла його врахувати'
                : monitoring.available_to_model === false
                  ? 'Модель його не враховувала'
                  : 'Невідомо, чи враховувала його модель'}
            </p>
            {monitoring.conclusion ? (
              <div>
                {monitoring.conclusion.violation_occurred === null
                  ? 'Висновок без відомості про порушення'
                  : monitoring.conclusion.violation_occurred
                    ? 'Порушення встановлено'
                    : 'Порушення не встановлено'}
                {monitoring.conclusion.violation_types.length > 0 && ':'}
                {monitoring.conclusion.violation_types.length > 0 && (
                  <ViolationTypes codes={monitoring.conclusion.violation_types} />
                )}
              </div>
            ) : (
              <p className="text-muted-foreground">Висновку немає</p>
            )}
            {monitoring.conclusion_published_at && (
              <p className="text-xs text-muted-foreground">
                Висновок опубліковано: {formatDate(monitoring.conclusion_published_at)}
              </p>
            )}
            <MonitoringLink monitoring={monitoring} focal={focal} />
          </li>
        ))}
      </ul>
    </section>
  )
}

/** Типи порушень людською мовою; код без довідникової назви показується як код ДАСУ. */
function ViolationTypes({ codes }: { codes: string[] }) {
  return (
    <ul className="mt-1 list-disc space-y-0.5 pl-5">
      {codes.map((code) => (
        <li key={code}>
          {VIOLATION_LABELS[code] ?? (
            <code className="code-chip" title="Код типу порушення в даних ДАСУ">
              {code}
            </code>
          )}
        </li>
      ))}
    </ul>
  )
}

/**
 * Моніторинг на Prozorro за публічним кодом закупівлі. Для іншої процедури замовника без коду
 * у відповіді веде до її картки, де посилання на Prozorro вже є.
 */
function MonitoringLink({ monitoring, focal }: { monitoring: Monitoring; focal: Focal }) {
  const own = monitoring.tender_id === focal.tenderId
  const href = monitoringHref(monitoring.tender_code ?? (own ? focal.tenderCode : null), monitoring.id)
  if (href) {
    return (
      <p className="pt-1 text-sm">
        <a
          href={href}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex min-h-11 items-center gap-1 font-semibold text-primary"
        >
          Відкрити моніторинг на Prozorro <ExternalLink aria-hidden="true" className="size-3.5" />
          <span className="sr-only"> (відкриється в новій вкладці)</span>
        </a>
      </p>
    )
  }
  if (own) return null
  return (
    <p className="pt-1 text-sm">
      <Link
        to={tenderPageHref(monitoring.tender_id)}
        className="inline-flex min-h-11 items-center font-semibold text-primary"
      >
        Відкрити процедуру
      </Link>
    </p>
  )
}

/** Пов'язані процедури з доказаним типом зв'язку; кожна веде до власної картки. */
export function RelatedList({ items }: { items: RelatedTender[] }) {
  const dictionary = useDictionary()
  if (items.length === 0) {
    return <p className="text-sm text-muted-foreground">Пов’язаних процедур не знайдено.</p>
  }
  return (
    <ul className="divide-y divide-border">
      {items.map(({ relation, tender }) => (
        <li key={`${relation}-${tender.id}`} className="py-3">
          <Link to={tenderPageHref(tender.id)} className="text-sm font-semibold text-primary">
            {tenderTitle(tender)}
          </Link>
          <p className="text-xs text-muted-foreground">
            {[RELATIONS[relation], ...tenderSubline(tender, dictionary), formatDate(tender.regime_date)].join(' · ')}
          </p>
        </li>
      ))}
    </ul>
  )
}
