import type { ReactNode } from 'react'
import { Link, useLocation, useNavigate, useParams } from 'react-router'
import { ArrowLeft, ExternalLink } from 'lucide-react'
import { CollapsibleCard } from '@/components/collapsible-card'
import { ExplanationChart } from '@/components/explanation/explanation-chart'
import { ScoreVerdict } from '@/components/explanation/score-verdict'
import { MonitoringGroups, RelatedList, SignalsList } from '@/components/evidence/evidence-sections'
import { CoverageNotice, DatasetStamp } from '@/components/meta'
import { ErrorState, LoadingState } from '@/components/states'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { TenderWorkspace, TenderWorkspaceEntry } from '@/features/cases/case-workspace'
import { ReferenceBadge } from '@/features/tenders/reference-badge'
import { SubjectSignals } from '@/features/tenders/subject-signals'
import { LegalContext } from '@/features/tenders/legal-context'
import { QueuePlacement, RuleList, ThresholdScoreNote } from '@/features/watchlist/indicator-badges'
import { LoadMore } from '@/components/cursor-load-more'
import {
  CATEGORY_LABELS,
  DISCLOSURE_LABELS,
  EXPLANATION_UNAVAILABLE_LABELS,
  UNAVAILABLE_REASONS,
} from '@/features/tenders/labels'
import { buyerPageHref } from '@/features/tenders/links'
import { METHOD_LABELS } from '@/features/tenders/codes'
import { ApiFailure } from '@/lib/api/errors'
import type { components } from '@/lib/api/schema'
import { formatDate, formatMoney } from '@/lib/format'
import { useMediaQuery } from '@/lib/use-media-query'
import {
  useTenderDetail,
  useTenderExplanation,
  useTenderMonitorings,
  useTenderRelated,
  type Section,
} from './use-tender-detail'
import { tenderSubline, tenderTitle } from '@/features/tenders/format'
import { useDictionary } from '@/features/tenders/dictionary'
import { ExpandableWorkspace } from './expandable-workspace'

type TenderDetail = components['schemas']['TenderDetail']

/** Картка процедури: реквізити, поріг, пояснення бала та докази; кожне джерело має власний стан. */
export function TenderPage() {
  const { id = '' } = useParams()
  const detail = useTenderDetail(id)
  const dictionary = useDictionary()
  // Бічна панель лише на широкому екрані; на вузькому повна форма відкривається окремою сторінкою.
  const wide = useMediaQuery('(min-width: 1280px)')

  if (detail.isPending) return <LoadingState />
  if (detail.isError) return <DetailError error={detail.error} onRetry={() => void detail.refetch()} />

  const { data: tender, meta } = detail.data
  const region = dictionary.regionName(tender.region)
  return (
    <div className="space-y-8 xl:grid xl:grid-cols-[minmax(0,1fr)_21rem] xl:items-start xl:gap-6 xl:space-y-0">
      <div className="min-w-0 space-y-8">
        <div className="space-y-4">
          <BackLink />
          <div>
            <p className="eyebrow">Картка процедури</p>
            <h1 className="break-words">{tenderTitle(tender)}</h1>
            <p className="page-description text-sm">
              {[...tenderSubline(tender, dictionary), region].filter(Boolean).join(' · ')}
            </p>
          </div>
          <DatasetStamp meta={meta} />
        </div>

        <CoverageNotice coverage={tender.coverage} />

        <CollapsibleCard
          storageKey="tender.priority"
          title="Пріоритет перевірки"
          className="border-primary/20 bg-primary-soft/30"
        >
          <ScoreVerdict tender={tender} tenderId={id} datasetId={meta.dataset_id} />
          <ReferenceBadge tender={tender} detailed />
          {tender.score === null && <QueuePlacement level={tender.indicator_level} rules={tender.watchlist_rules} />}
          {tender.score !== null && (
            <p className="text-xs leading-6 text-muted-foreground">
              Групу й місце визначено серед процедур близької суми, тож процедури різних сум за ними не порівнюють.
              Модель розрізняє саме групи, а не окремі процедури.
            </p>
          )}
        </CollapsibleCard>

        <CollapsibleCard storageKey="tender.subject" title="Предметні індикатори">
          {tender.score !== null && <RuleList rules={tender.watchlist_rules ?? []} />}
          {tender.score !== null && <ThresholdScoreNote rules={tender.watchlist_rules ?? []} />}
          <SubjectSignals signals={tender.subject_signals} primary={tender.score === null} />
        </CollapsibleCard>

        <CollapsibleCard storageKey="tender.facts" title="Реквізити">
          <Facts tender={tender} subject={dictionary.cpvName(tender.cpv)} region={region} />
        </CollapsibleCard>

        <CollapsibleCard storageKey="tender.threshold" title="Правовий контекст">
          <LegalContext
            legal={tender.legal_context}
            reason={tender.legal_context_unavailable_reason}
            threshold={tender.threshold}
          />
        </CollapsibleCard>

        <CollapsibleCard storageKey="tender.explanation" title="Пояснення бала">
          <Explanation tender={tender} datasetId={meta.dataset_id} tenderId={id} />
        </CollapsibleCard>

        <CollapsibleCard storageKey="tender.signals" title="Додаткові сигнали">
          <p className="text-xs leading-6 text-muted-foreground">
            Ці сигнали не входять до причин бала. Вони показують контекст процедури. «Не зафіксовано» означає, що ознаку
            не виявлено, а «Немає даних» означає, що значення невідоме.
          </p>
          <SignalsList tender={tender} />
        </CollapsibleCard>

        <Monitorings tenderId={id} tenderCode={tender.code} datasetId={meta.dataset_id} />

        <CollapsibleCard storageKey="tender.related" title="Пов’язані процедури">
          <Related tenderId={id} datasetId={meta.dataset_id} />
        </CollapsibleCard>
      </div>

      <aside aria-labelledby="expert-title" className="review-sidebar">
        <ExpandableWorkspace enabled={wide}>
          {wide ? (
            <TenderWorkspace tenderId={id} datasetId={meta.dataset_id} />
          ) : (
            <TenderWorkspaceEntry tenderId={id} datasetId={meta.dataset_id} />
          )}
        </ExpandableWorkspace>
      </aside>
    </div>
  )
}

/** Назад через історію лише тоді, коли в ній є попередня сторінка; інакше до стрічки. */
function BackLink() {
  const navigate = useNavigate()
  // useLocation перевіряє історію при кожній навігації; прямий вхід не має попередньої сторінки.
  useLocation()
  const idx = (window.history.state as { idx?: unknown } | null)?.idx
  if (typeof idx !== 'number' || idx <= 0) {
    return (
      <Button asChild variant="ghost" className="-ml-3 min-h-11">
        <Link to="/tenders">
          <ArrowLeft aria-hidden="true" /> До стрічки процедур
        </Link>
      </Button>
    )
  }
  return (
    <Button variant="ghost" className="-ml-3 min-h-11" onClick={() => navigate(-1)}>
      <ArrowLeft aria-hidden="true" /> Назад
    </Button>
  )
}

function Facts({ tender, subject, region }: { tender: TenderDetail; subject: string | null; region: string | null }) {
  // Посилання лише на https: адреса з API не має стати javascript: або іншою схемою.
  const prozorro = tender.prozorro_url?.startsWith('https://') ? tender.prozorro_url : null
  return (
    <dl className="detail-facts">
      <div>
        <dt className="text-muted-foreground">Дата процедури</dt>
        <dd>{formatDate(tender.regime_date)}</dd>
      </div>
      <div>
        <dt className="text-muted-foreground">Очікувана вартість</dt>
        <dd className="tabular-nums">{tender.tender_value ? formatMoney(tender.tender_value) : 'Не вказано'}</dd>
      </div>
      <div>
        <dt className="text-muted-foreground">Сума договору</dt>
        <dd className="tabular-nums">
          {tender.award_value ? formatMoney(tender.award_value) : 'Немає даних'}
          <span className="block text-xs text-muted-foreground">Для порогів не використовується.</span>
        </dd>
      </div>
      <div>
        <dt className="text-muted-foreground">Режим оприлюднення</dt>
        <dd>{DISCLOSURE_LABELS[tender.disclosure]}</dd>
      </div>
      <div>
        <dt className="text-muted-foreground">Категорія</dt>
        <dd>{tender.category ? (CATEGORY_LABELS[tender.category] ?? 'Категорія інша') : 'Не вказано'}</dd>
      </div>
      <div>
        <dt className="text-muted-foreground">Код предмета закупівлі (CPV)</dt>
        <dd>
          {tender.cpv ? (
            <>
              <code className="code-chip">{tender.cpv}</code>
              {subject && <span className="ml-2">{subject}</span>}
            </>
          ) : (
            'Не вказано'
          )}
        </dd>
      </div>
      <div>
        <dt className="text-muted-foreground">Спосіб закупівлі</dt>
        <dd className="break-words">
          {METHOD_LABELS[tender.procurement_method_type] ?? (
            <code className="code-chip" title="Код способу закупівлі в Prozorro">
              {tender.procurement_method_type}
            </code>
          )}
        </dd>
      </div>
      <div>
        <dt className="text-muted-foreground">Замовник</dt>
        <dd>
          {tender.buyer ? (
            <Link to={buyerPageHref(tender.buyer.id)} className="font-semibold text-primary">
              {tender.buyer.name ?? 'Назва не вказана'}
            </Link>
          ) : (
            'Замовник невідомий'
          )}
        </dd>
      </div>
      {region && (
        <div>
          <dt className="text-muted-foreground">Регіон замовника</dt>
          <dd>{region}</dd>
        </div>
      )}
      <div>
        <dt className="text-muted-foreground">Додаткові відомості Prozorro</dt>
        <dd>{tender.enriched ? 'Є додаткові дані' : 'Не зібрано'}</dd>
      </div>
      {prozorro && (
        <>
          <div>
            <dt className="text-muted-foreground">Prozorro</dt>
            <dd>
              <a
                href={prozorro}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 font-semibold text-primary"
              >
                Відкрити на Prozorro <ExternalLink aria-hidden="true" className="size-3.5" />
              </a>
            </dd>
          </div>
        </>
      )}
    </dl>
  )
}

function Explanation({ tender, tenderId, datasetId }: { tender: TenderDetail; tenderId: string; datasetId: string }) {
  const scored = tender.score !== null
  const explanation = useTenderExplanation(tenderId, datasetId, scored)

  if (!scored) {
    const reason = tender.score_unavailable_reason
    if (reason === 'outside_model_support') {
      return (
        <p className="text-sm text-muted-foreground">
          Модель до цієї процедури не застосовується, тож пояснення бала немає.
        </p>
      )
    }
    return (
      <p className="text-sm text-muted-foreground">
        Процедуру не оцінено: {reason ? UNAVAILABLE_REASONS[reason] : UNAVAILABLE_REASONS.unknown}.
      </p>
    )
  }
  if (explanation.isPending) return <LoadingState />
  if (explanation.isError) {
    return <SectionError error={explanation.error} onRetry={() => void explanation.refetch()} />
  }
  const body = explanation.data.data
  if (body.explanation === null) {
    const reason = body.unavailable_reason
    return (
      <p className="text-sm text-muted-foreground">
        Пояснення недоступне: {(reason && EXPLANATION_UNAVAILABLE_LABELS[reason]) ?? 'причину не вказано'}.
      </p>
    )
  }
  return <ExplanationChart explanation={body.explanation} />
}

/** Помилка секції: 409 і детермінована відмова повтором не лікуються, тож кнопки повтору немає. */
function SectionError({ error, onRetry }: { error: Error | null; onRetry: () => void }) {
  if (error instanceof ApiFailure && error.status === 409) {
    return (
      <p role="alert" className="text-sm text-attention">
        Дані оновилися. Відкрийте стрічку та оберіть процедуру знову.
      </p>
    )
  }
  if (error instanceof ApiFailure && error.code === 'explanation_unavailable') {
    return (
      <p role="alert" className="text-sm text-attention">
        Пояснення не можна показати: збережена розкладка не узгоджується з опублікованою моделлю. Повтор не допоможе.
      </p>
    )
  }
  return <ErrorState onRetry={onRetry} correlationId={error instanceof ApiFailure ? error.correlationId : null} />
}

function Monitorings({ tenderId, tenderCode, datasetId }: { tenderId: string; tenderCode: string; datasetId: string }) {
  const monitorings = useTenderMonitorings(tenderId, datasetId)
  return (
    <CollapsibleCard storageKey="tender.monitorings" title="Моніторинги">
      <p className="text-xs leading-6 text-muted-foreground">
        Статуси наведено за зібраними відомостями. Перевірте актуальні документи на Prozorro перед висновком.
      </p>
      <SectionBody section={monitorings}>
        {(items) =>
          items.length === 0 ? (
            <p className="text-sm text-muted-foreground">Моніторингів немає в поточних даних.</p>
          ) : (
            <MonitoringGroups items={items} tenderId={tenderId} tenderCode={tenderCode} />
          )
        }
      </SectionBody>
    </CollapsibleCard>
  )
}

function Related({ tenderId, datasetId }: { tenderId: string; datasetId: string }) {
  const related = useTenderRelated(tenderId, datasetId)
  return <SectionBody section={related}>{(items) => <RelatedList items={items} />}</SectionBody>
}

/** Завантаження, помилка або вміст секції з кількох запитів. */
function SectionBody<T>({ section, children }: { section: Section<T>; children: (items: T[]) => ReactNode }) {
  return (
    <>
      {section.isPending && <LoadingState />}
      {section.isError && <SectionError error={section.error} onRetry={section.refetch} />}
      {(section.items.length > 0 || (!section.isPending && !section.isError)) && children(section.items)}
      {(section.hasMore || (!section.isPending && section.items.length > 0)) && (
        <LoadMore
          visible={section.hasMore}
          busy={section.isFetchingNextPage}
          count={section.items.length}
          onClick={section.fetchNextPage}
        />
      )}
    </>
  )
}

function DetailError({ error, onRetry }: { error: Error; onRetry: () => void }) {
  if (error instanceof ApiFailure && (error.status === 404 || error.status === 409)) {
    return (
      <Card role="alert" className="space-y-4">
        <p className="text-sm text-attention">
          {error.status === 404
            ? 'Процедуру не знайдено в поточних даних.'
            : 'Дані оновилися. Відкрийте стрічку та оберіть процедуру знову.'}
        </p>
        <Button asChild variant="outline">
          <Link to="/tenders">До стрічки процедур</Link>
        </Button>
      </Card>
    )
  }
  return <ErrorState onRetry={onRetry} correlationId={error instanceof ApiFailure ? error.correlationId : null} />
}
