import type { ReactNode } from 'react'
import { Link, useLocation, useNavigate, useParams } from 'react-router'
import { ArrowLeft, ExternalLink } from 'lucide-react'
import { ExplanationChart } from '@/components/explanation/explanation-chart'
import { MonitoringGroups, RelatedList, SignalsList } from '@/components/evidence/evidence-sections'
import { CoverageNotice, DatasetStamp } from '@/components/meta'
import { ErrorState, LoadingState } from '@/components/states'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { TenderWorkspace, TenderWorkspaceEntry } from '@/features/cases/case-workspace'
import { ReferenceBadge } from '@/features/tenders/reference-badge'
import { SubjectSignals } from '@/features/tenders/subject-signals'
import { LoadMore } from '@/components/cursor-load-more'
import {
  CATEGORY_LABELS,
  DISCLOSURE_LABELS,
  EXPLANATION_UNAVAILABLE_LABELS,
  UNAVAILABLE_REASONS,
} from '@/features/tenders/labels'
import { buyerPageHref } from '@/features/tenders/links'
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

type TenderDetail = components['schemas']['TenderDetail']

/** Картка процедури: реквізити, поріг, пояснення бала та докази; кожне джерело має власний стан. */
export function TenderPage() {
  const { id = '' } = useParams()
  const detail = useTenderDetail(id)
  // Бічна панель лише на широкому екрані; на вузькому повна форма відкривається окремою сторінкою.
  const wide = useMediaQuery('(min-width: 1280px)')

  if (detail.isPending) return <LoadingState />
  if (detail.isError) return <DetailError error={detail.error} onRetry={() => void detail.refetch()} />

  const { data: tender, meta } = detail.data
  return (
    <div className="space-y-8 xl:grid xl:grid-cols-[minmax(0,1fr)_21rem] xl:items-start xl:gap-6 xl:space-y-0">
      <div className="min-w-0 space-y-8">
        <div className="space-y-4">
          <BackLink />
          <div>
            <p className="eyebrow">Картка процедури</p>
            <h1 className="break-words">{tender.title ?? `Закупівля ${tender.cpv ?? tender.code}`}</h1>
            <p className="page-description font-mono text-sm">{tender.code}</p>
          </div>
          <DatasetStamp meta={meta} />
        </div>

        <CoverageNotice coverage={tender.coverage} />

        <Card className="space-y-4 border-primary/20 bg-primary-soft/30">
          <h2 className="font-semibold">Пріоритет перевірки</h2>
          <ReferenceBadge tender={tender} detailed />
          {tender.score !== null && (
            <p className="text-xs leading-6 text-muted-foreground">
              Група пріоритету й процентиль впорядковують процедури лише в межах їхньої страти. Модель розрізняє групи,
              а не окремі процедури; це не ймовірність порушення.
            </p>
          )}
        </Card>

        <Card className="space-y-4">
          <h2 className="font-semibold">Предметні сигнали</h2>
          <SubjectSignals signals={tender.subject_signals} primary={tender.score === null} />
        </Card>

        <Card className="space-y-4">
          <h2 className="font-semibold">Реквізити</h2>
          <Facts tender={tender} />
        </Card>

        <Card className="space-y-4">
          <h2 className="font-semibold">Поріг</h2>
          <p className="text-sm">
            {tender.threshold.value
              ? formatMoney(tender.threshold.value)
              : (tender.threshold.unavailable_reason ?? 'Поріг не визначено')}
          </p>
          <p className="text-xs text-muted-foreground">
            Порівняння з очікуваною вартістю, як опубліковано. Порогів у вікні 28.02–28.06.2022 за законом немає.
          </p>
        </Card>

        <Card className="space-y-4">
          <h2 className="font-semibold">Пояснення бала</h2>
          <Explanation tender={tender} datasetId={meta.dataset_id} tenderId={id} />
        </Card>

        <Card className="space-y-4">
          <h2 className="font-semibold">Додаткові сигнали</h2>
          <p className="text-xs leading-6 text-muted-foreground">
            Ці сигнали не входять до причин бала. Вони показують контекст процедури.
          </p>
          <SignalsList signals={tender.signals} />
        </Card>

        <Monitorings tenderId={id} datasetId={meta.dataset_id} />

        <Card className="space-y-4">
          <h2 className="font-semibold">Пов’язані процедури</h2>
          <Related tenderId={id} datasetId={meta.dataset_id} />
        </Card>
      </div>

      <aside aria-labelledby="expert-title">
        <Card className="space-y-4">
          <h2 id="expert-title" className="font-semibold">
            Моя перевірка
          </h2>
          {wide ? (
            <TenderWorkspace tenderId={id} datasetId={meta.dataset_id} />
          ) : (
            <TenderWorkspaceEntry tenderId={id} datasetId={meta.dataset_id} />
          )}
        </Card>
      </aside>
    </div>
  )
}

/** Назад через історію лише тоді, коли в ній є попередня сторінки; інакше — до стрічки. */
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

function Facts({ tender }: { tender: TenderDetail }) {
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
        <dt className="text-muted-foreground">Розкриття</dt>
        <dd>{DISCLOSURE_LABELS[tender.disclosure]}</dd>
      </div>
      <div>
        <dt className="text-muted-foreground">Категорія</dt>
        <dd>{tender.category ? (CATEGORY_LABELS[tender.category] ?? 'Категорія інша') : 'Не вказано'}</dd>
      </div>
      <div>
        <dt className="text-muted-foreground">CPV</dt>
        <dd className="font-mono">{tender.cpv ?? 'Не вказано'}</dd>
      </div>
      <div>
        <dt className="text-muted-foreground">Спосіб закупівлі</dt>
        <dd className="break-words font-mono">{tender.procurement_method_type}</dd>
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

function Monitorings({ tenderId, datasetId }: { tenderId: string; datasetId: string }) {
  const monitorings = useTenderMonitorings(tenderId, datasetId)
  return (
    <Card className="space-y-4">
      <h2 className="font-semibold">Моніторинги</h2>
      <p className="text-xs leading-6 text-muted-foreground">
        Статуси наведено за зібраними відомостями. Перевірте актуальні документи на Prozorro перед висновком.
      </p>
      <SectionBody section={monitorings}>
        {(items) =>
          items.length === 0 ? (
            <p className="text-sm text-muted-foreground">Моніторингів немає в поточних даних.</p>
          ) : (
            <MonitoringGroups items={items} />
          )
        }
      </SectionBody>
    </Card>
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
          endMessage={section.isError ? 'Усі доступні записи показано. Частина даних недоступна.' : undefined}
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
