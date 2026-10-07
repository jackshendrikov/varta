import { CoverageNotice } from '@/components/meta'
import type { components } from '@/lib/api/schema'
import { formatCount, formatDate, formatDateTime } from '@/lib/format'

type DatasetMeta = components['schemas']['DatasetMeta']

/** Джерела, період і покриття знімка; невідома дата актуальності лишається невідомою. */
export function DatasetSection({ dataset }: { dataset: DatasetMeta }) {
  const { source_time: time } = dataset
  return (
    <section aria-labelledby="dataset-title" className="space-y-3">
      <h2 id="dataset-title" className="text-lg font-semibold">
        Дані, джерела й покриття
      </h2>
      <p className="text-sm leading-7 text-muted-foreground">{dataset.scope_description}</p>
      <dl className="grid gap-x-8 gap-y-2 text-sm sm:grid-cols-[max-content_1fr]">
        <dt className="text-muted-foreground">Період процедур</dt>
        <dd>
          {formatDate(dataset.period.from)} – {formatDate(dataset.period.to)} (за датою процедури, Європа/Київ)
        </dd>
        <dt className="text-muted-foreground">Дата побудови знімка</dt>
        <dd>{formatDateTime(dataset.built_at)}</dd>
        <dt className="text-muted-foreground">Дата отримання даних</dt>
        <dd>{time.observed_at ? formatDateTime(time.observed_at) : 'Дата невідома'}</dd>
        <dt className="text-muted-foreground">Актуальність джерел</dt>
        <dd>
          {time.as_of
            ? formatDateTime(time.as_of)
            : `Дату актуальності джерел не встановлено${time.unknown_reason ? `: ${time.unknown_reason}` : ''}`}
        </dd>
        <dt className="text-muted-foreground">Усі оцінені процедури набору</dt>
        <dd>{formatCount(dataset.reference_n)} процедур</dd>
      </dl>
      {dataset.sources.length > 0 && (
        <details className="text-sm">
          <summary className="min-h-11 cursor-pointer py-3 font-semibold">
            Джерела знімка ({formatCount(dataset.sources.length)})
          </summary>
          <p className="pb-2 text-xs leading-6 text-muted-foreground">
            Технічні ідентифікатори наборів, з яких побудовано знімок. Опис джерел — у розділі «Як працює Varta».
          </p>
          <ul aria-label="Джерела знімка" className="columns-1 gap-6 font-mono text-xs sm:columns-2">
            {dataset.sources.map((source) => (
              <li key={source} className="break-all">
                {source}
              </li>
            ))}
          </ul>
        </details>
      )}
      <CoverageNotice coverage={dataset.coverage} />
    </section>
  )
}
