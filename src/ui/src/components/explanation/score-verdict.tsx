import type { components } from '@/lib/api/schema'
import { useTenderExplanation } from '@/features/tender-detail/use-tender-detail'
import { isAdditive, linkReproducesScore } from './contributions'
import { buildVerdict } from './verdict'

type Tender = Pick<components['schemas']['TenderDetail'], 'score' | 'priority_band' | 'top_1pct'>

/** Короткий людський висновок над карткою: чому процедура має такий пріоритет, з реальних внесків факторів. */
export function ScoreVerdict({ tender, tenderId, datasetId }: { tender: Tender; tenderId: string; datasetId: string }) {
  const scored = tender.score !== null
  const explanation = useTenderExplanation(tenderId, datasetId, scored)
  // Без бала висновок не потрібен: причину відсутності оцінки пояснює позначка пріоритету.
  if (!scored) return null

  const body = explanation.data?.data.explanation ?? null
  const consistent = body !== null && isAdditive(body) && linkReproducesScore(body.raw_score, body.score)
  const verdict = buildVerdict({
    band: tender.priority_band,
    top1pct: tender.top_1pct,
    contributions: consistent ? body.contributions : null,
  })

  return (
    <section aria-label="Короткий висновок" className="space-y-2">
      <p className="text-base font-semibold leading-7">{verdict.headline}</p>
      {verdict.reasons && <p className="text-sm leading-7">{verdict.reasons}</p>}
    </section>
  )
}
