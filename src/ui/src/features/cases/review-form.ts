import { EVIDENCE_MAX_COUNT, EVIDENCE_REFERENCE_MAX_LENGTH, REASON_MAX_LENGTH } from './labels'
import type { Review, ReviewInput } from './use-cases'

export type EvidenceKind = 'url' | 'field'
export type EvidenceDraft = { id: string; kind: EvidenceKind; reference: string; description: string }
/** Версія case і чинна редакція, від яких відштовхувалась чернетка: саме вони йдуть у запит. */
export type DraftBase = { revision: number; supersedesId: string | null }
export type ReviewDraft = {
  verdict: ReviewInput['verdict'] | ''
  category: string
  reason: string
  evidence: EvidenceDraft[]
  baseRevision: number
  baseSupersedesId: string | null
}
export type ReviewErrors = {
  verdict?: string
  category?: string
  reason?: string
  evidence?: string
  items: Record<string, { reference?: string; description?: string }>
}

export function emptyDraft(base: DraftBase): ReviewDraft {
  return {
    verdict: '',
    category: '',
    reason: '',
    evidence: [],
    baseRevision: base.revision,
    baseSupersedesId: base.supersedesId,
  }
}

export function newEvidence(): EvidenceDraft {
  return { id: globalThis.crypto.randomUUID(), kind: 'url', reference: '', description: '' }
}

/**
 * Виправлення починається з попереднього висновку; ідентифікатори доказів стабільні між рендерами.
 * Тема поза чинною рубрикою (старий запис) не переноситься: її треба обрати знову.
 */
export function draftFromReview(review: Review, base: DraftBase, knownCategories: readonly string[]): ReviewDraft {
  return {
    baseRevision: base.revision,
    baseSupersedesId: base.supersedesId,
    verdict: review.verdict,
    category: knownCategories.includes(review.category) ? review.category : '',
    reason: review.reason,
    evidence: review.evidence.map((item, index) => ({
      id: `${review.id}:${index}`,
      kind: item.kind,
      reference: item.reference,
      description: item.description,
    })),
  }
}

/**
 * Чи збігається зміст двох чернеток; базова ревізія й ідентифікатори доказів не рахуються.
 * З обрізанням пробілів порівнюється те, що піде на сервер; точне порівняння потрібне для автоскидання
 * чернетки, інакше пробіл у кінці слова стирався б під час набору.
 */
export function sameContent(left: ReviewDraft, right: ReviewDraft, trimmed = true): boolean {
  const cut = (text: string) => (trimmed ? text.trim() : text)
  const flat = (draft: ReviewDraft) =>
    JSON.stringify([
      draft.verdict,
      draft.category,
      cut(draft.reason),
      draft.evidence.map((item) => [item.kind, cut(item.reference), cut(item.description)]),
    ])
  return flat(left) === flat(right)
}

/** Дозволені лише http(s)-посилання без облікових даних і пробілів, як і на сервері. */
export function isSafeUrl(value: string): boolean {
  if (/\s|\\/.test(value)) return false
  try {
    const url = new URL(value)
    return (
      (url.protocol === 'http:' || url.protocol === 'https:') && url.hostname !== '' && !url.username && !url.password
    )
  } catch {
    return false
  }
}

/** Повертає null, якщо чернетка придатна до надсилання. */
export function validateDraft(draft: ReviewDraft): ReviewErrors | null {
  const errors: ReviewErrors = { items: {} }
  if (draft.verdict === '') errors.verdict = 'Оберіть висновок.'
  if (draft.category === '') errors.category = 'Оберіть тему перевірки.'
  if (draft.reason.trim() === '') errors.reason = 'Додайте обґрунтування.'
  else if (draft.reason.length > REASON_MAX_LENGTH) {
    errors.reason = `Обґрунтування — не більш як ${REASON_MAX_LENGTH} символів.`
  }
  if (draft.verdict === 'risk_confirmed' && draft.evidence.length === 0) {
    errors.evidence = 'Для підтвердженого ризику потрібен хоча б один доказ.'
  }
  if (draft.evidence.length > EVIDENCE_MAX_COUNT) {
    errors.evidence = `Доказів не може бути більше ${EVIDENCE_MAX_COUNT}.`
  }
  for (const item of draft.evidence) {
    const reference = item.reference.trim()
    const problem: { reference?: string; description?: string } = {}
    if (reference === '' || reference.length > EVIDENCE_REFERENCE_MAX_LENGTH) {
      problem.reference =
        item.kind === 'url'
          ? 'Вкажіть посилання, що починається з http:// або https://.'
          : 'Вкажіть шлях до поля, що починається з «/», наприклад /tender/cpv.'
    } else if (item.kind === 'url' && !isSafeUrl(reference)) {
      problem.reference = 'Посилання має починатися з http:// або https:// і не містити пароля чи пробілів.'
    } else if (item.kind === 'field' && !reference.startsWith('/')) {
      problem.reference = 'Шлях до поля починається з «/», наприклад /tender/cpv.'
    }
    if (item.description.trim() === '') problem.description = 'Опишіть, що підтверджує цей доказ.'
    if (problem.reference || problem.description) errors.items[item.id] = problem
  }
  const failed =
    errors.verdict || errors.category || errors.reason || errors.evidence || Object.keys(errors.items).length > 0
  return failed ? errors : null
}

/** Збирає тіло запиту; власника, автора й походження встановлює сервер. */
export function toReviewInput(draft: ReviewDraft, rubricVersion: string): ReviewInput {
  return {
    verdict: draft.verdict as ReviewInput['verdict'],
    category: draft.category as ReviewInput['category'],
    reason: draft.reason.trim(),
    evidence: draft.evidence.map((item) => ({
      kind: item.kind,
      reference: item.reference.trim(),
      description: item.description.trim(),
    })),
    rubric_version: rubricVersion as ReviewInput['rubric_version'],
    supersedes_id: draft.baseSupersedesId,
    expected_revision: draft.baseRevision,
  }
}
