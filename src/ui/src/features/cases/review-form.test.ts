import { describe, expect, it } from 'vitest'
import {
  draftFromReview,
  emptyDraft,
  sameContent,
  isSafeUrl,
  toReviewInput,
  validateDraft,
  type EvidenceDraft,
  type ReviewDraft,
} from './review-form'
import type { Review } from './use-cases'

const urlEvidence: EvidenceDraft = {
  id: 'e1',
  kind: 'url',
  reference: 'https://example.org/doc',
  description: 'Звіт замовника',
}

function filled(overrides: Partial<ReviewDraft> = {}): ReviewDraft {
  return {
    verdict: 'risk_not_confirmed',
    category: 'competition',
    reason: 'Сигнал пояснюється звичайною практикою.',
    evidence: [],
    baseRevision: 4,
    baseSupersedesId: null,
    ...overrides,
  }
}

const base = { revision: 4, supersedesId: null }

describe('validateDraft', () => {
  it('приймає повну чернетку без доказів для не підтвердженого ризику', () => {
    expect(validateDraft(filled())).toBeNull()
  })

  it('вимагає висновок, тему та обґрунтування', () => {
    const errors = validateDraft(emptyDraft(base))
    expect(errors?.verdict).toBeDefined()
    expect(errors?.category).toBeDefined()
    expect(errors?.reason).toBeDefined()
  })

  it('не приймає обґрунтування з самих пробілів', () => {
    expect(validateDraft(filled({ reason: '   \n ' }))?.reason).toBeDefined()
  })

  it('для підтвердженого ризику вимагає хоча б один доказ', () => {
    expect(validateDraft(filled({ verdict: 'risk_confirmed' }))?.evidence).toMatch(/хоча б один доказ/)
    expect(validateDraft(filled({ verdict: 'risk_confirmed', evidence: [urlEvidence] }))).toBeNull()
  })

  it('відхиляє небезпечне посилання й порожній опис доказу', () => {
    const errors = validateDraft(
      filled({
        evidence: [{ ...urlEvidence, reference: 'javascript:alert(1)', description: ' ' }],
      }),
    )
    expect(errors?.items.e1?.reference).toBeDefined()
    expect(errors?.items.e1?.description).toBeDefined()
  })

  it('для поля знімка вимагає шлях, що починається з «/»', () => {
    const bad = validateDraft(filled({ evidence: [{ ...urlEvidence, kind: 'field', reference: 'tender/cpv' }] }))
    expect(bad?.items.e1?.reference).toBeDefined()
    const good = validateDraft(filled({ evidence: [{ ...urlEvidence, kind: 'field', reference: '/tender/cpv' }] }))
    expect(good).toBeNull()
  })

  it('не допускає більше 20 доказів', () => {
    const many = Array.from({ length: 21 }, (_, index) => ({ ...urlEvidence, id: `e${index}` }))
    expect(validateDraft(filled({ evidence: many }))?.evidence).toMatch(/20/)
  })
})

describe('isSafeUrl', () => {
  it.each(['https://example.org', 'http://example.org/a?b=1'])('дозволяє %s', (value) => {
    expect(isSafeUrl(value)).toBe(true)
  })

  it.each(['javascript:alert(1)', 'ftp://example.org', 'https://user:pw@example.org', 'https://exa mple.org', 'x'])(
    'відхиляє %s',
    (value) => {
      expect(isSafeUrl(value)).toBe(false)
    },
  )
})

describe('toReviewInput', () => {
  it('обрізає пробіли й бере ревізію та попередню редакцію з основи чернетки, а не з кешу', () => {
    const input = toReviewInput(
      filled({
        reason: '  текст  ',
        evidence: [{ ...urlEvidence, description: ' опис ' }],
        baseRevision: 3,
        baseSupersedesId: 'prev-id',
      }),
      'varta-expert-review-v1',
    )
    expect(input).toEqual({
      verdict: 'risk_not_confirmed',
      category: 'competition',
      reason: 'текст',
      evidence: [{ kind: 'url', reference: 'https://example.org/doc', description: 'опис' }],
      rubric_version: 'varta-expert-review-v1',
      supersedes_id: 'prev-id',
      expected_revision: 3,
    })
  })
})

describe('sameContent', () => {
  it('ігнорує пробіли на краях, ідентифікатори доказів і базову ревізію', () => {
    const left = filled({ reason: ' текст ', evidence: [urlEvidence], baseRevision: 1 })
    const right = filled({ reason: 'текст', evidence: [{ ...urlEvidence, id: 'інший' }], baseRevision: 9 })
    expect(sameContent(left, right)).toBe(true)
  })

  it('у точному режимі бачить пробіл у кінці, щоб набір тексту не скидав чернетку', () => {
    expect(sameContent(filled({ reason: 'текст ' }), filled({ reason: 'текст' }), false)).toBe(false)
  })

  it.each([
    ['вердикт', { verdict: 'insufficient_info' as const }],
    ['тема', { category: 'other' }],
    ['обґрунтування', { reason: 'Інше обґрунтування.' }],
    ['доказ', { evidence: [urlEvidence] }],
  ])('бачить зміну: %s', (_name, patch) => {
    expect(sameContent(filled(), filled(patch))).toBe(false)
  })
})

describe('draftFromReview', () => {
  const review = {
    id: 'r1',
    verdict: 'risk_confirmed',
    category: 'competition',
    reason: 'Причина',
    evidence: [{ kind: 'url', reference: 'https://example.org', description: 'Опис' }],
  } as unknown as Review

  it('переносить висновок у форму виправлення зі стабільними ідентифікаторами доказів', () => {
    const draft = draftFromReview(review, { revision: 5, supersedesId: 'r1' }, ['competition'])
    expect(draft).toEqual(draftFromReview(review, { revision: 5, supersedesId: 'r1' }, ['competition']))
    expect(draft.evidence[0]?.id).toBe('r1:0')
    expect(draft.baseRevision).toBe(5)
    expect(draft.baseSupersedesId).toBe('r1')
  })

  it('не переносить тему поза чинною рубрикою: її треба обрати знову', () => {
    const legacy = { ...review, category: 'procedure' } as Review
    expect(draftFromReview(legacy, base, ['competition']).category).toBe('')
  })
})
