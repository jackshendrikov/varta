import { describe, expect, it } from 'vitest'
import type { components } from '@/lib/api/schema'
import {
  formatLogOdds,
  isAdditive,
  linkReproducesScore,
  sortByImpact,
} from './contributions'

type Contribution = components['schemas']['Contribution']

function contribution(feature: string, value: number): Contribution {
  return {
    feature,
    label: feature,
    contribution: value,
    model_value: null,
    observed: true,
    raw_value: null,
    raw_unavailable_reason: null,
  }
}

describe('розклад внесків', () => {
  it('сортує внески за модулем, від’ємні й додатні разом', () => {
    const sorted = sortByImpact([
      contribution('a', -0.2),
      contribution('b', 0.5),
      contribution('c', 0.1),
    ])

    expect(sorted.map(({ feature }) => feature)).toEqual(['b', 'a', 'c'])
  })

  it('підтверджує адитивність, коли base + внески дорівнюють raw_score', () => {
    const ok = isAdditive({
      base_value: -1,
      raw_score: -0.5,
      contributions: [contribution('a', 0.7), contribution('b', -0.2)],
    })

    expect(ok).toBe(true)
  })

  it('не підтверджує адитивність, коли сума розходиться з raw_score', () => {
    const ok = isAdditive({
      base_value: -1,
      raw_score: -0.1,
      contributions: [contribution('a', 0.7), contribution('b', -0.2)],
    })

    expect(ok).toBe(false)
  })

  it('підтверджує, що sigmoid(raw_score) відтворює бал у межах похибки', () => {
    expect(linkReproducesScore(-0.5, '0.377540669')).toBe(true)
  })

  it('не підтверджує бал, який не відповідає sigmoid(raw_score)', () => {
    expect(linkReproducesScore(-0.5, '0.500000000')).toBe(false)
  })

  it('показує від’ємний внесок зі знаком мінус і три знаки після коми', () => {
    expect(formatLogOdds(-0.25)).toBe('−0,250')
    expect(formatLogOdds(0.7)).toBe('+0,700')
    expect(formatLogOdds(0)).toBe('0,000')
  })
})
