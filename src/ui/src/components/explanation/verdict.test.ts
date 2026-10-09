import { describe, expect, it } from 'vitest'
import type { components } from '@/lib/api/schema'
import { buildVerdict, topReasons } from './verdict'

type Contribution = components['schemas']['Contribution']

function item(feature: string, contribution: number, raw: Contribution['raw_value'], observed = true): Contribution {
  return {
    feature,
    label: 'технічний опис',
    contribution,
    model_value: null,
    observed,
    raw_value: raw,
    raw_unavailable_reason: null,
  }
}

describe('короткий висновок', () => {
  it('бере до трьох найсильніших додатних причин за спаданням внеску', () => {
    const reasons = topReasons([
      item('in_salient_band_1pct', 0.2, 1),
      item('audit_positive_outcomes_365d', 0.9, 2),
      item('log_amount', 0.5, 11),
      item('method_code', 0.1, 'reporting'),
      item('cpv2_code', -0.4, '09'),
    ])

    expect(reasons).toEqual([
      'у замовника за останній рік перевірки знаходили порушення',
      'розмір суми закупівлі',
      'сума лише трохи нижча за поріг',
    ])
  })

  it('пропускає підставлені значення, нульові прапорці та фактори без людської назви', () => {
    const reasons = topReasons([
      item('pair_first_time', 0.8, 0),
      item('method_code', 0.7, 'reporting', false),
      item('unknown_feature', 0.6, 1),
      item('log_amount', 0.5, 11),
    ])

    expect(reasons).toEqual(['розмір суми закупівлі'])
  })

  it('без пояснення називає лише групу, а не вигадує причини', () => {
    const verdict = buildVerdict({ band: 'C', top1pct: false, contributions: null })

    expect(verdict.headline).toContain('нижчого пріоритету')
    expect(verdict.reasons).toBeNull()
  })

  it('додає верхній 1% і не вживає службових слів', () => {
    const verdict = buildVerdict({ band: null, top1pct: true, contributions: [item('log_amount', 0.5, 11)] })

    expect(verdict.headline).toContain('групу пріоритету для неї не визначено')
    expect(verdict.headline).toContain('верхнього 1%')
    expect(`${verdict.headline}${verdict.reasons}`).not.toMatch(/страт|процентил|логарифм/i)
  })

  it('для групи A не повторює верхній 1% двічі', () => {
    const verdict = buildVerdict({ band: 'A', top1pct: true, contributions: null })

    expect(verdict.headline).toContain('найвищого пріоритету')
    expect(verdict.headline).not.toContain('верхнього 1%')
  })

  it('коли причин немає, чесно каже про це', () => {
    const verdict = buildVerdict({ band: 'A', top1pct: false, contributions: [item('log_amount', -0.5, 11)] })

    expect(verdict.reasons).toContain('Жоден фактор окремо не підвищив бал')
  })
})
