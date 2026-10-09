import { useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '@/lib/api/client'
import { unwrap } from '@/lib/api/errors'
import type { components } from '@/lib/api/schema'

type FilterDimension = components['schemas']['FilterDimension']

/** Довідники публікації; той самий ключ у формі фільтрів, тож мережевий запит лише один. */
export const filtersQuery = {
  queryKey: ['filters', 'dictionary'] as const,
  queryFn: async () => unwrap(await api.GET('/api/v1/filters')),
  staleTime: Infinity,
}

export type Dictionary = {
  /** Назва коду CPV з п'яти цифр за єдиним закупівельним словником. */
  cpvName: (code: string | null | undefined) => string | null
  /** Назва розділу CPV з двох цифр; у словнику розділ записано як код із нулями в кінці. */
  cpvDivisionName: (division: string | null | undefined) => string | null
  /** Людська назва регіону; службові значення на кшталт нулів не показуються. */
  regionName: (region: string | null | undefined) => string | null
}

const CYRILLIC = /[А-Яа-яІіЇїЄєҐґ]/u

/** Будує пошук назв; до завантаження довідника регіон показується, лише якщо це текст, а не код. */
export function buildDictionary(dimensions: FilterDimension[] | undefined): Dictionary {
  const cpv = new Map<string, string>()
  const regions = new Map<string, string | null>()
  for (const dimension of dimensions ?? []) {
    for (const { value, label, coverage } of dimension.values) {
      const known = coverage.observed > 0 && label.trim() !== '' && label !== value
      if (dimension.id === 'cpv' && known) cpv.set(value, label)
      if (dimension.id === 'region') {
        regions.set(value, coverage.observed > 0 && CYRILLIC.test(label) ? label : null)
      }
    }
  }
  return {
    cpvName: (code) => (code ? (cpv.get(code) ?? null) : null),
    cpvDivisionName: (division) => (division && /^\d{2}$/.test(division) ? (cpv.get(`${division}000`) ?? null) : null),
    regionName: (region) => {
      const value = region?.trim()
      if (!value) return null
      if (regions.has(value)) return regions.get(value) ?? null
      return CYRILLIC.test(value) ? value : null
    },
  }
}

/** Відповідь неочікуваної форми дає порожній довідник: заголовки тоді лишаються кодами, а сторінка працює. */
function dimensionsOf(body: unknown): FilterDimension[] {
  const dimensions = (body as { data?: { dimensions?: unknown } } | undefined)?.data?.dimensions
  return Array.isArray(dimensions) ? (dimensions as FilterDimension[]) : []
}

export function useDictionary(): Dictionary {
  const { data } = useQuery(filtersQuery)
  return useMemo(() => buildDictionary(data ? dimensionsOf(data) : undefined), [data])
}
