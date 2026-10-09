import { useMutation } from '@tanstack/react-query'
import { api } from '@/lib/api/client'
import { toApiFailure } from '@/lib/api/errors'
import type { paths } from '@/lib/api/schema'
import { toTenderQuery, type TenderFilters } from './filters'

type ExportQuery = NonNullable<paths['/api/v1/tenders/export']['get']['parameters']['query']>

/** Верхня межа рядків у файлі; збігається з `export_max_rows` сервера, що перевіряє контрактний тест. */
export const EXPORT_MAX_ROWS = 50_000

/** Ті самі фільтри й порядок, що й у стрічці, але без курсора й розміру сторінки: сторінкує сервер. */
export function toExportQuery(filters: TenderFilters, datasetId: string | null, stratified: boolean): ExportQuery {
  const { limit, cursor, ...selection } = toTenderQuery(filters, { cursor: null, datasetId }, stratified)
  void limit
  void cursor
  return selection
}

/** Назва за локальною датою користувача, бо файл шукають за днем, коли його вивантажили. */
export function exportFilename(day: Date): string {
  const month = String(day.getMonth() + 1).padStart(2, '0')
  const date = String(day.getDate()).padStart(2, '0')
  return `varta-procedures-${day.getFullYear()}-${month}-${date}.csv`
}

export type ExportCompleteness = 'complete' | 'rows' | 'time'

/** Примітку про усічення сервер дописує останнім рядком файлу, тому читається лише хвіст. */
async function completenessOf(blob: Blob): Promise<ExportCompleteness> {
  const lines = (await blob.slice(-2048).text()).split(/\r?\n/)
  if (lines.some((line) => line.startsWith('Експорт неповний'))) return 'time'
  if (lines.some((line) => line.startsWith('Експорт усічено'))) return 'rows'
  return 'complete'
}

function saveBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.append(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}

/**
 * Вивантаження поточної вибірки. Файл читається повністю через fetch із cookie сесії й зберігається лише після
 * завершення потоку, тому обірване вивантаження не лишає на диску обрізаний файл.
 */
export function useTenderExport(
  filters: TenderFilters,
  { stratified, datasetId }: { stratified: boolean; datasetId: string | null },
) {
  return useMutation({
    mutationFn: async (): Promise<{ perBuyerDropped: boolean; completeness: ExportCompleteness }> => {
      const result = await api.GET('/api/v1/tenders/export', {
        params: { query: toExportQuery(filters, datasetId, stratified) },
        parseAs: 'blob',
        headers: { Accept: 'text/csv' },
      })
      if (result.error !== undefined || result.data === undefined) throw toApiFailure(result.response, result.error)
      const completeness = await completenessOf(result.data)
      saveBlob(result.data, exportFilename(new Date()))
      return {
        perBuyerDropped: result.response.headers.get('X-Export-Per-Buyer-Dropped') === 'true',
        completeness,
      }
    },
  })
}
