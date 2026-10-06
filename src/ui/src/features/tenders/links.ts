/** Стрічка процедур одного замовника; назви та ідентифікатори кодуються для адреси. */
export function buyerFeedHref(
  buyerId: string,
  scope: {
    population?: 'scored' | 'catalog'
    cpv?: string | null
    dateFrom?: string | null
    dateTo?: string | null
  } = {},
): string {
  const params = new URLSearchParams({
    population: scope.population ?? 'scored',
    buyer_id: buyerId,
  })
  if (scope.cpv) params.set('cpv', scope.cpv)
  if (scope.dateFrom) params.set('date_from', scope.dateFrom)
  if (scope.dateTo) params.set('date_to', scope.dateTo)
  return `/tenders?${params.toString()}`
}

/** Повний профіль замовника за його ідентифікатором. */
export function buyerPageHref(buyerId: string): string {
  return `/buyers/${encodeURIComponent(buyerId)}`
}

/** Адреса, що відкриває короткий перегляд процедури на сторінці стрічки. */
export function tenderDrawerHref(tenderId: string): string {
  return `/tenders?tender=${encodeURIComponent(tenderId)}`
}

/** Повна картка процедури за її ідентифікатором. */
export function tenderPageHref(tenderId: string): string {
  return `/tenders/${encodeURIComponent(tenderId)}`
}
