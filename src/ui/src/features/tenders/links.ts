/** Стрічка процедур одного замовника; назви та ідентифікатори кодуються для адреси. */
export function buyerFeedHref(buyerId: string): string {
  return `/tenders?population=scored&buyer_id=${encodeURIComponent(buyerId)}`
}

/** Адреса, що відкриває короткий перегляд процедури на сторінці стрічки. */
export function tenderDrawerHref(tenderId: string): string {
  return `/tenders?tender=${encodeURIComponent(tenderId)}`
}

/** Повна картка процедури за її ідентифікатором. */
export function tenderPageHref(tenderId: string): string {
  return `/tenders/${encodeURIComponent(tenderId)}`
}
