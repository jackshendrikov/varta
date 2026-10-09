/** Назви способів закупівлі за довідником procurement_segments.csv; невідомий код показується як є. */
export const METHOD_LABELS: Record<string, string> = {
  reporting: 'Звіт про договір без використання електронної системи',
  negotiation: 'Переговорна процедура',
  'negotiation.quick': 'Переговорна процедура, скорочена',
  belowThreshold: 'Допорогова закупівля',
  priceQuotation: 'Запит ціни пропозицій',
  competitiveOrdering: 'Конкурентний відбір',
  requestForProposal: 'Запит пропозицій',
  'simple.defense': 'Спрощені торги, оборонні',
  aboveThreshold: 'Відкриті торги з особливостями',
  aboveThresholdUA: 'Відкриті торги',
  aboveThresholdEU: 'Відкриті торги з публікацією англійською мовою',
  'aboveThresholdUA.defense': 'Відкриті торги, оборонні',
  esco: 'Енергосервіс',
  closeFrameworkAgreementUA: 'Укладення рамкової угоди',
  closeFrameworkAgreementSelectionUA: 'Відбір за рамковою угодою',
  competitiveDialogueUA: 'Конкурентний діалог',
  competitiveDialogueEU: 'Конкурентний діалог з публікацією англійською мовою',
  'competitiveDialogueUA.stage2': 'Конкурентний діалог, другий етап',
  'complexAsset.arma': 'Продаж або передача в управління активів АРМА',
}

/** Типи замовника Prozorro, зміст яких задокументовано; решта лишається кодом джерела. */
export const ENTITY_KIND_LABELS: Record<string, string> = {
  general: 'Звичайний замовник',
  special: 'Замовник в окремих сферах господарювання',
  defense: 'Оборонний замовник',
}

/** Групи способів закупівлі за рівнем змагання; модель оцінює лише першу. */
export const SEGMENT_LABELS: Record<string, string> = {
  A: 'закупівлі без відкритого змагання',
  B: 'спрощені конкурентні закупівлі',
  C: 'відкриті конкурентні торги',
}

/** Смуги очікуваної вартості, у межах яких порівнюються процедури; це не правові пороги. */
export const AMOUNT_BAND_LABELS: Record<string, string> = {
  lt_50k: 'до 50 тис. грн',
  '50k_100k': '50–100 тис. грн',
  '100k_200k': '100–200 тис. грн',
  '200k_1m': '200 тис.–1 млн грн',
  ge_1m: 'від 1 млн грн',
  unknown_amount: 'сума невідома',
}

/** Типи порушень у висновках ДАСУ за config/audit_violation_types_v2.csv. */
export const VIOLATION_LABELS: Record<string, string> = {
  administrativePenalties: 'адміністративний наслідок',
  contractsWithoutProcurement: 'договір укладено без обов’язкової процедури закупівлі',
  corruptionAwarded: 'порушення на стадії визначення переможця',
  corruptionBidSecurity: 'порушення щодо забезпечення пропозиції',
  corruptionBiddingDocuments: 'порушення у тендерній документації',
  corruptionCancelled: 'порушення під час відміни закупівлі',
  corruptionChanges: 'порушення під час зміни договору',
  corruptionConsideration: 'порушення під час розгляду пропозиції',
  corruptionContracting: 'порушення на стадії укладення договору',
  corruptionDescription: 'порушення в описі закупівлі',
  corruptionFailureDocuments: 'відсутність обов’язкових документів',
  corruptionProcurementMethodType: 'неправомірний вид процедури закупівлі',
  corruptionPublicDisclosure: 'порушення оприлюднення закупівлі',
  corruptionUntimely: 'порушення строків закупівлі',
  deadlineForThePublicationDocumentation: 'порушення строку публікації документації',
  inaccuratePersonalData: 'неточність персональних даних',
  notComplyDecisionACU: 'невиконання рішення органу оскарження',
  rejectionOfBidsNotByLaw: 'неправомірне відхилення пропозиції',
  servicesWithoutProcurementProcedure: 'послуги придбано без обов’язкової процедури',
  useProceduresNotByLaw: 'неправомірний вибір процедури закупівлі',
  other: 'інше порушення',
}
