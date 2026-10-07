/**
 * Покоління сесії зростає при виході, вході й завершенні сесії. Відповідь на запит, розпочатий у
 * попередньому поколінні, не має права ні писати в кеш, ні завершувати нову сесію.
 */
let epoch = 0
const requestEpochs = new WeakMap<Request, number>()
const responseEpochs = new WeakMap<Response, number>()

export function sessionEpoch(): number {
  return epoch
}

export function startNewSession(): void {
  epoch += 1
}

export function stampRequest(request: Request): void {
  requestEpochs.set(request, epoch)
}

/** Переносить покоління запиту на його відповідь, щоб помилка знала, до якої сесії належить. */
export function stampResponse(request: Request, response: Response): void {
  responseEpochs.set(response, requestEpochs.get(request) ?? epoch)
}

export function epochOfResponse(response: Response): number | undefined {
  return responseEpochs.get(response)
}
