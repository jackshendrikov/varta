/** Новий ключ ідемпотентності: ASCII без пробілів, до 256 символів, як вимагає API. */
export function newIdempotencyKey(): string {
  return globalThis.crypto.randomUUID()
}

/**
 * Ключ однієї спроби запису. Повтор того самого змісту (подвійний клік, повтор після
 * збою мережі) надсилає той самий ключ, а змінений зміст отримує новий, бо інакше сервер
 * відповів би idempotency_conflict.
 */
export class AttemptKey {
  private current: { key: string; fingerprint: string } | null = null

  keyFor(payload: unknown): string {
    const fingerprint = JSON.stringify(payload)
    if (this.current?.fingerprint !== fingerprint) {
      this.current = { key: newIdempotencyKey(), fingerprint }
    }
    return this.current.key
  }

  /** Після відповіді сервера спробу завершено: наступний запис є новою дією. */
  reset(): void {
    this.current = null
  }
}
