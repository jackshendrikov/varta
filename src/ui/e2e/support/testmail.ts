const ENDPOINT = 'https://api.testmail.app/api/json'
const CODE_PATTERN = /Ваш код входу:\s*([0-9]{6})(?![0-9])/

type TestmailEmail = { text?: string | null; timestamp?: number }
type TestmailReply = { result?: string; message?: string | null; emails?: TestmailEmail[] }

export type WaitForLoginCodeOptions = {
  apiKey: string
  namespace: string
  tag: string
  /** Початок вікна пошуку, мс Unix. */
  since: number
  timeoutMs: number
  fetchImpl?: typeof fetch
}

/** Дістає шестизначний код входу з тексту листа; інші числа в листі ігноруються. */
export function extractLoginCode(text: string): string | null {
  return CODE_PATTERN.exec(text)?.[1] ?? null
}

/** Чекає лист через livequery і повертає код із найновішого; ключ у повідомлення помилок не потрапляє. */
export async function waitForLoginCode(options: WaitForLoginCodeOptions): Promise<string> {
  const { apiKey, namespace, tag, since, timeoutMs, fetchImpl = fetch } = options
  const query = new URLSearchParams({
    apikey: apiKey,
    namespace,
    tag,
    timestamp_from: String(since),
    livequery: 'true',
  })
  let response: Response
  try {
    // 307 від livequery клієнт має слідувати; загальний час обмежує єдиний сигнал.
    response = await fetchImpl(`${ENDPOINT}?${query}`, {
      redirect: 'follow',
      signal: AbortSignal.timeout(timeoutMs),
    })
  } catch (error) {
    if (error instanceof Error && (error.name === 'TimeoutError' || error.name === 'AbortError')) {
      throw new Error(`Testmail: timed out after ${timeoutMs} ms waiting for a letter (tag ${tag})`, { cause: error })
    }
    throw new Error(`Testmail: request failed (${error instanceof Error ? error.name : 'unknown error'})`, {
      cause: error,
    })
  }
  if (!response.ok) throw new Error(`Testmail: unexpected HTTP status ${response.status}`)

  const body = (await response.json()) as TestmailReply
  if (body.result !== 'success') throw new Error(`Testmail: API returned fail: ${body.message ?? 'no message'}`)
  const emails = body.emails ?? []
  if (emails.length === 0) throw new Error(`Testmail: no letters for tag ${tag} since ${since}`)

  // Порядок відповіді не гарантуємо: беремо лист із найбільшою міткою часу.
  const newest = emails.reduce((best, item) => ((item.timestamp ?? 0) > (best.timestamp ?? 0) ? item : best))
  const code = extractLoginCode(newest.text ?? '')
  if (!code) throw new Error('Testmail: the newest letter does not contain a login code')
  return code
}
