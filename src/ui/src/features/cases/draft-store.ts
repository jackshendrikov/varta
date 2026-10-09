import { useCallback, useSyncExternalStore } from 'react'
import { AttemptKey } from '@/lib/api/idempotency'

type Entry = { value: unknown; dirty: boolean }

/**
 * Чернетки лише в пам'яті вкладки: приватні тексти не потрапляють ані в адресу, ані в
 * localStorage. Вони переживають навігацію й прострочення сесії (кеш запитів очищується,
 * а ці дані ні), але не перезавантаження сторінки й не вихід.
 */
const drafts = new Map<string, Entry>()
const attempts = new Map<string, AttemptKey>()
const listeners = new Set<() => void>()

function emit() {
  for (const listener of listeners) listener()
}

function subscribe(listener: () => void) {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

/** Ключ містить власника, щоб чужа чернетка ніколи не потрапила в чужу форму. */
export function draftKey(userId: string, kind: 'review' | 'note' | 'search-new' | 'search-name', id: string): string {
  return `${userId}|${kind}|${id}`
}

/** Чи є правки, яких немає на сервері. Чернетка, що збіглася з сервером, не рахується. */
export function hasUnsavedDrafts(): boolean {
  for (const entry of drafts.values()) if (entry.dirty) return true
  return false
}

// Попередження про закриття не залежить від змонтованих форм: після переходу на іншу сторінку чернетка
// лишається в пам'яті, і перезавантаження знищило б її мовчки.
if (typeof window !== 'undefined') {
  window.addEventListener('beforeunload', (event) => {
    if (hasUnsavedDrafts()) event.preventDefault()
  })
}

/** Ключ ідемпотентності спроби запису для цієї чернетки. */
export function attemptFor(key: string): AttemptKey {
  let attempt = attempts.get(key)
  if (!attempt) {
    attempt = new AttemptKey()
    attempts.set(key, attempt)
  }
  return attempt
}

/** Спробу завершено відповіддю сервера: наступний запис є новою дією. */
export function forgetAttempt(key: string) {
  attempts.delete(key)
}

/**
 * Видалення чернетки після успішного запису. Якщо користувач за цей час змінив чернетку
 * (інший об'єкт у сховищі), нові правки не стираються.
 */
export function discardDraftIf(key: string, submitted: unknown) {
  if (drafts.get(key)?.value === submitted && drafts.delete(key)) emit()
}

/** Видалення без умови: чернетка збігається з даними сервера й нічого не втрачає. */
export function discardDraft(key: string) {
  if (drafts.delete(key)) emit()
}

export function clearAllDrafts() {
  attempts.clear()
  if (drafts.size === 0) return
  drafts.clear()
  emit()
}

/** Після входу іншого користувача чернетки попереднього видаляються. */
export function dropDraftsOfOthers(userId: string) {
  for (const key of [...attempts.keys()]) {
    if (!key.startsWith(`${userId}|`)) attempts.delete(key)
  }
  let changed = false
  for (const key of [...drafts.keys()]) {
    if (!key.startsWith(`${userId}|`)) {
      drafts.delete(key)
      changed = true
    }
  }
  if (changed) emit()
}

/**
 * Чернетка форми. dirty = false для чернетки, що збігається з сервером (наприклад, зафіксована
 * основа): вона не блокує закриття сторінки.
 */
export function useDraft<T>(key: string): { draft: T | undefined; setDraft: (value: T, dirty?: boolean) => void } {
  const entry = useSyncExternalStore(subscribe, () => drafts.get(key))
  const setDraft = useCallback(
    (value: T, dirty = true) => {
      drafts.set(key, { value, dirty })
      emit()
    },
    [key],
  )
  return { draft: entry?.value as T | undefined, setDraft }
}
