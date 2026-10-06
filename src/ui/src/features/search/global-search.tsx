import { useEffect, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import * as Dialog from '@radix-ui/react-dialog'
import { Link, useNavigate } from 'react-router'
import { Search } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { api } from '@/lib/api/client'
import { ApiFailure, unwrap } from '@/lib/api/errors'
import { buyerFeedHref, tenderDrawerHref } from '@/features/tenders/links'

const MIN_QUERY_LENGTH = 2
const DEBOUNCE_MS = 250

/** Пошук замовників і процедур; відкривається кнопкою або Ctrl/⌘ + K. */
export function GlobalSearch() {
  const [open, setOpen] = useState(false)

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        setOpen((value) => !value)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  return (
    <Dialog.Root open={open} onOpenChange={setOpen}>
      <Dialog.Trigger asChild>
        <Button
          variant="outline"
          aria-keyshortcuts="Control+K Meta+K"
          className="min-h-11"
        >
          <Search />
          <span className="hidden sm:inline">Пошук</span>
          <span className="sr-only sm:hidden">Пошук</span>
        </Button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/45" />
        <Dialog.Content className="fixed left-1/2 top-[8vh] z-50 flex max-h-[84vh] w-[min(640px,calc(100%-32px))] -translate-x-1/2 flex-col gap-4 overflow-hidden rounded-2xl bg-card p-5 shadow-xl">
          <Dialog.Title className="text-lg font-semibold">Пошук</Dialog.Title>
          <Dialog.Description className="text-sm text-muted-foreground">
            Введіть щонайменше два символи. Точний код процедури або ЄДРПОУ
            замовника знаходиться першим.
          </Dialog.Description>
          <SearchBody onNavigate={() => setOpen(false)} />
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

function SearchBody({ onNavigate }: { onNavigate: () => void }) {
  const navigate = useNavigate()
  const [text, setText] = useState('')
  const [query, setQuery] = useState('')

  useEffect(() => {
    const id = window.setTimeout(() => setQuery(text.trim()), DEBOUNCE_MS)
    return () => window.clearTimeout(id)
  }, [text])

  const enabled = query.length >= MIN_QUERY_LENGTH
  const search = useQuery({
    queryKey: ['search', query],
    enabled,
    queryFn: async () =>
      unwrap(
        await api.GET('/api/v1/search', { params: { query: { q: query } } }),
      ),
  })

  function go(path: string) {
    onNavigate()
    navigate(path)
  }

  const failure = search.error instanceof ApiFailure ? search.error : null
  const results = search.data?.data
  const empty =
    enabled &&
    search.isSuccess &&
    results !== undefined &&
    results.buyers.length === 0 &&
    results.tenders.length === 0

  return (
    <div className="flex min-h-0 flex-col gap-4 overflow-y-auto">
      <label className="flex flex-col gap-2 text-sm font-semibold">
        Запит
        <input
          type="search"
          className="field"
          maxLength={120}
          autoComplete="off"
          value={text}
          onChange={(event) => setText(event.target.value)}
        />
      </label>
      <div aria-live="polite" className="text-sm text-muted-foreground">
        {!enabled && 'Почніть вводити назву, код або ЄДРПОУ.'}
        {enabled && search.isPending && 'Шукаємо…'}
        {empty && 'Нічого не знайдено. Перевірте написання або спробуйте код.'}
        {failure?.status === 429 &&
          'Забагато запитів. Спробуйте трохи пізніше.'}
        {failure?.status === 401 &&
          'Увійдіть, щоб шукати закупівлі та замовників.'}
        {search.isError &&
          failure?.status !== 429 &&
          failure?.status !== 401 &&
          'Пошук тимчасово недоступний.'}
      </div>

      {results && results.buyers.length > 0 && (
        <section aria-labelledby="search-buyers" className="space-y-2">
          <h3
            id="search-buyers"
            className="text-xs font-semibold uppercase tracking-wide text-muted-foreground"
          >
            Замовники
          </h3>
          <ul className="space-y-1">
            {results.buyers.map((buyer) => (
              <li key={buyer.id}>
                <button
                  type="button"
                  className="flex min-h-11 w-full flex-col rounded-lg px-3 py-2 text-left hover:bg-muted"
                  onClick={() => go(buyerFeedHref(buyer.id))}
                >
                  <span className="font-semibold">
                    {buyer.name ?? 'Назва не вказана'}
                  </span>
                  <span className="font-mono text-xs text-muted-foreground">
                    {buyer.id}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}

      {results && results.tenders.length > 0 && (
        <section aria-labelledby="search-tenders" className="space-y-2">
          <h3
            id="search-tenders"
            className="text-xs font-semibold uppercase tracking-wide text-muted-foreground"
          >
            Процедури
          </h3>
          <ul className="space-y-1">
            {results.tenders.map((tender) => (
              <li key={tender.id}>
                <Link
                  to={tenderDrawerHref(tender.id)}
                  onClick={onNavigate}
                  className="flex min-h-11 flex-col rounded-lg px-3 py-2 hover:bg-muted"
                >
                  <span className="font-semibold">
                    {tender.title ?? `Закупівля ${tender.cpv ?? tender.code}`}
                  </span>
                  <span className="font-mono text-xs text-muted-foreground">
                    {tender.code} · {tender.buyer?.name ?? 'Замовник невідомий'}
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  )
}
