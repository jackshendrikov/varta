import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { clearAllDrafts, discardDraft, draftKey, dropDraftsOfOthers, hasUnsavedDrafts, useDraft } from './draft-store'

afterEach(() => clearAllDrafts())

describe('сховище чернеток', () => {
  it('зберігає чернетку між перемонтуваннями компонента', () => {
    const key = draftKey('user-a', 'review', 'case-1')
    const first = renderHook(() => useDraft<string>(key))
    act(() => first.result.current.setDraft('незбережений текст'))
    first.unmount()

    const second = renderHook(() => useDraft<string>(key))
    expect(second.result.current.draft).toBe('незбережений текст')
  })

  it('не віддає чернетку одного користувача під ключем іншого', () => {
    const own = renderHook(() => useDraft<string>(draftKey('user-a', 'note', 'case-1')))
    act(() => own.result.current.setDraft('приватно'))

    const other = renderHook(() => useDraft<string>(draftKey('user-b', 'note', 'case-1')))
    expect(other.result.current.draft).toBeUndefined()
  })

  it('після входу іншого користувача видаляє чужі чернетки', () => {
    const own = renderHook(() => useDraft<string>(draftKey('user-a', 'note', 'case-1')))
    act(() => own.result.current.setDraft('приватно'))

    act(() => dropDraftsOfOthers('user-b'))
    expect(own.result.current.draft).toBeUndefined()
  })

  it('залишає чернетки поточного користувача при dropDraftsOfOthers', () => {
    const own = renderHook(() => useDraft<string>(draftKey('user-a', 'note', 'case-1')))
    act(() => own.result.current.setDraft('моє'))

    act(() => dropDraftsOfOthers('user-a'))
    expect(own.result.current.draft).toBe('моє')
  })

  it('clearAllDrafts і discardDraft очищують форму без участі компонента', () => {
    const key = draftKey('user-a', 'review', 'case-1')
    const hook = renderHook(() => useDraft<string>(key))
    act(() => hook.result.current.setDraft('текст'))
    act(() => discardDraft(key))
    expect(hook.result.current.draft).toBeUndefined()

    act(() => hook.result.current.setDraft('знову'))
    act(() => clearAllDrafts())
    expect(hook.result.current.draft).toBeUndefined()
  })
})

describe('попередження про закриття сторінки', () => {
  function unload(): boolean {
    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    return event.defaultPrevented
  }

  it('діє й без змонтованої форми, поки є незбережена чернетка', () => {
    const key = draftKey('user-a', 'note', 'case-1')
    const hook = renderHook(() => useDraft<string>(key))
    act(() => hook.result.current.setDraft('незбережене'))
    hook.unmount()

    expect(hasUnsavedDrafts()).toBe(true)
    expect(unload()).toBe(true)
  })

  it('не втручається, коли чернетка збігається з сервером або чернеток немає', () => {
    expect(unload()).toBe(false)
    const hook = renderHook(() => useDraft<string>(draftKey('user-a', 'note', 'case-1')))
    act(() => hook.result.current.setDraft('те саме, що на сервері', false))

    expect(hasUnsavedDrafts()).toBe(false)
    expect(unload()).toBe(false)
  })
})
