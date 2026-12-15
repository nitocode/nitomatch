/**
 * The results of the match on screen (its match.json), read once by the match page and shared by its tabs: the
 * tab that corrects a rally puts the new results here, and the others show them without asking again.
 */
import { inject, provide, ref, type InjectionKey, type Ref } from 'vue'
import { api, type Results } from './api'

export interface ResultsStore {
  doc: Ref<Results | null>
  /** why there are no results (not analysed yet, or the server's reason) */
  error: Ref<string>
  loading: Ref<boolean>
  /** asks the server again */
  load: () => Promise<void>
  /** results the server just gave (after a correction) */
  set: (doc: Results | null) => void
}

const KEY: InjectionKey<ResultsStore> = Symbol('volleyball-results')

export function provideResults(match: () => string): ResultsStore {
  const doc = ref<Results | null>(null)
  const error = ref('')
  const loading = ref(false)
  let asked = 0
  const store: ResultsStore = {
    doc,
    error,
    loading,
    async load() {
      const mine = ++asked
      const id = match()
      loading.value = true
      try {
        const found = await api.results(id)
        if (mine !== asked) return
        doc.value = found
        error.value = ''
      } catch (e) {
        if (mine !== asked) return
        doc.value = null
        error.value = (e as Error).message
      } finally {
        if (mine === asked) loading.value = false
      }
    },
    set(found) {
      asked++
      doc.value = found
      error.value = ''
      loading.value = false
    },
  }
  provide(KEY, store)
  return store
}

export function useResults(): ResultsStore {
  const store = inject(KEY)
  if (!store) throw new Error('the results are given by the match page')
  return store
}
