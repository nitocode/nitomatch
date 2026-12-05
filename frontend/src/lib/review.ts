/**
 * What the screens where a match is watched and corrected share, whatever the sport: how a computing time is
 * said, and the line of the list that follows the video.
 */
import { nextTick, watch, type Ref } from 'vue'

/** "5 s", "3 min": about how long a computation takes, as said next to its button */
export function about(seconds: number): string {
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s`
  return `${Math.round(seconds / 60)} min`
}

/**
 * Keeps line `current` of a list in sight while the video plays, unless the list is being browsed (the pointer
 * on it) or one of its lines is being edited.
 */
export function followLine(list: Ref<HTMLElement | null>, current: Ref<number>, busy?: () => boolean): void {
  watch(current, async (k) => {
    await nextTick()
    const view = list.value
    const row = view?.children[k] as HTMLElement | undefined
    if (!view || !row || view.matches(':hover') || busy?.()) return
    const top = row.getBoundingClientRect().top - view.getBoundingClientRect().top + view.scrollTop
    if (top < view.scrollTop || top + row.offsetHeight > view.scrollTop + view.clientHeight) {
      view.scrollTop = Math.max(0, top - view.clientHeight / 3)
    }
  })
}

/** what a line of the list says about the owner's corrections */
export type ReviewMark = 'reviewed' | 'pending' | 'failed'
