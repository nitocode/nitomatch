/**
 * The width of an element in CSS pixels, kept up to date: charts draw at their real width, so their text keeps
 * its size on a phone instead of shrinking with the drawing.
 */
import { onMounted, onUnmounted, ref, type Ref } from 'vue'

export function useWidth(
  element: Ref<HTMLElement | null | undefined>,
  { min = 300, max = 760, fallback = 640 }: { min?: number; max?: number; fallback?: number } = {},
): Ref<number> {
  const width = ref(fallback)
  let observer: ResizeObserver | null = null
  onMounted(() => {
    observer = new ResizeObserver(([entry]) => {
      width.value = Math.round(Math.min(max, Math.max(min, entry.contentRect.width)))
    })
    if (element.value) observer.observe(element.value)
  })
  onUnmounted(() => observer?.disconnect())
  return width
}
