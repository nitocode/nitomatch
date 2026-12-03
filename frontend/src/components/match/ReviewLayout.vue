<script setup lang="ts">
// A video with its list beside it, the same for every sport (the actions of a football match, the rallies of a
// badminton one). A wide screen: the list is a column on the right that goes from where it starts in the window
// (under what the page has above the video, then under the top bar once that has scrolled away) down to the
// bottom of the window, so the video and the list are in sight together and one goes from a line to the next
// without scrolling. A phone: the list is under the video. `below` goes under the video in both cases.
import { computed, onMounted, onUnmounted, ref } from 'vue'

const props = defineProps<{ /** is there a list to show beside the video? */ side: boolean }>()

/** px: the top bar of the app stays on top of the page */
const BAR = 60
const screen = window.matchMedia('(min-width: 1000px)')
const wide = ref(screen.matches)
const sideways = computed(() => wide.value && props.side)
const layout = ref<HTMLElement | null>(null)
const top = ref(BAR)
const onScreen = (e: MediaQueryListEvent) => {
  wide.value = e.matches
}
// looked at again on each scroll and four times a second: what is above the video changes height without a
// scroll (the head of the match loads, a notice shows)
const place = () => {
  if (layout.value) top.value = Math.max(BAR, Math.round(layout.value.getBoundingClientRect().top))
}
let ticking = 0
onMounted(() => {
  screen.addEventListener('change', onScreen)
  window.addEventListener('scroll', place, { passive: true })
  window.addEventListener('resize', place)
  ticking = window.setInterval(place, 250)
  place()
})
onUnmounted(() => {
  screen.removeEventListener('change', onScreen)
  window.removeEventListener('scroll', place)
  window.removeEventListener('resize', place)
  clearInterval(ticking)
})
defineExpose({ sideways, bar: BAR })
</script>

<template>
  <div ref="layout" class="review" :class="{ sideways }" :style="{ '--top': top + 'px', '--bar': BAR + 'px' }">
    <div class="main"><slot :sideways="sideways" /></div>
    <section v-if="side" class="panel side"><slot name="side" :sideways="sideways" /></section>
    <div v-if="$slots.below" class="below"><slot name="below" :sideways="sideways" /></div>
  </div>
</template>

<style scoped>
.review,
.main,
.below {
  display: grid;
  gap: 16px;
  min-width: 0;
}
.side {
  display: grid;
  gap: 10px;
  min-width: 0;
  align-content: start;
}
.review.sideways {
  grid-template-columns: minmax(0, 1fr) clamp(320px, 27vw, 400px);
  grid-template-areas:
    'main side'
    'below side';
  align-items: start;
}
.review.sideways .main {
  grid-area: main;
}
.review.sideways .below {
  grid-area: below;
}
.review.sideways .side {
  grid-area: side;
  position: sticky;
  top: var(--bar);
  height: calc(100vh - var(--top) - 16px);
  min-height: 300px;
  /* its head, the list that takes what is left, what is pending at the bottom */
  grid-template-rows: auto minmax(0, 1fr) auto;
  align-content: stretch;
}
</style>
