<script setup lang="ts">
/**
 * The header's sport menu, inside the app: a button with the sport of the page, which opens the list
 * of every sport that can be analysed. One button whatever the number of sports, so the bar never
 * runs out of room.
 */
import { onBeforeUnmount, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute } from 'vue-router'
import SportIcon from './SportIcon.vue'
import { AVAILABLE, type SportId } from '../lib/sports'

const props = defineProps<{ sport: SportId | null }>()
const { t } = useI18n()
const route = useRoute()
const open = ref(false)
const root = ref<HTMLElement | null>(null)
const button = ref<HTMLButtonElement | null>(null)

function close(focus = false) {
  open.value = false
  if (focus) button.value?.focus()
}
function onDocPointer(e: PointerEvent) {
  if (root.value && !root.value.contains(e.target as Node)) close()
}
function onKey(e: KeyboardEvent) {
  if (e.key === 'Escape') close(true)
}
watch(open, (v) => {
  if (v) {
    document.addEventListener('pointerdown', onDocPointer)
    document.addEventListener('keydown', onKey)
  } else {
    document.removeEventListener('pointerdown', onDocPointer)
    document.removeEventListener('keydown', onKey)
  }
})
// a sport chosen: the page changes, the menu closes
watch(
  () => route.path,
  () => close(),
)
onBeforeUnmount(() => close())
</script>

<template>
  <div ref="root" class="sport-menu">
    <button
      ref="button"
      type="button"
      class="current"
      :class="{ open }"
      aria-haspopup="true"
      :aria-expanded="open"
      :title="t('nav.chooseSport')"
      @click="open = !open"
    >
      <SportIcon v-if="props.sport" :id="props.sport" :size="16" />
      <span class="label">{{ props.sport ? t(`sports.${props.sport}.name`) : t('nav.sports') }}</span>
      <svg class="chev" viewBox="0 0 12 12" width="10" height="10" aria-hidden="true">
        <path d="M2 4 L6 8 L10 4" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
      </svg>
    </button>
    <ul v-if="open" class="list" role="list">
      <li v-for="s in AVAILABLE" :key="s.id">
        <RouterLink
          :to="s.route"
          class="item"
          :class="{ on: props.sport === s.id }"
          :aria-current="props.sport === s.id ? 'page' : undefined"
        >
          <SportIcon :id="s.id" :size="20" />
          <span>{{ t(`sports.${s.id}.name`) }}</span>
        </RouterLink>
      </li>
    </ul>
  </div>
</template>

<style scoped>
.sport-menu {
  position: relative;
  flex: none;
}
.current {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font: inherit;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--accent-2);
  background: transparent;
  border: 1px solid rgba(92, 242, 166, 0.4);
  border-radius: 99px;
  padding: 3px 10px;
  cursor: pointer;
  white-space: nowrap;
}
.current:hover,
.current.open {
  background: rgba(92, 242, 166, 0.08);
}
.chev {
  transition: transform 0.15s;
}
.current.open .chev {
  transform: rotate(180deg);
}
.list {
  position: absolute;
  top: calc(100% + 8px);
  left: 0;
  z-index: 20;
  min-width: 210px;
  margin: 0;
  padding: 6px;
  list-style: none;
  background: #0d1a25;
  border: 1px solid var(--line);
  border-radius: 10px;
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
}
.item {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 10px;
  border-radius: 7px;
  color: var(--text);
  font-size: 14px;
  font-weight: 600;
}
.item:hover,
.item:focus-visible {
  background: rgba(255, 255, 255, 0.06);
}
.item.on {
  color: var(--accent-2);
  background: rgba(92, 242, 166, 0.08);
}
@media (max-width: 640px) {
  /* a phone: the icon and the arrow are enough */
  .current .label {
    display: none;
  }
}
</style>
