<script setup lang="ts">
import type { SportId } from '../lib/sports'

defineProps<{ id: SportId; size?: number }>()
</script>

<template>
  <svg
    :width="size ?? 40"
    :height="size ?? 40"
    viewBox="0 0 48 48"
    fill="none"
    stroke="currentColor"
    stroke-width="2.4"
    stroke-linecap="round"
    stroke-linejoin="round"
    aria-hidden="true"
  >
    <template v-if="id === 'badminton'">
      <path d="M17 30 L10 8 M24 30 V6 M31 30 L38 8 M14 19 Q24 15 34 19 M12 12 Q24 7 36 12" />
      <path d="M16 30 H32 V33 A8 8 0 0 1 16 33 Z" fill="currentColor" fill-opacity="0.25" />
    </template>
    <template v-else-if="id === 'football'">
      <circle cx="24" cy="24" r="16" />
      <path d="M24 15 L32 21 L29 30 H19 L16 21 Z" fill="currentColor" fill-opacity="0.25" />
      <path d="M24 15 V8 M32 21 L39 18 M29 30 L33 37 M19 30 L15 37 M16 21 L9 18" />
    </template>
    <template v-else-if="id === 'goalkeeper'">
      <path d="M6 40 V10 H42 V40" />
      <path d="M6 18 H42 M6 26 H42 M15 10 V26 M24 10 V26 M33 10 V26" stroke-width="1" opacity="0.45" />
      <circle cx="22" cy="24" r="3" />
      <path d="M22 27 V34 M22 34 L18 41 M22 34 L27 40 M22 29 L15 25 M22 29 L30 22" />
      <circle cx="33" cy="19" r="2.6" fill="currentColor" fill-opacity="0.25" />
    </template>
    <template v-else-if="id === 'tennis'">
      <circle cx="24" cy="24" r="16" />
      <path d="M11 13 Q20 24 11 35 M37 13 Q28 24 37 35" />
    </template>
    <template v-else-if="id === 'padel'">
      <path d="M24 5 C33 5 37 11 37 18 C37 26 31 31 27 33 L26 42 H22 L21 33 C17 31 11 26 11 18 C11 11 15 5 24 5 Z" />
      <circle cx="20" cy="15" r="1.4" fill="currentColor" stroke="none" />
      <circle cx="28" cy="15" r="1.4" fill="currentColor" stroke="none" />
      <circle cx="24" cy="21" r="1.4" fill="currentColor" stroke="none" />
      <circle cx="20" cy="26" r="1.4" fill="currentColor" stroke="none" />
      <circle cx="28" cy="26" r="1.4" fill="currentColor" stroke="none" />
    </template>
    <template v-else-if="id === 'squash'">
      <ellipse cx="19" cy="15" rx="9" ry="11" transform="rotate(-30 19 15)" />
      <path d="M24 24 L36 42" />
      <circle cx="37" cy="12" r="3.5" fill="currentColor" fill-opacity="0.25" />
    </template>
    <template v-else-if="id === 'table_tennis'">
      <circle cx="20" cy="20" r="12" />
      <path d="M28 29 L36 38" stroke-width="5" />
      <circle cx="38" cy="12" r="3.5" fill="currentColor" fill-opacity="0.25" />
    </template>
    <template v-else>
      <circle cx="24" cy="24" r="16" />
      <path d="M24 8 Q18 22 24 24 Q34 28 38 33 M24 24 Q14 28 10 33 M24 24 Q30 14 39 18" />
    </template>
  </svg>
</template>
