<script setup lang="ts">
// One line of the list beside the video, the same for every sport: its time, a colour (the team), what happened.
// Click it: the video goes there. With `editable`, a pencil opens under the line what the `editor` slot holds;
// the pencil stays where it is when it does. `after`: another button at the end of the line.
import type { ReviewMark } from '../../lib/review'

defineProps<{
  time: string
  colour?: string
  icon?: string
  /** the video is there */
  now?: boolean
  strong?: boolean
  editable?: boolean
  open?: boolean
  mark?: ReviewMark | null
  markTitle?: string
  editLabel?: string
}>()
defineEmits<{ go: []; edit: [] }>()
const SIGN: Record<ReviewMark, string> = { reviewed: '✓', pending: '●', failed: '!' }
</script>

<template>
  <li class="review-row" :class="{ now, strong, open }">
    <div class="line">
      <button type="button" class="go" @click="$emit('go')">
        <span class="time">{{ time }}</span>
        <i class="dot" :style="{ background: colour }"></i>
        <span v-if="icon" class="icon" aria-hidden="true">{{ icon }}</span>
        <span class="what"><slot /></span>
        <span v-if="mark" class="mark" :class="mark" :title="markTitle" :aria-label="markTitle">{{ SIGN[mark] }}</span>
        <span v-if="!editable" class="play" aria-hidden="true">▶</span>
      </button>
      <slot name="after" />
      <button
        v-if="editable"
        type="button"
        class="edit"
        :class="{ on: open }"
        :title="editLabel"
        :aria-label="editLabel"
        :aria-expanded="open"
        @click="$emit('edit')"
      >
        ✎
      </button>
    </div>
    <div v-if="open" class="editor"><slot name="editor" /></div>
  </li>
</template>

<style scoped>
.review-row {
  list-style: none;
  min-width: 0;
}
.line {
  display: flex;
  align-items: stretch;
  gap: 2px;
  border-radius: var(--radius);
}
.go {
  flex: 1;
  min-width: 0;
  display: flex;
  align-items: center;
  gap: 10px;
  font: inherit;
  font-weight: 500;
  color: var(--text);
  background: transparent;
  border: 0;
  border-radius: var(--radius);
  padding: 6px 8px;
  min-height: 34px;
  cursor: pointer;
}
.go:hover {
  background: rgba(79, 216, 255, 0.06);
}
.time {
  font-variant-numeric: tabular-nums;
  color: var(--muted);
  width: 40px;
  flex: none;
  text-align: left;
}
.dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  flex: none;
  background: var(--dim);
}
.icon {
  width: 18px;
  text-align: center;
  flex: none;
}
.what {
  flex: 1;
  text-align: left;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.strong .what {
  font-weight: 700;
}
.play {
  color: var(--accent);
  font-size: 11px;
  opacity: 0;
}
.go:hover .play {
  opacity: 1;
}
.mark {
  flex: none;
  width: 18px;
  height: 18px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  font-size: 11px;
  font-weight: 700;
}
.mark.reviewed {
  color: var(--accent-2);
  background: rgba(57, 229, 140, 0.14);
}
.mark.pending {
  color: var(--orange);
  background: rgba(255, 176, 32, 0.16);
  font-size: 8px;
}
.mark.failed {
  color: var(--danger);
  background: rgba(255, 92, 92, 0.16);
}
.edit {
  flex: none;
  width: 34px;
  border: 0;
  border-radius: var(--radius);
  background: transparent;
  color: var(--muted);
  font-size: 15px;
  cursor: pointer;
}
.edit:hover,
.edit.on {
  color: var(--accent);
  background: rgba(79, 216, 255, 0.1);
}
.now .line {
  background: var(--panel-2);
  box-shadow: inset 2px 0 0 var(--accent);
}
.open .line {
  background: var(--panel-2);
}
.editor {
  margin: 2px 0 8px;
  padding: 10px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  background: var(--bg-2);
}
</style>
