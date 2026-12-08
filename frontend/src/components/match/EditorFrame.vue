<script setup lang="ts">
// The frame of a correction, the same for every sport: the fields (default slot; each one a `.field` with its
// label), other things to say about the line (`more`: "this is not a shot"), then save, cancel and, when the line
// was already corrected, taking the correction back. Saving computes nothing: the changes wait in the bar under
// the list.
import { useI18n } from 'vue-i18n'

// `canSave`: false while what is typed cannot be saved yet (a field is missing)
withDefaults(defineProps<{ title?: string; saving?: boolean; canSave?: boolean; undo?: boolean }>(), { canSave: true })
defineEmits<{ save: []; cancel: []; undo: [] }>()
const { t } = useI18n()
</script>

<template>
  <form class="editor-frame" @submit.prevent="$emit('save')">
    <div v-if="title" class="frame-title">{{ title }}</div>
    <slot />
    <div v-if="$slots.more" class="frame-more"><slot name="more" /></div>
    <div class="frame-foot">
      <button type="submit" class="btn primary sm" :disabled="saving || canSave === false">
        {{ t('review.save') }}
      </button>
      <button type="button" class="btn ghost sm" @click="$emit('cancel')">{{ t('review.cancel') }}</button>
      <button v-if="undo" type="button" class="btn ghost sm frame-undo" :disabled="saving" @click="$emit('undo')">
        ↺ {{ t('review.undo') }}
      </button>
    </div>
  </form>
</template>

<!-- not scoped: the fields come from the page that uses the frame -->
<style>
.editor-frame {
  display: grid;
  gap: 10px;
  min-width: 0;
}
.editor-frame .frame-title {
  font-weight: 700;
}
.editor-frame .field {
  display: grid;
  grid-template-columns: 92px minmax(0, 1fr);
  align-items: center;
  gap: 8px;
  font-size: 14px;
}
.editor-frame .field > span:first-child,
.editor-frame .field > label:first-child {
  color: var(--muted);
}
.editor-frame select,
.editor-frame input[type='text'],
.editor-frame input[type='number'] {
  width: 100%;
  min-height: 34px;
  padding: 0 8px;
  font: inherit;
  font-size: 14px;
  color: var(--text);
  background: var(--panel-2);
  border: 1px solid var(--line);
  border-radius: 8px;
}
.editor-frame .seg {
  justify-self: start;
  max-width: 100%;
  flex-wrap: wrap;
}
.editor-frame .frame-more {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.editor-frame .frame-foot {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  padding-top: 2px;
}
.editor-frame .frame-undo {
  margin-left: auto;
}
</style>
