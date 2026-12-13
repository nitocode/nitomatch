<script setup lang="ts">
// The goal seen from behind the goalkeeper, in three columns by three rows: how many shots each part took, saved
// or let in. The goalkeeper's left is on the left.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Action, Goal, Height, Side } from '../lib/api'

const props = defineProps<{ goal: Goal; actions: Action[] }>()
const { t } = useI18n()
const COLUMNS: Side[] = ['left', 'centre', 'right']
const ROWS: Height[] = ['high', 'mid', 'low']

const cells = computed(() => {
  const found: Record<string, { saves: number; goals: number; unknown: number }> = {}
  for (const row of ROWS) for (const column of COLUMNS) found[`${row}-${column}`] = { saves: 0, goals: 0, unknown: 0 }
  for (const a of props.actions) {
    if (a.ignored || a.replay_of || a.kind === 'distribution' || a.outcome === 'off_target') continue
    const column = a.zone?.column || a.side
    const row = a.zone?.row || a.height
    if (!column || !row) continue
    const cell = found[`${row}-${column}`]
    if (a.outcome === 'save') cell.saves += 1
    else if (a.outcome === 'goal') cell.goals += 1
    else cell.unknown += 1
  }
  return found
})
const most = computed(() => Math.max(1, ...Object.values(cells.value).map((c) => c.saves + c.goals + c.unknown)))
const W = 360
const height = computed(() => Math.round((W * props.goal.height_m) / props.goal.width_m))
const tint = (cell: { saves: number; goals: number; unknown: number }) => {
  const total = cell.saves + cell.goals + cell.unknown
  if (!total) return 'transparent'
  const strength = 0.1 + 0.3 * (total / most.value)
  return cell.goals > cell.saves ? `rgba(255, 90, 95, ${strength})` : `rgba(92, 242, 166, ${strength})`
}
</script>

<template>
  <div class="goal-map">
    <div class="frame" :style="{ aspectRatio: `${W} / ${height}` }">
      <template v-for="row in ROWS" :key="row">
        <div
          v-for="column in COLUMNS"
          :key="row + column"
          class="cell"
          :style="{ background: tint(cells[`${row}-${column}`]) }"
        >
          <span v-if="cells[`${row}-${column}`].saves" class="saves" :title="t('goalkeeper.stat.saves', 2)">
            {{ cells[`${row}-${column}`].saves }}
          </span>
          <span v-if="cells[`${row}-${column}`].goals" class="goals" :title="t('goalkeeper.stat.goals', 2)">
            {{ cells[`${row}-${column}`].goals }}
          </span>
          <span v-if="cells[`${row}-${column}`].unknown" class="unknown" :title="t('goalkeeper.stat.toConfirm')">
            {{ cells[`${row}-${column}`].unknown }}
          </span>
        </div>
      </template>
    </div>
    <div class="sides">
      <small>{{ t('goalkeeper.results.yourLeft') }}</small>
      <small>{{ t('goalkeeper.results.yourRight') }}</small>
    </div>
    <div class="legend">
      <span><i class="saves"></i>{{ t('goalkeeper.stat.saves', 2) }}</span>
      <span><i class="goals"></i>{{ t('goalkeeper.stat.goals', 2) }}</span>
      <span><i class="unknown"></i>{{ t('goalkeeper.stat.toConfirm') }}</span>
    </div>
  </div>
</template>

<style scoped>
.goal-map {
  display: grid;
  gap: 6px;
  max-width: 460px;
}
.frame {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  grid-template-rows: repeat(3, 1fr);
  border: 4px solid #fff;
  border-bottom: 2px solid rgba(255, 255, 255, 0.35);
  border-radius: 3px 3px 0 0;
}
.cell {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  border: 1px dashed rgba(255, 255, 255, 0.14);
  font-weight: 700;
  font-size: 18px;
  font-variant-numeric: tabular-nums;
}
.saves {
  color: var(--accent-2);
}
.goals {
  color: var(--danger);
}
.unknown {
  color: var(--orange);
  font-size: 14px;
}
.sides {
  display: flex;
  justify-content: space-between;
}
.legend {
  display: flex;
  gap: 14px;
  flex-wrap: wrap;
  font-size: 13px;
  color: var(--muted);
}
.legend i {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  margin-right: 5px;
}
.legend i.saves {
  background: var(--accent-2);
}
.legend i.goals {
  background: var(--danger);
}
.legend i.unknown {
  background: var(--orange);
}
</style>
