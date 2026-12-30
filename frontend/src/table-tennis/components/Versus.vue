<script setup lang="ts">
// The two players on the same measure, line by line: the name of the measure between the two figures, and under them a
// bar for each, from the middle out (their length on `most`, the same for both). Reads as a table without the bars.
export interface Line {
  label: string
  hint?: string
  /** what the bars are drawn from; null: not measured */
  a: number | null
  b: number | null
  textA: string
  textB: string
  /** out of how many, in small */
  ofA?: string
  ofB?: string
  most?: number
}
defineProps<{ lines: Line[]; names: [string, string] }>()
const width = (v: number | null, most?: number) => `${Math.min(100, Math.max(0, ((v ?? 0) / (most || 1)) * 100))}%`
</script>

<template>
  <div class="versus" role="table">
    <div class="line head" role="row">
      <span role="columnheader" class="named"><i class="key s0"></i>{{ names[0] }}</span>
      <span role="columnheader" class="named b">{{ names[1] }}<i class="key s1"></i></span>
    </div>
    <div v-for="l in lines" :key="l.label" class="line" role="row">
      <span role="cell" class="fig"
        ><b>{{ l.textA }}</b> <small v-if="l.ofA">{{ l.ofA }}</small></span
      >
      <span role="rowheader" class="label"
        >{{ l.label }}<small v-if="l.hint">{{ l.hint }}</small></span
      >
      <span role="cell" class="fig b"
        ><small v-if="l.ofB">{{ l.ofB }}</small> <b>{{ l.textB }}</b></span
      >
      <span class="bars" aria-hidden="true">
        <span class="half a"><i :style="{ width: width(l.a, l.most) }"></i></span>
        <span class="half b"><i :style="{ width: width(l.b, l.most) }"></i></span>
      </span>
    </div>
  </div>
</template>

<style scoped>
.versus {
  display: grid;
  gap: 12px;
}
/* The figures keep the room they need: on a phone the name of the measure wraps, and never runs over them. */
.line {
  display: grid;
  grid-template-columns: minmax(max-content, 1fr) auto minmax(max-content, 1fr);
  align-items: baseline;
  gap: 4px 10px;
}
.head {
  grid-template-columns: 1fr 1fr;
  color: var(--muted);
  font-size: 13px;
  font-weight: 600;
}
.b {
  justify-self: end;
}
.fig {
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.fig b {
  font-size: 16px;
}
.fig small {
  font-size: 12px;
}
.label {
  text-align: center;
  text-wrap: balance;
  font-size: 14px;
}
.label small {
  display: block;
  font-size: 12px;
}
.bars {
  grid-column: 1 / -1;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 2px;
}
.half {
  height: 8px;
  background: rgba(34, 56, 76, 0.45);
}
.half.a {
  border-radius: 4px 0 0 4px;
}
.half.b {
  border-radius: 0 4px 4px 0;
  width: 100%;
}
.half i {
  display: block;
  height: 100%;
  transition: width 0.4s;
}
.half.a i {
  margin-left: auto;
  background: var(--fill-0);
  border-radius: 4px 0 0 4px;
}
.half.b i {
  background: var(--fill-1);
  border-radius: 0 4px 4px 0;
}
</style>
