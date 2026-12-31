<script setup lang="ts">
// Shot analysis: where each player's shots bounced (measured landings only), by kind, with the place each was hit
// from; a click on a landing gives the shot's figures (speed, height over the net, direction, depth).
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import CourtPlan from '../components/CourtPlan.vue'
import { KINDS, clock, type Hand, type Hit, type Kind, type Match, type Settings } from '../lib/api'
import { personName, toHands, type FourHands, type HandSaid } from '../lib/four'

const props = defineProps<{ match: Match; settings: Settings | null }>()
const emit = defineEmits<{ correct: [changes: Partial<Settings>] }>()
const { t } = useI18n()
const who = ref<0 | 1>(0)
/** padel: one of the pair, or both */
const one = ref<number | null>(null)
const partners = computed(() =>
  (props.match.people ?? [])
    .map((person, p) => ({ ...person, p, name: personName(person, p) }))
    .filter((x) => x.side === who.value),
)
const hands4 = computed(() => toHands(props.settings))
function setHandOf(p: number, hand: string) {
  const said = hands4.value.map((pair) => [...pair]) as FourHands
  said[p >> 1][p % 2] = hand as HandSaid
  emit('correct', { player_hands: said, hands: {} })
}
function pick(side: 0 | 1) {
  who.value = side
  one.value = null
  picked.value = null
}
const kinds = ref<Set<Kind>>(new Set(KINDS))
const picked = ref<Hit | null>(null)
const COLOURS: Record<Kind, string> = {
  serve: '#dcff5a',
  return: '#ffb547',
  forehand: '#4fd8ff',
  backhand: '#b48cff',
  groundstroke: '#8fa3b8',
  volley: '#5cf2a6',
  smash: '#ff5a5f',
  lob: '#ffffff',
  drop: '#ff8ad8',
}
const hits = computed(() =>
  props.match.points
    .flatMap((p) => p.rallies.flatMap((r) => r.hits))
    .filter((h) => h.side === who.value && (one.value === null || h.player === one.value)),
)
const shown = computed(() =>
  hits.value.filter((h) => kinds.value.has(h.kind) && h.flight?.ok && h.flight.bounce && h.flight.bounce_seen),
)
const counts = computed(() => {
  const c: Partial<Record<Kind, number>> = {}
  for (const h of hits.value) c[h.kind] = (c[h.kind] || 0) + 1
  return c
})
function toggle(k: Kind) {
  const s = new Set(kinds.value)
  if (s.has(k)) s.delete(k)
  else s.add(k)
  kinds.value = s
}
const mix = computed(() => {
  const d = { cross: 0, middle: 0, line: 0, angle: 0 }
  const z = { short: 0, middle: 0, deep: 0 }
  for (const h of hits.value) {
    if (!kinds.value.has(h.kind)) continue
    if (h.direction) d[h.direction]++
    if (h.depth) z[h.depth]++
  }
  return { d, z, nd: Object.values(d).reduce((a, b) => a + b, 0), nz: Object.values(z).reduce((a, b) => a + b, 0) }
})
// the racket hand decides which side is a forehand: shown with where it comes from, and corrected here
const side = computed(() => (['A', 'B'] as const)[who.value])
const hand = computed(() => props.match.hands?.[side.value])
const chosen = computed(() => props.settings?.hands?.[side.value] || '')
const autoLabel = computed(() => {
  const read = hand.value?.read
  return read ? t('tennis.shots.handRead', { hand: t(`tennis.setup.${read}`) }) : t('tennis.shots.handUnread')
})
const doubt = computed(() => {
  const h = hand.value
  return !!h && h.how === 'given' && !!h.read && h.read !== h.hand
})
function setHand(v: string) {
  const hands = { ...(props.settings?.hands || {}) }
  if (v) hands[side.value] = v as Hand
  else delete hands[side.value]
  emit('correct', { hands })
}
const share = (v: number, n: number) => (n ? `${Math.round((100 * v) / n)} %` : '–')
</script>

<template>
  <div class="grid">
    <section class="panel">
      <div class="row">
        <button v-for="s in [0, 1] as const" :key="s" class="btn sm" :class="{ active: who === s }" @click="pick(s)">
          {{ match.names[s] }}
        </button>
      </div>
      <template v-if="partners.length">
        <div class="row">
          <button class="btn sm" :class="{ active: one === null }" @click="one = null">
            {{ t('tennis.padel.both') }}
          </button>
          <button v-for="x in partners" :key="x.p" class="btn sm" :class="{ active: one === x.p }" @click="one = x.p">
            {{ x.name }}
          </button>
        </div>
        <div class="two">
          <label v-for="x in partners" :key="x.p" class="field">
            {{ t('tennis.padel.handOf', { name: x.name }) }}
            <select
              :value="hands4[x.p >> 1][x.p % 2]"
              @change="setHandOf(x.p, ($event.target as HTMLSelectElement).value)"
            >
              <option value="">{{ t('tennis.padel.handUnsaid') }}</option>
              <option value="right">{{ t('tennis.setup.right') }}</option>
              <option value="left">{{ t('tennis.setup.left') }}</option>
            </select>
          </label>
        </div>
        <small>{{ t('tennis.padel.handHelp') }}</small>
      </template>
      <div v-else-if="hand" class="stack tight">
        <label class="row hand">
          {{ t('tennis.shots.hand') }}
          <select :value="chosen" @change="setHand(($event.target as HTMLSelectElement).value)">
            <option value="">{{ autoLabel }}</option>
            <option value="right">{{ t('tennis.setup.right') }}</option>
            <option value="left">{{ t('tennis.setup.left') }}</option>
          </select>
        </label>
        <small v-if="doubt" class="notice">{{ t('tennis.shots.handDoubt') }}</small>
        <small v-else-if="hand.how === 'default'">{{ t('tennis.shots.handDefault') }}</small>
      </div>
      <div class="row">
        <button
          v-for="k in KINDS"
          :key="k"
          class="chip"
          :class="{ off: !kinds.has(k) }"
          :style="{ borderColor: COLOURS[k] }"
          @click="toggle(k)"
        >
          <i :style="{ background: COLOURS[k] }"></i>{{ t(`tennis.kinds.${k}`) }} ({{ counts[k] || 0 }})
        </button>
      </div>
      <CourtPlan :back="5">
        <template #default="{ x, y }">
          <g v-for="(h, i) in shown" :key="i" class="shot" @click="picked = h">
            <line
              :x1="x(h.pos[0])"
              :y1="y(h.pos[1])"
              :x2="x(h.flight!.bounce![0])"
              :y2="y(h.flight!.bounce![1])"
              :stroke="COLOURS[h.kind]"
              stroke-opacity="0.25"
              stroke-width="0.06"
            />
            <circle
              :cx="x(h.flight!.bounce![0])"
              :cy="y(h.flight!.bounce![1])"
              r="0.28"
              :fill="COLOURS[h.kind]"
              :class="{ sel: picked === h }"
            />
          </g>
        </template>
      </CourtPlan>
      <small>{{ t('tennis.shots.help', { n: shown.length }) }}</small>
    </section>
    <section class="panel">
      <h2>{{ t('tennis.shots.mix') }}</h2>
      <table>
        <tbody>
          <tr v-for="(v, k) in mix.d" :key="k">
            <td>{{ t(`tennis.direction.${k}`) }}</td>
            <td class="num">{{ share(v, mix.nd) }}</td>
          </tr>
          <tr v-for="(v, k) in mix.z" :key="k">
            <td>{{ t(`tennis.depth.${k}`) }}</td>
            <td class="num">{{ share(v, mix.nz) }}</td>
          </tr>
        </tbody>
      </table>
      <div v-if="picked" class="picked">
        <h3>{{ t(`tennis.kinds.${picked.kind}`) }} · {{ clock(picked.t) }}</h3>
        <ul>
          <li v-if="picked.flight">{{ t('tennis.shots.speed') }} : {{ Math.round(picked.flight.speed_kmh) }} km/h</li>
          <li v-if="picked.flight?.net_clearance_m != null">
            {{ t('tennis.shots.clearance') }} : {{ picked.flight.net_clearance_m.toFixed(2) }} m
          </li>
          <li v-if="picked.flight">{{ t('tennis.shots.contact') }} : {{ picked.flight.contact_z.toFixed(2) }} m</li>
          <li v-if="picked.direction">{{ t(`tennis.direction.${picked.direction}`) }}</li>
          <li v-if="picked.depth">{{ t(`tennis.depth.${picked.depth}`) }}</li>
          <li v-if="picked.stroke">{{ t(`tennis.kinds.${picked.stroke}`) }}</li>
          <li v-if="picked.two_handed">{{ t('tennis.shots.twoHanded') }}</li>
        </ul>
      </div>
      <small v-else>{{ t('tennis.shots.pick') }}</small>
    </section>
  </div>
</template>

<style scoped>
.grid {
  display: grid;
  gap: 16px;
  grid-template-columns: minmax(0, 2fr) minmax(260px, 1fr);
  align-items: start;
}
@media (max-width: 900px) {
  .grid {
    grid-template-columns: 1fr;
  }
}
.hand select {
  width: auto;
}
.chip {
  display: inline-flex;
  gap: 6px;
  align-items: center;
  border: 1px solid;
  border-radius: 12px;
  padding: 2px 8px;
  background: transparent;
  color: var(--text);
  font: inherit;
  font-size: 12px;
  cursor: pointer;
}
.chip i {
  width: 8px;
  height: 8px;
  border-radius: 50%;
}
.chip.off {
  opacity: 0.35;
}
.shot {
  cursor: pointer;
}
.shot circle.sel {
  stroke: #fff;
  stroke-width: 0.12;
}
.picked ul {
  margin: 0;
  padding-left: 18px;
}
</style>
