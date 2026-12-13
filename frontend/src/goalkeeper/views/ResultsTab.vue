<script setup lang="ts">
// The results of a session: saves and goals, where the shots went, each side compared, the timing of the
// interventions, the placement when a goal is marked, the distribution, and what to work on.
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import GoalMap from '../components/GoalMap.vue'
import PlacementMap from '../components/PlacementMap.vue'
import { api, type Document, type SessionInfo } from '../lib/api'
import { metres, number, percent, said, seconds } from '../lib/format'

const props = defineProps<{ session: string; info: SessionInfo }>()
const { t } = useI18n()
const doc = ref<Document | null>(null)
const error = ref('')
onMounted(async () => {
  try {
    doc.value = await api.results(props.session)
  } catch (e) {
    error.value = (e as Error).message
  }
})
const stats = computed(() => doc.value?.players[0]?.stats || null)
const to = (tab: string) => ({ name: 'goalkeeper-session', params: { id: props.session, tab } })
const SIDES = ['left', 'right'] as const
const KINDS = ['dive', 'block', 'jump', 'catch'] as const
// reaches read at the goalkeeper's own scale: a dive towards the camera looks longer than one away from it
const bodyReach = computed(() => {
  const d = stats.value?.dives
  return !!d && d.left.count + d.right.count > d.left.on_goal + d.right.on_goal
})
const work = computed(() => (doc.value?.advice || []).filter((a) => !a.good))
const strong = computed(() => (doc.value?.advice || []).filter((a) => a.good))
const anyMarked = computed(() => props.info.views.some((v) => v.marked))
</script>

<template>
  <div class="stack big">
    <p v-if="error" class="error-box">{{ error }}</p>
    <p v-else-if="!doc" class="muted">{{ t('football.loading') }}</p>
    <template v-if="doc && stats">
      <p v-if="stats.unknown" class="notice warn confirm">
        <span>{{ t('goalkeeper.results.toConfirm', stats.unknown) }}</span>
        <RouterLink class="btn sm primary" :to="to('video')">{{ t('goalkeeper.next.check') }} →</RouterLink>
      </p>

      <section class="tiles">
        <div class="panel tile">
          <b>{{ stats.shots }}</b>
          <small>{{ t('goalkeeper.stat.shots', stats.shots) }}</small>
        </div>
        <div class="panel tile good">
          <b>{{ stats.saves }}</b>
          <small>
            {{ t('goalkeeper.stat.saves', stats.saves) }}
            <template v-if="stats.saves">
              · {{ t('goalkeeper.results.handling', { caught: stats.caught, parried: stats.parried }) }}
            </template>
          </small>
        </div>
        <div class="panel tile bad">
          <b>{{ stats.goals }}</b>
          <small>{{ t('goalkeeper.stat.goals', stats.goals) }}</small>
        </div>
        <div class="panel tile">
          <b>{{ percent(stats.save_rate) }}</b>
          <small>{{ t('goalkeeper.stat.saveRate') }}</small>
        </div>
      </section>

      <section v-if="doc.advice.length" class="panel">
        <header>
          <div class="stack tight">
            <h2>{{ t('goalkeeper.results.advice') }}</h2>
            <small>{{ t('goalkeeper.results.adviceHelp') }}</small>
          </div>
        </header>
        <div class="advice">
          <article v-for="a in work" :key="a.id" class="work">
            <small class="theme">{{ t(`goalkeeper.theme.${a.theme}`) }}</small>
            <b>{{ said(a.finding) }}</b>
            <p>{{ said(a.advice) }}</p>
          </article>
          <article v-for="a in strong" :key="a.id" class="strength">
            <small class="theme">{{ t('goalkeeper.results.strength') }} · {{ t(`goalkeeper.theme.${a.theme}`) }}</small>
            <b>{{ said(a.finding) }}</b>
            <p>{{ said(a.advice) }}</p>
          </article>
        </div>
      </section>

      <div class="cards wide">
        <section class="panel">
          <header>
            <div class="stack tight">
              <h2>{{ t('goalkeeper.results.where') }}</h2>
              <small>{{ t(anyMarked ? 'goalkeeper.results.whereMarked' : 'goalkeeper.results.whereHelp') }}</small>
            </div>
          </header>
          <GoalMap :goal="doc.match.goal" :actions="doc.events" />
        </section>

        <section class="panel">
          <header>
            <h2>{{ t('goalkeeper.results.sides') }}</h2>
          </header>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th></th>
                  <th v-for="s in SIDES" :key="s" class="num">{{ t(`goalkeeper.results.your.${s}`) }}</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>{{ t('goalkeeper.stat.shots', 2) }}</td>
                  <td v-for="s in SIDES" :key="s" class="num">{{ stats.sides[s].shots }}</td>
                </tr>
                <tr>
                  <td>{{ t('goalkeeper.stat.saveRate') }}</td>
                  <td v-for="s in SIDES" :key="s" class="num">
                    {{ percent(stats.sides[s].save_rate) }}
                    <small>({{ stats.sides[s].saves }}/{{ stats.sides[s].saves + stats.sides[s].goals }})</small>
                  </td>
                </tr>
                <tr>
                  <td>{{ t('goalkeeper.results.dives') }}</td>
                  <td v-for="s in SIDES" :key="s" class="num">{{ stats.dives[s].count }}</td>
                </tr>
                <tr>
                  <td>{{ t('goalkeeper.results.reach') }}</td>
                  <td v-for="s in SIDES" :key="s" class="num">{{ metres(stats.dives[s].reach_m) }}</td>
                </tr>
                <tr>
                  <td>{{ t('goalkeeper.results.diveTime') }}</td>
                  <td v-for="s in SIDES" :key="s" class="num">{{ seconds(stats.dives[s].move_s) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <small v-if="bodyReach" class="muted">{{ t('goalkeeper.results.reachBody') }}</small>
          <div class="chips">
            <span v-for="k in KINDS.filter((x) => stats?.kinds[x])" :key="k" class="chip">
              <b>{{ stats.kinds[k] }}</b> {{ t(`goalkeeper.kinds.${k}`, stats.kinds[k]) }}
            </span>
            <span v-if="stats.dives.airborne" class="chip">
              <b>{{ stats.dives.airborne }}</b> {{ t('goalkeeper.results.airborne', stats.dives.airborne) }}
            </span>
          </div>
        </section>

        <section class="panel">
          <header>
            <div class="stack tight">
              <h2>{{ t('goalkeeper.results.timing') }}</h2>
              <small>{{ t('goalkeeper.results.timingHelp') }}</small>
            </div>
          </header>
          <dl class="figures">
            <div>
              <dt>{{ t('goalkeeper.results.set') }}</dt>
              <dd>
                {{ percent(stats.set.share) }}
                <small v-if="stats.set.known">({{ stats.set.set }}/{{ stats.set.known }})</small>
              </dd>
              <div class="progress thin"><div :style="{ width: `${(stats.set.share || 0) * 100}%` }"></div></div>
            </div>
            <div>
              <dt>{{ t('goalkeeper.results.reaction') }}</dt>
              <dd>
                {{ seconds(stats.reaction_s) }}
                <small v-if="stats.reactions">{{ t('goalkeeper.results.onShots', stats.reactions) }}</small>
              </dd>
              <small v-if="!stats.reactions">{{ t('goalkeeper.results.noReaction') }}</small>
            </div>
            <div>
              <dt>{{ t('goalkeeper.results.diveTime') }}</dt>
              <dd>{{ seconds(stats.dives.move_s) }}</dd>
            </div>
            <div>
              <dt>{{ t('goalkeeper.results.recovery') }}</dt>
              <dd>{{ seconds(stats.recovery_s) }}</dd>
            </div>
            <div>
              <dt>{{ t('goalkeeper.results.bestReach') }}</dt>
              <dd>{{ metres(stats.dives.best_reach_m) }}</dd>
            </div>
          </dl>
        </section>

        <section class="panel">
          <header>
            <div class="stack tight">
              <h2>{{ t('goalkeeper.results.placement') }}</h2>
              <small>{{ t('goalkeeper.results.placementHelp') }}</small>
            </div>
          </header>
          <template v-if="stats.position.known">
            <PlacementMap :goal="doc.match.goal" :actions="doc.events" />
            <dl class="figures">
              <div>
                <dt>{{ t('goalkeeper.results.depth') }}</dt>
                <dd>{{ metres(stats.position.depth_m) }}</dd>
              </div>
              <div>
                <dt>{{ t('goalkeeper.results.offLine') }}</dt>
                <dd>
                  {{ metres(stats.position.off_line_m, 2) }}
                  <small v-if="stats.position.angles">{{
                    t('goalkeeper.results.onShots', stats.position.angles)
                  }}</small>
                </dd>
                <small v-if="!stats.position.angles">{{ t('goalkeeper.results.noOrigin') }}</small>
              </div>
            </dl>
            <small v-if="stats.position.by_size" class="muted">{{ t('goalkeeper.results.bySize') }}</small>
          </template>
          <p v-else class="notice">
            {{ t('goalkeeper.results.noPlacement') }}
            <RouterLink :to="to('goal')">{{ t('goalkeeper.results.markGoal') }} →</RouterLink>
          </p>
        </section>

        <section class="panel">
          <header>
            <div class="stack tight">
              <h2>{{ t('goalkeeper.results.distribution') }}</h2>
              <small>{{ t('goalkeeper.results.distributionHelp', { limit: number(doc.match.goal.hold_s, 0) }) }}</small>
            </div>
          </header>
          <template v-if="stats.distribution.count">
            <div class="chips">
              <span class="chip"
                ><b>{{ stats.distribution.throws }}</b>
                {{ t('goalkeeper.results.throws', stats.distribution.throws) }}</span
              >
              <span class="chip"
                ><b>{{ stats.distribution.kicks }}</b>
                {{ t('goalkeeper.results.kicks', stats.distribution.kicks) }}</span
              >
            </div>
            <dl class="figures">
              <div>
                <dt>{{ t('goalkeeper.results.hold') }}</dt>
                <dd>{{ seconds(stats.distribution.hold_s) }}</dd>
              </div>
              <div>
                <dt>{{ t('goalkeeper.results.longestHold') }}</dt>
                <dd :class="{ over: stats.distribution.over_limit > 0 }">
                  {{ seconds(stats.distribution.longest_hold_s) }}
                </dd>
              </div>
              <div>
                <dt>{{ t('goalkeeper.results.toSides') }}</dt>
                <dd>
                  {{ stats.distribution.sides.left }} · {{ stats.distribution.sides.centre }} ·
                  {{ stats.distribution.sides.right }}
                </dd>
                <small>{{ t('goalkeeper.results.toSidesHelp') }}</small>
              </div>
            </dl>
          </template>
          <p v-else class="muted">{{ t('goalkeeper.results.noDistribution') }}</p>
        </section>
      </div>

      <section class="panel">
        <header>
          <div class="stack tight">
            <h2>{{ t('goalkeeper.results.export') }}</h2>
            <small>{{ t('goalkeeper.results.exportHelp') }}</small>
          </div>
          <a class="btn" :href="api.fileUrl(session, 'match.json')" download>match.json</a>
        </header>
        <small v-if="stats.replays">{{ t('goalkeeper.results.replays', stats.replays) }}</small>
      </section>
    </template>
  </div>
</template>

<style scoped>
.big {
  gap: 16px;
}
.tight {
  gap: 3px;
}
.confirm {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.tiles {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
}
.tile {
  gap: 2px;
  padding: 14px 16px;
}
.tile b {
  font-size: 34px;
  line-height: 1.1;
  font-variant-numeric: tabular-nums;
}
.tile.good b {
  color: var(--accent-2);
}
.tile.bad b {
  color: var(--danger);
}
.advice {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr));
}
.advice article {
  display: grid;
  gap: 6px;
  align-content: start;
  padding: 12px 14px;
  border: 1px solid var(--line);
  border-left: 3px solid var(--orange);
  border-radius: var(--radius);
}
.advice article.strength {
  border-left-color: var(--accent-2);
}
.advice .theme {
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-size: 11px;
}
.advice p {
  color: var(--muted);
  font-size: 14px;
  line-height: 1.45;
}
.chips {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}
.chip {
  padding: 4px 10px;
  border: 1px solid var(--line);
  border-radius: 99px;
  font-size: 13px;
  color: var(--muted);
}
.chip b {
  color: var(--text);
}
.figures {
  margin: 0;
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
}
.figures > div {
  display: grid;
  gap: 2px;
  align-content: start;
}
.figures dt {
  color: var(--muted);
  font-size: 13px;
}
.figures dd {
  margin: 0;
  font-size: 22px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}
.figures dd small {
  font-weight: 400;
}
.figures dd.over {
  color: var(--orange);
}
.notice a:not(.btn) {
  color: var(--accent);
  font-weight: 600;
}
td small {
  margin-left: 4px;
}
</style>
