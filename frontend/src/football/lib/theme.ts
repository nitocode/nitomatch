/**
 * Colours of the football charts, by role. Charts read them from here, not from CSS variables, so that an
 * exported image carries real colours. NitoMatch has one look (dark), the one of styles.css.
 */
import { ref } from 'vue'

export interface Theme {
  mode: 'light' | 'dark'
  surface: string
  page: string
  ink: string
  ink2: string
  muted: string
  grid: string
  axis: string
  border: string
  /** teams A, B, then a third for comparisons */
  series: string[]
  /** magnitude: from little to a lot */
  ramp: string[]
  /** ordinal: walk -> sprint */
  zones: string[]
}

const CYAN = [
  '#0f2a3a',
  '#12384d',
  '#154862',
  '#185a79',
  '#1b6c91',
  '#1f80aa',
  '#2495c3',
  '#2aaadb',
  '#38bdee',
  '#4fd8ff',
  '#7be2ff',
  '#a6ecff',
  '#d0f5ff',
]

/** NitoMatch's look: the panel colour as the surface, its accent and orange for the two teams. */
export const DARK: Theme = {
  mode: 'dark',
  surface: '#0e1822',
  page: '#0a121a',
  ink: '#e8eef4',
  ink2: '#8ea3b7',
  muted: '#5b7085',
  grid: '#1b2e40',
  axis: '#22384c',
  border: '#22384c',
  series: ['#4fd8ff', '#ffb547', '#5cf2a6'],
  ramp: CYAN,
  zones: ['#1b6c91', '#2aaadb', '#7be2ff', '#d0f5ff'],
}

/** For what is sent out of the app (the player card): always light, it reads the same wherever it lands. */
export const LIGHT: Theme = {
  mode: 'light',
  surface: '#fcfcfb',
  page: '#f4f4f1',
  ink: '#0b0b0b',
  ink2: '#52514e',
  muted: '#898781',
  grid: '#e1e0d9',
  axis: '#c3c2b7',
  border: 'rgba(11,11,11,0.10)',
  series: ['#2a78d6', '#eb6834', '#1baf7a'],
  ramp: [
    '#cde2fb',
    '#b7d3f6',
    '#9ec5f4',
    '#86b6ef',
    '#6da7ec',
    '#5598e7',
    '#3987e5',
    '#2a78d6',
    '#256abf',
    '#1c5cab',
    '#184f95',
    '#104281',
    '#0d366b',
  ],
  zones: ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b'],
}

export const theme = ref<Theme>(DARK)

/** A colour along the magnitude ramp, share in 0..1 (square root: small shares stay visible). */
export function rampColour(t: Theme, share: number): string {
  const ramp = t.ramp
  const k = Math.min(ramp.length - 1, Math.max(0, Math.round(Math.sqrt(Math.max(0, share)) * (ramp.length - 1))))
  return ramp[k]
}
