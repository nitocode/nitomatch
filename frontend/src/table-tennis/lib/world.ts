// The 3D replay of a rally (three.js): the hall and its table (replay/hall.ts), the two players (replay/athlete.ts,
// moved by replay/motion.ts), the ball and its trail (replay/ball.ts), the camera (replay/views.ts). ReplayTab.vue
// draws the controls around it.
//
// Metres, as the engine has them: x across the table, y along it (0 = end 0's end line), z up from the playing surface.
// Everything is a function of the time of the video: a rally can be stopped, slowed down and played backwards.
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { Hand, MatchPoint } from './api'
import { hitterOf, type V3 } from './play'
import { HEIGHT, NET_Y, WIDTH } from './table'
import { Athlete } from './replay/athlete'
import { Ball } from './replay/ball'
import { free, spot } from '../../lib/figure/canvas'
import { figure, release } from '../../lib/figure/figure'
import { Flight, TOSS_S } from './replay/flight'
import { hall, lamps, sides } from './replay/hall'
import { Motion } from './replay/motion'
import { angleFor, between, type Seen, seen, type View } from './replay/views'

export { type View, VIEWS } from './replay/views'
/** where a player is at a time of the video, on the floor, null when it is not known */
export type Where = (side: number, t: number) => [number, number] | null

export interface WorldOptions {
  colors: [string, string]
  names: [string, string]
  hands: [Hand, Hand]
  kmh: string
  /** where the camera of the video was */
  eye: V3 | null
  /** the reader asked for less movement: the camera does not follow the ball, and changes of view are cuts */
  still: boolean
}

const TURN_MS = 1100
const DARK = '#070d14'

export class World {
  private renderer: THREE.WebGLRenderer
  private scene = new THREE.Scene()
  private camera = new THREE.PerspectiveCamera(angleFor(16 / 9), 16 / 9, 0.05, 60)
  private controls: OrbitControls
  private spot = spot()
  private ball: Ball
  private players: Athlete[] = []
  private sides = sides()
  private flight: Flight | null = null
  /** the view followed, null once the scene is turned by hand */
  private view: View | null = 'tv'
  private move: { from: Seen; start: number } | null = null
  private unit = 0.001
  /** something changed since the last picture, whatever the time */
  private stale = true
  private drawn = NaN

  constructor(
    canvas: HTMLCanvasElement,
    private options: WorldOptions,
  ) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' })
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1))
    this.renderer.shadowMap.enabled = true
    this.renderer.shadowMap.type = THREE.PCFShadowMap
    // the players keep the colours they have in the rest of the app
    this.renderer.toneMapping = THREE.NeutralToneMapping
    this.renderer.toneMappingExposure = 1.05
    this.scene.background = new THREE.Color(DARK)
    this.scene.fog = new THREE.Fog(DARK, 9, 21)
    this.scene.environment = lamps(this.renderer)
    this.scene.environmentIntensity = 0.55
    this.scene.add(...hall(), ...this.sides.map((s) => s.group))
    this.ball = new Ball(options.colors, options.kmh, this.spot)
    this.scene.add(this.ball.group)

    this.camera.up.set(0, 0, 1)
    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.enableDamping = true
    this.controls.minDistance = 1.2
    this.controls.maxDistance = 11
    this.controls.enablePan = false
    this.controls.addEventListener('start', () => {
      this.view = null
      this.move = null
    })
    this.controls.addEventListener('change', () => (this.stale = true))
  }

  set flights(on: boolean) {
    this.ball.flights = on
    this.stale = true
  }

  /** The players' figure fetched and put on the graphics card, before anything moves: done as they appear, it would
   * hold the picture for a moment. */
  async ready() {
    for (const { look } of Object.values(await figure()))
      for (const map of [look.map, look.normalMap, look.aoMap]) if (map) this.renderer.initTexture(map)
  }
  /** what draws the scene is made ready too, once a rally is there */
  async warm() {
    await Promise.all(this.players.map((p) => p.ready))
    await this.renderer.compileAsync(this.scene, this.camera)
    this.stale = true
  }

  /** the rally shown, over `span` (seconds of the video) */
  load(point: MatchPoint, where: Where, span: [number, number]) {
    for (const p of this.players) p.dispose()
    this.scene.remove(...this.players.map((p) => p.group))
    const flight = (this.flight = new Flight(point))
    const { colors, names, hands } = this.options
    this.players = ([0, 1] as const).map((s) => {
      const end = s === point.server ? point.server_end : 1 - point.server_end
      const motion = new Motion(point, flight, end, hands[s], (t) => where(s, t), span)
      return new Athlete(motion, colors[s], names[s], hands[s], this.spot)
    })
    this.scene.add(...this.players.map((p) => p.group))
    if (point.path[0]?.kind === 'serve') {
      const server = this.players[hitterOf(point, 0)]
      server.pose(point.path[0].t - TOSS_S)
      flight.hand = server.palm().toArray()
    }
    this.ball.load(point, flight)
    this.fit()
  }

  size(w: number, h: number) {
    if (!w || !h) return
    this.renderer.setSize(w, h, false)
    this.camera.aspect = w / h
    this.camera.fov = angleFor(w / h)
    this.camera.updateProjectionMatrix()
    this.unit = (2 * Math.tan((this.camera.fov * Math.PI) / 360)) / h
    this.fit()
  }
  private fit() {
    this.ball.fit(this.unit)
    for (const p of this.players) p.label.fit(this.unit)
    this.stale = true
  }

  look(v: View) {
    const from: Seen = { eye: this.camera.position.toArray(), to: this.controls.target.toArray() }
    this.move = this.options.still ? null : { from, start: performance.now() }
    this.view = v
    this.stale = true
  }

  /** where the camera aims at: the ball's place over a second or so, so that it glides */
  private centre(t: number): V3 {
    const sum: V3 = [0, 0, 0]
    const rest: V3 = [WIDTH / 2, NET_Y, 0]
    if (this.options.still || !this.flight) return rest
    let all = 0
    for (let k = -8; k <= 8; k++) {
      const w = 1 - (k / 9) ** 2
      const b = this.flight.at(t + k * 0.09)
      // a ball that is falling to the floor no longer leads the camera
      const p = b?.told ? b.p : rest
      for (const c of [0, 1, 2]) sum[c] += w * p[c]
      all += w
    }
    return sum.map((x) => x / all) as V3
  }

  private aim(t: number) {
    if (!this.view) return
    let s = seen(this.view, this.centre(t), this.options.eye)
    if (this.move) {
      const u = (performance.now() - this.move.start) / TURN_MS
      if (u < 1) s = between(this.move.from, s, u)
      else this.move = null
      this.stale = true
    }
    this.camera.position.set(...s.eye)
    this.controls.target.set(...s.to)
  }

  /** the ball in the server's hand, until it is tossed */
  private held(t: number): THREE.Vector3 | null {
    const { flight } = this
    const first = flight?.point.path[0]
    if (!flight || first?.kind !== 'serve' || t > first.t - TOSS_S) return null
    return this.players[hitterOf(flight.point, 0)].palm()
  }

  /** the scene at `t` seconds of the video; nothing is drawn when nothing moved */
  draw(t: number) {
    this.aim(t)
    // turned by hand, the camera goes under the table's top but not under the floor
    const { target } = this.controls
    const low = (target.z + HEIGHT - 0.25) / this.camera.position.distanceTo(target)
    this.controls.maxPolarAngle = Math.PI / 2 + Math.asin(Math.min(1, low))
    this.controls.update()
    if (t === this.drawn && !this.stale) return
    this.stale = false
    this.drawn = t
    for (const s of this.sides) s.hideFrom(this.camera.position)
    for (const p of this.players) p.pose(t)
    this.ball.draw(t, this.held(t), this.camera, this.unit)
    this.renderer.render(this.scene, this.camera)
  }

  dispose() {
    this.controls.dispose()
    for (const p of this.players) p.dispose()
    release()
    this.ball.dispose()
    this.scene.environment?.dispose()
    free(this.scene)
    this.spot.dispose()
    this.renderer.dispose()
  }
}
