// The 3D replay of a rally (three.js): the table, the net and its surroundings, the two players where they stood, the
// ball flying as match.json's `path` says (lib/play.ts), its trail in the colour of who struck it, the bounces and the
// speeds. The components draw their controls around it (components/RallyWorld.vue).
//
// Metres, as the engine has them: x across the table, y along it (0 = end 0's end line), z up from the playing surface.
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { MatchPoint } from './api'
import { along, ballAt, hitterOf, type V3 } from './play'
import { HEIGHT, LENGTH, NET_H, NET_Y, POST_OUT, WIDTH } from './table'

export type View = 'video' | 'end0' | 'end1' | 'side' | 'top'
/** where a player is at a time of the video, on the floor, null when it is not known */
export type Where = (side: number, t: number) => [number, number] | null

export interface WorldLabels {
  names: [string, string]
  kmh: string
}

const FLOOR = -HEIGHT
const CENTRE = new THREE.Vector3(WIDTH / 2, NET_Y, 0)

function label(text: string, color: string, size = 46): THREE.Sprite {
  const c = document.createElement('canvas')
  const x = c.getContext('2d')!
  const font = `700 ${size}px Bahnschrift, "DIN Alternate", "Segoe UI", sans-serif`
  x.font = font
  const w = Math.ceil(x.measureText(text).width) + 40
  c.width = w
  c.height = size + 28
  x.font = font
  x.fillStyle = 'rgba(10,18,26,0.78)'
  x.beginPath()
  x.roundRect(0, 0, w, c.height, 12)
  x.fill()
  x.fillStyle = color
  x.fillRect(0, 0, 8, c.height)
  x.fillStyle = '#fff'
  x.textBaseline = 'middle'
  x.fillText(text, 24, c.height / 2 + 2)
  const map = new THREE.CanvasTexture(c)
  map.colorSpace = THREE.SRGBColorSpace
  const s = new THREE.Sprite(
    new THREE.SpriteMaterial({ map, transparent: true, depthTest: false, sizeAttenuation: false }),
  )
  const h = 0.042 // of the view: the same size near and far
  s.scale.set((h * w) / c.height, h, 1)
  s.renderOrder = 10
  return s
}

/** a player: a plain figure in their colour, with a racket that goes to the ball when they strike it */
class Figure {
  readonly group = new THREE.Group()
  private body = new THREE.Group()
  private racket = new THREE.Group()
  private arm: THREE.Mesh
  private name: THREE.Sprite
  private here = new THREE.Vector2()
  constructor(color: string, name: string, end: number) {
    const cloth = new THREE.MeshStandardMaterial({ color, roughness: 0.65, metalness: 0.05 })
    const dark = new THREE.MeshStandardMaterial({ color: '#3b5266', roughness: 0.8 })
    const skin = new THREE.MeshStandardMaterial({ color: '#d9b194', roughness: 0.7 })
    const part = (g: THREE.BufferGeometry, m: THREE.Material, x: number, y: number, z: number) => {
      const o = new THREE.Mesh(g, m)
      o.position.set(x, y, z)
      o.castShadow = true
      this.body.add(o)
      return o
    }
    const upright = (r: number, l: number) => new THREE.CapsuleGeometry(r, l, 6, 14).rotateX(Math.PI / 2)
    part(upright(0.075, 0.62), dark, -0.13, 0, 0.42)
    part(upright(0.075, 0.62), dark, 0.13, 0, 0.42)
    part(upright(0.17, 0.36), cloth, 0, 0.05, 1.08)
    part(new THREE.SphereGeometry(0.115, 20, 16), skin, 0, 0.12, 1.52)
    part(new THREE.BoxGeometry(0.16, 0.3, 0.08), dark, -0.13, 0.05, 0.04)
    part(new THREE.BoxGeometry(0.16, 0.3, 0.08), dark, 0.13, 0.05, 0.04)
    this.arm = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.045, 1, 10), skin)
    this.arm.castShadow = true
    const blade = new THREE.Mesh(
      new THREE.CylinderGeometry(0.078, 0.078, 0.014, 24),
      new THREE.MeshStandardMaterial({ color: '#c0262d', roughness: 0.6 }),
    )
    blade.rotation.x = 0
    blade.castShadow = true
    this.racket.add(blade)
    this.name = label(name, color, 40)
    this.group.add(this.body, this.arm, this.racket, this.name)
    // they face the net
    this.body.rotation.z = end === 0 ? 0 : Math.PI
  }
  place(at: [number, number], end: number, reach: { p: V3; w: number } | null, soft: number) {
    const face = end === 0 ? 1 : -1
    if (soft >= 1) this.here.set(at[0], at[1])
    else this.here.lerp(new THREE.Vector2(at[0], at[1]), soft)
    const [x, y] = [this.here.x, this.here.y]
    this.body.position.set(x, y, FLOOR)
    this.name.position.set(x, y, FLOOR + 1.92)
    const ready = new THREE.Vector3(x + 0.18 * face, y + 0.42 * face, 0.24)
    const hand = reach ? ready.lerp(new THREE.Vector3(...reach.p), reach.w) : ready
    this.racket.position.copy(hand)
    const shoulder = new THREE.Vector3(x + 0.2 * face, y + 0.06 * face, FLOOR + 1.32)
    const along = hand.clone().sub(shoulder)
    const len = Math.max(0.05, along.length() - 0.07)
    along.normalize()
    this.arm.position.copy(shoulder).addScaledVector(along, len / 2)
    this.arm.scale.set(1, len, 1)
    this.arm.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), along)
    // the blade faces the net
    this.racket.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, face, 0.25).normalize())
  }
}

export class World {
  private renderer: THREE.WebGLRenderer
  private scene = new THREE.Scene()
  private camera = new THREE.PerspectiveCamera(42, 16 / 9, 0.05, 80)
  private controls: OrbitControls
  private rally = new THREE.Group()
  private ball: THREE.Mesh
  private glow: THREE.Sprite
  private shadow: THREE.Mesh
  private figures: Figure[] = []
  private flights: { mesh: THREE.Mesh; from: number; t0: number; t1: number }[] = []
  private marks: { o: THREE.Object3D; t: number; ring: THREE.Mesh; tag?: THREE.Object3D; until: number }[] = []
  private speeds: { o: THREE.Object3D; t: number }[] = []
  private point: MatchPoint | null = null
  private where: Where = () => null
  private move: { a: THREE.Vector3; b: THREE.Vector3; start: number } | null = null
  private last = -1
  trails = true

  constructor(
    canvas: HTMLCanvasElement,
    private colors: [string, string],
    private labels: WorldLabels,
    /** where the camera of the video was */
    private eye: V3 | null,
  ) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true })
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1))
    this.renderer.shadowMap.enabled = true
    this.renderer.shadowMap.type = THREE.PCFShadowMap
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping
    this.renderer.toneMappingExposure = 1.35
    this.camera.up.set(0, 0, 1)
    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.enableDamping = true
    this.controls.minDistance = 1.2
    this.controls.maxDistance = 14
    this.controls.maxPolarAngle = Math.PI * 0.56
    this.controls.target.copy(CENTRE)
    this.controls.addEventListener('start', () => (this.move = null))
    this.scene.background = new THREE.Color('#0a121a')
    this.scene.fog = new THREE.Fog('#0a121a', 12, 26)
    this.hall()
    this.table()
    this.ball = new THREE.Mesh(
      new THREE.SphereGeometry(0.02, 24, 18),
      new THREE.MeshStandardMaterial({ color: '#ffffff', emissive: '#8a8a8a', roughness: 0.5 }),
    )
    this.ball.castShadow = true
    this.glow = new THREE.Sprite(
      new THREE.SpriteMaterial({ map: this.spot(), transparent: true, opacity: 0.85, depthWrite: false }),
    )
    this.glow.scale.set(0.17, 0.17, 1)
    this.shadow = new THREE.Mesh(
      new THREE.CircleGeometry(0.026, 20),
      new THREE.MeshBasicMaterial({ color: '#000', transparent: true, opacity: 0.5, depthWrite: false }),
    )
    this.scene.add(this.ball, this.glow, this.shadow, this.rally)
    this.view('video', false)
  }

  private spot(): THREE.Texture {
    const c = document.createElement('canvas')
    c.width = c.height = 64
    const x = c.getContext('2d')!
    const g = x.createRadialGradient(32, 32, 2, 32, 32, 32)
    g.addColorStop(0, 'rgba(255,255,255,0.95)')
    g.addColorStop(0.3, 'rgba(255,255,255,0.35)')
    g.addColorStop(1, 'rgba(255,255,255,0)')
    x.fillStyle = g
    x.fillRect(0, 0, 64, 64)
    return new THREE.CanvasTexture(c)
  }

  private hall() {
    this.scene.add(new THREE.HemisphereLight('#eef6ff', '#3a4c5c', 1.7))
    const sun = new THREE.DirectionalLight('#ffffff', 2.4)
    sun.position.set(WIDTH / 2 + 2.2, NET_Y - 1.8, 5.5)
    sun.target.position.copy(CENTRE)
    sun.castShadow = true
    sun.shadow.mapSize.set(2048, 2048)
    Object.assign(sun.shadow.camera, { left: -6, right: 6, top: 7, bottom: -7, near: 0.5, far: 16 })
    sun.shadow.bias = -0.0004
    this.scene.add(sun, sun.target)
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(40, 40),
      new THREE.MeshStandardMaterial({ color: '#16222d', roughness: 0.95 }),
    )
    floor.position.set(WIDTH / 2, NET_Y, FLOOR - 0.002)
    floor.receiveShadow = true
    // the playing area, a shade lighter, with its surrounds
    const area = new THREE.Mesh(
      new THREE.PlaneGeometry(7, 13),
      new THREE.MeshStandardMaterial({ color: '#28566f', roughness: 0.9 }),
    )
    area.position.set(WIDTH / 2, NET_Y, FLOOR)
    area.receiveShadow = true
    this.scene.add(floor, area)
    const board = new THREE.MeshStandardMaterial({ color: '#1b3244', roughness: 0.85 })
    const fence = (w: number, d: number, x: number, y: number) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(w, d, 0.6), board)
      m.position.set(x, y, FLOOR + 0.3)
      m.receiveShadow = true
      this.scene.add(m)
    }
    fence(7, 0.04, WIDTH / 2, NET_Y - 6.5)
    fence(7, 0.04, WIDTH / 2, NET_Y + 6.5)
    fence(0.04, 13, WIDTH / 2 - 3.5, NET_Y)
    fence(0.04, 13, WIDTH / 2 + 3.5, NET_Y)
  }

  private table() {
    const top = new THREE.Mesh(
      new THREE.BoxGeometry(WIDTH, LENGTH, 0.025),
      new THREE.MeshStandardMaterial({ color: '#1c5f97', roughness: 0.55 }),
    )
    top.position.set(WIDTH / 2, NET_Y, -0.0125)
    top.receiveShadow = top.castShadow = true
    this.scene.add(top)
    const paint = new THREE.MeshBasicMaterial({ color: '#eef4f8' })
    const line = (w: number, l: number, x: number, y: number) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, l), paint)
      m.position.set(x, y, 0.0012)
      this.scene.add(m)
    }
    line(0.02, LENGTH, 0.01, NET_Y)
    line(0.02, LENGTH, WIDTH - 0.01, NET_Y)
    line(WIDTH, 0.02, WIDTH / 2, 0.01)
    line(WIDTH, 0.02, WIDTH / 2, LENGTH - 0.01)
    line(0.004, LENGTH, WIDTH / 2, NET_Y)
    const steel = new THREE.MeshStandardMaterial({ color: '#25323e', roughness: 0.6, metalness: 0.3 })
    for (const y of [0.35, LENGTH - 0.35])
      for (const x of [0.2, WIDTH - 0.2]) {
        const leg = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.05, HEIGHT - 0.03), steel)
        leg.position.set(x, y, FLOOR + (HEIGHT - 0.03) / 2)
        leg.castShadow = true
        this.scene.add(leg)
      }
    const c = document.createElement('canvas')
    c.width = c.height = 32
    const g = c.getContext('2d')!
    g.strokeStyle = 'rgba(225,235,245,0.75)'
    g.lineWidth = 3
    g.strokeRect(0, 0, 32, 32)
    const mesh = new THREE.CanvasTexture(c)
    mesh.wrapS = mesh.wrapT = THREE.RepeatWrapping
    const wide = WIDTH + 2 * POST_OUT
    mesh.repeat.set(wide / 0.02, NET_H / 0.02)
    const net = new THREE.Mesh(
      new THREE.PlaneGeometry(wide, NET_H).rotateX(Math.PI / 2),
      new THREE.MeshBasicMaterial({ map: mesh, transparent: true, opacity: 0.55, side: THREE.DoubleSide }),
    )
    net.position.set(WIDTH / 2, NET_Y, NET_H / 2)
    const tape = new THREE.Mesh(new THREE.BoxGeometry(wide, 0.006, 0.014), paint)
    tape.position.set(WIDTH / 2, NET_Y, NET_H - 0.007)
    this.scene.add(net, tape)
    for (const x of [-POST_OUT, WIDTH + POST_OUT]) {
      const post = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.02, NET_H + 0.02), steel)
      post.position.set(x, NET_Y, NET_H / 2)
      this.scene.add(post)
    }
  }

  /** the rally shown: its flights, its bounces, its two players */
  load(point: MatchPoint, where: Where) {
    this.point = point
    this.where = where
    this.last = -1
    this.clear()
    const end = (side: number) => (side === point.server ? point.server_end : 1 - point.server_end)
    this.figures = ([0, 1] as const).map((s) => new Figure(this.colors[s], this.labels.names[s], end(s)))
    this.rally.add(...this.figures.map((f) => f.group))
    const path = point.path
    for (let i = 0; i + 1 < path.length; i++) {
      const pts = Array.from({ length: 21 }, (_, k) => new THREE.Vector3(...along(point, i, k / 20)))
      const guessed = path[i].pull === null
      const mesh = new THREE.Mesh(
        new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 24, 0.006, 6),
        new THREE.MeshBasicMaterial({
          color: this.colors[hitterOf(point, i)],
          transparent: true,
          opacity: guessed ? 0.25 : 0.9,
          depthWrite: false,
        }),
      )
      this.flights.push({ mesh, from: i, t0: path[i].t, t1: path[i + 1].t })
      this.rally.add(mesh)
    }
    for (const h of point.hits) {
      const color = this.colors[h.side]
      const l = h.landing
      if (l) {
        const flat = (r0: number, r1: number, opacity: number) => {
          const m = new THREE.Mesh(
            new THREE.RingGeometry(r0, r1, 32),
            new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false }),
          )
          m.position.set(l.x, l.y, 0.004)
          return m
        }
        const mark = flat(0, 0.032, 0.8)
        const ring = flat(0.036, 0.046, 1)
        const upto = point.hits.find((o) => o.n === h.n + 1)?.t ?? point.t1 + 3
        this.marks.push({ o: mark, ring, t: l.t, until: upto })
        this.rally.add(mark, ring)
      }
      const from = path.find((s) => s.kind !== 'bounce' && Math.abs(s.t - h.t) < 0.05)
      if (h.speed_kmh != null && from) {
        const tag = label(`${Math.round(h.speed_kmh)} ${this.labels.kmh}`, color)
        tag.position.set(from.p[0], from.p[1], from.p[2] + 0.22)
        this.speeds.push({ o: tag, t: h.t })
        this.rally.add(tag)
      }
    }
  }

  private clear() {
    this.rally.traverse((o) => {
      const m = o as THREE.Mesh
      m.geometry?.dispose?.()
      const mat = m.material as THREE.Material & { map?: THREE.Texture | null }
      mat?.map?.dispose?.()
      mat?.dispose?.()
    })
    this.rally.clear()
    this.figures = []
    this.flights = []
    this.marks = []
    this.speeds = []
  }

  size(w: number, h: number) {
    this.renderer.setSize(w, h, false)
    this.camera.aspect = w / Math.max(1, h)
    this.camera.updateProjectionMatrix()
  }

  view(v: View, smooth = true) {
    const at: Record<View, V3> = {
      video: this.eye ? this.near(this.eye) : [WIDTH / 2 + 1.1, -3.2, 1.7],
      end0: [WIDTH / 2 + 0.5, -4.6, 1.7],
      end1: [WIDTH / 2 - 0.5, LENGTH + 4.6, 1.7],
      side: [WIDTH / 2 + 4.4, NET_Y, 0.9],
      top: [WIDTH / 2 + 0.001, NET_Y - 0.02, 4.6],
    }
    const to = new THREE.Vector3(...at[v])
    if (smooth) this.move = { a: this.camera.position.clone(), b: to, start: performance.now() }
    else this.camera.position.copy(to)
    this.controls.target.copy(CENTRE)
  }
  /** the video's camera may stand far away with a long lens: same direction, from where the table fills the view */
  private near(eye: V3): V3 {
    const d = new THREE.Vector3(...eye).sub(CENTRE)
    d.setLength(Math.min(7.4, Math.max(4.4, d.length())))
    d.z = Math.max(0.9, d.z)
    return CENTRE.clone().add(d).toArray() as V3
  }

  /** the scene at `t` seconds of the video */
  draw(t: number) {
    const p = this.point
    if (this.move) {
      const u = Math.min(1, (performance.now() - this.move.start) / 700)
      const e = u < 0.5 ? 4 * u ** 3 : 1 - (-2 * u + 2) ** 3 / 2
      this.camera.position.lerpVectors(this.move.a, this.move.b, e)
      if (u >= 1) this.move = null
    }
    if (p) {
      const b = ballAt(p, t)
      this.ball.visible = this.glow.visible = !!b
      this.shadow.visible = !!b && b.p[0] > 0 && b.p[0] < WIDTH && b.p[1] > 0 && b.p[1] < LENGTH
      if (b) {
        this.ball.position.set(...b.p)
        this.glow.position.set(...b.p)
        ;(this.glow.material as THREE.SpriteMaterial).color.set(this.colors[hitterOf(p, b.from)])
        this.shadow.position.set(b.p[0], b.p[1], 0.003)
      }
      const jump = this.last < 0 || Math.abs(t - this.last) > 0.4
      this.last = t
      this.figures.forEach((f, side) => {
        const end = side === p.server ? p.server_end : 1 - p.server_end
        const at = this.where(side, t) ?? [WIDTH / 2, end === 0 ? -0.8 : LENGTH + 0.8]
        // the racket goes to the ball over the quarter of a second before the stroke, and back after it
        let reach: { p: V3; w: number } | null = null
        for (const s of p.path) {
          if (s.kind === 'bounce' || s.end !== end) continue
          const w = 1 - Math.abs(t - s.t) / 0.28
          if (w > (reach?.w ?? 0)) reach = { p: s.p, w: w * w * (3 - 2 * w) }
        }
        f.place([at[0], at[1]], end, reach, jump ? 1 : 0.25)
      })
      for (const f of this.flights) {
        const m = f.mesh.material as THREE.MeshBasicMaterial
        const guessed = p.path[f.from].pull === null
        f.mesh.visible = this.trails && t >= f.t0
        const age = t - f.t1
        m.opacity = (guessed ? 0.3 : 0.95) * (age <= 0 ? 1 : Math.max(0.1, 1 - age / 1.6))
        // the flight under way is drawn up to the ball
        const g = f.mesh.geometry
        const whole = g.index?.count ?? 0
        const u = Math.min(1, Math.max(0, (t - f.t0) / Math.max(1e-3, f.t1 - f.t0)))
        g.setDrawRange(0, Math.floor((whole * u) / 36) * 36)
      }
      for (const m of this.marks) {
        const age = t - m.t
        m.o.visible = age >= 0
        m.ring.visible = age >= 0 && age < 0.6
        const k = 1 + Math.max(0, age) * 4
        m.ring.scale.set(k, k, 1)
        ;(m.ring.material as THREE.MeshBasicMaterial).opacity = Math.max(0, 1 - age / 0.6)
        ;((m.o as THREE.Mesh).material as THREE.MeshBasicMaterial).opacity = t < m.until ? 0.9 : 0.35
      }
      for (const s of this.speeds) s.o.visible = t >= s.t && t < s.t + 0.75
    }
    this.controls.update()
    this.renderer.render(this.scene, this.camera)
  }

  dispose() {
    this.clear()
    this.controls.dispose()
    this.scene.traverse((o) => {
      const m = o as THREE.Mesh
      m.geometry?.dispose?.()
    })
    this.renderer.dispose()
  }
}
