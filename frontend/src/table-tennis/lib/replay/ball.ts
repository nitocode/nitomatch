// The ball in the scene and what it leaves behind: its trail, the flights of the rally, its bounces on the table, the
// flash and the speed of every stroke.
import * as THREE from 'three'
import type { MatchPoint } from '../api'
import { along, hitterOf } from '../play'
import { LENGTH, WIDTH } from '../table'
import { free, Label } from '../../../lib/figure/canvas'
import { type Flight, RADIUS } from './flight'
import { smooth } from './keys'

/** how long the trail behind the ball is, seconds of the video */
const TAIL_S = 0.2
const TAIL_N = 40
/** the ball is never drawn smaller than this, pixels of the page */
const LEAST_PX = 3.4
/** a flight is a thin tube of so many pieces, of so many triangle corners each */
const PIECES = 40
const CORNERS = 36

interface Line {
  tube: THREE.Mesh<THREE.TubeGeometry, THREE.MeshBasicMaterial>
  t0: number
  t1: number
  guessed: boolean
}

interface Mark {
  t: number
  ring: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>
  /** where a stroke landed, kept until the end of the rally */
  dot: THREE.Mesh<THREE.CircleGeometry, THREE.MeshBasicMaterial> | null
  until: number
}

export class Ball {
  readonly group = new THREE.Group()
  /** the flights of the rally stay drawn */
  flights = true
  private rally = new THREE.Group()
  private ball: THREE.Mesh
  private glow: THREE.Sprite
  private shadow: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>
  private tail: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>
  private lines: Line[] = []
  private marks: Mark[] = []
  private hits: { t: number; flash: THREE.Sprite; speed: Label | null }[] = []
  private flight: Flight | null = null
  private tints: [THREE.Color, THREE.Color]

  constructor(
    private colors: [string, string],
    private kmh: string,
    private spot: THREE.Texture,
  ) {
    this.tints = [new THREE.Color(colors[0]), new THREE.Color(colors[1])]
    this.ball = new THREE.Mesh(
      new THREE.SphereGeometry(RADIUS, 28, 20),
      new THREE.MeshStandardMaterial({
        color: '#ffffff',
        emissive: '#ffffff',
        emissiveIntensity: 0.42,
        roughness: 0.4,
      }),
    )
    this.ball.castShadow = true
    this.glow = new THREE.Sprite(this.light(0.55))
    this.shadow = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1),
      new THREE.MeshBasicMaterial({ map: spot, color: '#000', transparent: true, depthWrite: false }),
    )
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(TAIL_N * 6), 3))
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(TAIL_N * 8), 4))
    g.setIndex(Array.from({ length: TAIL_N - 1 }, (_, i) => [0, 1, 2, 2, 1, 3].map((k) => 2 * i + k)).flat())
    this.tail = new THREE.Mesh(
      g,
      new THREE.MeshBasicMaterial({
        vertexColors: true,
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        toneMapped: false,
      }),
    )
    this.tail.frustumCulled = false
    this.group.add(this.ball, this.glow, this.shadow, this.tail, this.rally)
  }

  private light(opacity: number, color = '#ffffff') {
    return new THREE.SpriteMaterial({
      map: this.spot,
      color,
      opacity,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  }

  load(point: MatchPoint, flight: Flight) {
    this.clear()
    this.flight = flight
    const { path } = point
    path.forEach((s, i) => {
      const color = this.colors[hitterOf(point, i)]
      if (i + 1 < path.length) {
        const curve = new THREE.CatmullRomCurve3(
          Array.from({ length: 21 }, (_, k) => new THREE.Vector3(...along(point, i, k / 20))),
        )
        const g = new THREE.TubeGeometry(curve, PIECES, 0.005, CORNERS / 6)
        const guessed = s.pull === null
        if (guessed) {
          // a flight that was not seen well is dashed: one piece in two
          const index = [...g.index!.array]
          g.setIndex(index.filter((_, k) => Math.floor(k / CORNERS) % 2 === 0))
        }
        const tube = new THREE.Mesh(
          g,
          new THREE.MeshBasicMaterial({ color, transparent: true, depthWrite: false, toneMapped: false }),
        )
        this.lines.push({ tube, t0: s.t, t1: path[i + 1].t, guessed })
        this.rally.add(tube)
      }
      if (s.kind === 'bounce') this.bounce(point, i, color)
      else this.stroke(point, i, color)
    })
  }

  private bounce(point: MatchPoint, i: number, color: string) {
    const s = point.path[i]
    const flat = (g: THREE.BufferGeometry) =>
      new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, transparent: true, depthWrite: false, toneMapped: false }))
    const ring = flat(new THREE.RingGeometry(0.042, 0.05, 48)) as Mark['ring']
    ring.position.set(s.p[0], s.p[1], 0.004)
    this.rally.add(ring)
    const lands = point.hits.some((h) => h.landing && Math.abs(h.landing.t - s.t) < 0.05)
    let dot: Mark['dot'] = null
    if (lands) {
      dot = flat(new THREE.CircleGeometry(0.024, 32)) as NonNullable<Mark['dot']>
      dot.position.set(s.p[0], s.p[1], 0.003)
      this.rally.add(dot)
    }
    const next = point.path.slice(i + 1).find((o) => o.kind === 'bounce')
    this.marks.push({ t: s.t, ring, dot, until: next?.t ?? Infinity })
  }

  private stroke(point: MatchPoint, i: number, color: string) {
    const s = point.path[i]
    const hit = point.hits.find((h) => Math.abs(h.t - s.t) < 0.06)
    const flash = new THREE.Sprite(this.light(1, color))
    flash.position.set(...s.p)
    this.rally.add(flash)
    let speed: Label | null = null
    if (hit?.speed_kmh != null) {
      speed = new Label(`${Math.round(hit.speed_kmh)} ${this.kmh}`, color, 27, true)
      speed.sprite.position.set(s.p[0], s.p[1], s.p[2] + 0.3)
      this.rally.add(speed.sprite)
    }
    this.hits.push({ t: s.t, flash, speed })
  }

  fit(unit: number) {
    for (const h of this.hits) h.speed?.fit(unit)
  }

  /** `held`: where the ball is when it lies in a hand; `unit`: a pixel of the page at one metre, in metres */
  draw(t: number, held: THREE.Vector3 | null, camera: THREE.Camera, unit: number) {
    const { flight } = this
    if (!flight) return
    const { point } = flight
    const b = flight.at(t)
    const at = held ?? (b ? new THREE.Vector3(...b.p) : null)
    this.ball.visible = this.glow.visible = !!at
    this.shadow.visible = false
    if (at) {
      const far = camera.position.distanceTo(at)
      const size = Math.max(1, (LEAST_PX * unit * far) / RADIUS)
      this.ball.position.copy(at)
      this.ball.scale.setScalar(size)
      this.glow.position.copy(at)
      this.glow.scale.setScalar(RADIUS * size * 8)
      this.glow.material.opacity = b?.told ? 0.5 : 0.18
      if (at.z > 0 && at.x > 0 && at.x < WIDTH && at.y > 0 && at.y < LENGTH) {
        // it tightens and darkens as the ball comes down
        const k = Math.min(1, at.z / 0.6)
        this.shadow.visible = true
        this.shadow.position.set(at.x, at.y, 0.0035)
        this.shadow.scale.setScalar(0.1 + 0.2 * k)
        this.shadow.material.opacity = 0.75 - 0.5 * k
      }
    }
    this.trail(t, camera, unit)
    for (const { tube, t0, t1, guessed } of this.lines) {
      const u = Math.min(1, (t - t0) / Math.max(1e-3, t1 - t0))
      const age = t - t1
      tube.visible = this.flights && u > 0
      // the flight under way is drawn up to the ball
      const done = Math.floor(u * PIECES)
      tube.geometry.setDrawRange(0, Math.max(0, guessed ? Math.ceil(done / 2) : done) * CORNERS)
      tube.material.opacity = (guessed ? 0.55 : 0.68) * (age <= 0 ? 1 : 0.16 + 0.84 * (1 - smooth(age / 0.9)))
    }
    for (const m of this.marks) {
      const age = t - m.t
      m.ring.visible = age >= 0 && age < 0.55
      m.ring.scale.setScalar(1 + 2.6 * (1 - (1 - Math.min(1, Math.max(0, age) / 0.55)) ** 2))
      m.ring.material.opacity = Math.max(0, 1 - age / 0.55)
      if (m.dot) {
        m.dot.visible = age >= 0
        m.dot.material.opacity = t < m.until ? 0.95 : 0.38
      }
    }
    for (const h of this.hits) {
      const age = t - h.t
      h.flash.visible = age > -0.015 && age < 0.16
      h.flash.scale.setScalar(0.16 + 1.6 * Math.max(0, age))
      h.flash.material.opacity = 0.9 * (1 - Math.max(0, age) / 0.16)
      if (h.speed) {
        h.speed.shown = age < 0 ? 0 : Math.min(1, age / 0.06) * (1 - smooth((age - 0.5) / 0.2))
        h.speed.sprite.position.z = point.path.find((s) => s.t === h.t)!.p[2] + 0.28 + 0.08 * smooth(age / 0.5)
      }
    }
  }

  /** the ribbon behind the ball, turned to the camera: wide and white at the ball, then the striker's colour */
  private trail(t: number, camera: THREE.Camera, unit: number) {
    const flight = this.flight!
    const where = this.tail.geometry.getAttribute('position') as THREE.BufferAttribute
    const paint = this.tail.geometry.getAttribute('color') as THREE.BufferAttribute
    const p = new THREE.Vector3()
    const next = new THREE.Vector3()
    const side = new THREE.Vector3()
    const color = new THREE.Color()
    const head = flight.at(t)
    this.tail.visible = !!head
    let told = !!head?.told
    for (let i = 0; i < TAIL_N; i++) {
      const u = i / (TAIL_N - 1)
      const b = flight.at(t - u * TAIL_S)
      if (b) p.set(...b.p)
      told &&= !!b?.told
      const c = flight.at(t - u * TAIL_S - 0.004)
      if (c) {
        next.set(...c.p).sub(p)
        if (next.lengthSq() > 1e-10) side.copy(camera.position).sub(p).cross(next).normalize()
      }
      const wide = Math.max(RADIUS * 0.8, 2.6 * unit * camera.position.distanceTo(p)) * (1 - u) ** 0.8
      where.setXYZ(2 * i, p.x + side.x * wide, p.y + side.y * wide, p.z + side.z * wide)
      where.setXYZ(2 * i + 1, p.x - side.x * wide, p.y - side.y * wide, p.z - side.z * wide)
      color.copy(this.tints[b && b.from >= 0 ? hitterOf(flight.point, b.from) : flight.point.server])
      color.lerp(WHITE, 0.75 * (1 - u) ** 3)
      const seen = told ? 0.85 * (1 - u) ** 1.3 : 0
      paint.setXYZW(2 * i, color.r, color.g, color.b, seen)
      paint.setXYZW(2 * i + 1, color.r, color.g, color.b, seen)
    }
    where.needsUpdate = paint.needsUpdate = true
  }

  private clear() {
    for (const h of this.hits) h.flash.material.map = null // the scene's
    free(this.rally)
    this.rally.clear()
    this.lines = []
    this.marks = []
    this.hits = []
  }
  dispose() {
    this.clear()
    free(this.group)
  }
}
const WHITE = new THREE.Color('#ffffff')
