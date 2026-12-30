/**
 * three.js world of the 3D replay: court, net, players driven by their 3D keypoints (badminton, tennis:
 * lib/racketPlayer.ts; volleyball: the mannequins below), rackets, shuttle with its trail and path, landings and shot labels.
 * Court metres with z up (see lib/replay.ts). Kept free of Vue: Replay3D.vue drives it.
 *
 * The world is a badminton hall unless it is given another venue: a tennis court (lib/tennisCourt.ts), a volleyball court (its size, its net with
 * the antennas, a ball, players without a racket) is drawn from the same data (`WorldScene`).
 */
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { RacketPlayer } from './racketPlayer'
import { release } from './figure/figure'
import { buildTennisCourt, TENNIS_BALL, tennisView } from './tennisCourt'
import { lerpArr, resolveJoints, SRC, standingJoints, type ReplayPlayer, type V3 } from './replay'

export type ViewKey = 'video' | 'tvA' | 'tvB' | 'side' | 'top'
export interface Toggles {
  names: boolean
  path: boolean
  trails: boolean
  height: boolean
  /** where each touch was made (hits that say where: `at`); shown unless false */
  touches?: boolean
}

/** Where the replay is played. Metres: `width` across (x), `length` along (y), the net in the middle. */
export interface Venue {
  sport: 'badminton' | 'tennis' | 'volleyball'
  width: number
  length: number
  /** volleyball: the top of the net */
  netHeight?: number
  /** volleyball: metres from the net to each attack line (null: none, a beach court) */
  attackLine?: number | null
  /** volleyball: sand, and bands for lines */
  beach?: boolean
}
const BADMINTON: Venue = { sport: 'badminton', width: 6.1, length: 13.4 }
export const TENNIS: Venue = { sport: 'tennis', width: 10.97, length: 23.77 }

export interface WorldHit {
  t: number
  pid: number
  shot: string
  stroke?: string | null
  both?: boolean
  speed_kmh: number | null
  inferred: boolean
  /** where the ball was hit: the label is shown there (else over the player) and the place is marked */
  at?: V3
}
/** What the world draws. A badminton `ReplayScene` is one. */
export interface WorldScene {
  fps: number
  /** video time of frame 0 (s) */
  t0: number
  n: number
  /** the camera that filmed the video */
  camera: { position: V3; target: V3; fov: number } | null
  simulated?: boolean
  players: ReplayPlayer[]
  /** the shuttle, or the ball */
  shuttle: (V3 | null)[]
  shuttle_src: number[]
  hits: WorldHit[]
  bounces?: { t: number; at: [number, number] }[]
  rallies: {
    landing: [number, number] | null
    landing_in: boolean | null
    landing_t: number | null
    end_t: number
    reason: string
  }[]
}
export interface Labels {
  shot: (s: string) => string
  /** 'km/h' */
  speed: string
}

const SHUTTLE = '#dcff5a'
const BALL = '#ffd84a'
const IN = '#5cf2a6'
const OUT = '#ff5a5f'
const UP = new THREE.Vector3(0, 0, 1)
const Y = new THREE.Vector3(0, 1, 0)

// ------------------------------------------------------------------ small helpers
function shade(hex: string, k: number): THREE.Color {
  const c = new THREE.Color(hex)
  return k < 0 ? c.multiplyScalar(1 + k) : c.lerp(new THREE.Color('#ffffff'), k)
}

function textSprite(text: string, color: string, opts: { bg?: string; size?: number; bold?: boolean } = {}) {
  const size = opts.size ?? 44
  const c = document.createElement('canvas')
  const ctx = c.getContext('2d')!
  const font = `${opts.bold === false ? 600 : 700} ${size}px Bahnschrift, 'Segoe UI', system-ui, sans-serif`
  ctx.font = font
  const w = Math.ceil(ctx.measureText(text).width) + size
  c.width = w
  c.height = Math.ceil(size * 1.5)
  ctx.font = font
  if (opts.bg) {
    ctx.fillStyle = opts.bg
    ctx.beginPath()
    ctx.roundRect(0, 0, c.width, c.height, c.height / 2)
    ctx.fill()
  }
  ctx.fillStyle = color
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(text, c.width / 2, c.height / 2 + 2)
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  const mat = new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true })
  const s = new THREE.Sprite(mat)
  const h = 0.22
  s.scale.set((h * c.width) / c.height, h, 1)
  s.renderOrder = 10
  return s
}

/** unit cylinder (radius 1, height 1, along +Y) placed between two points */
function placeLimb(m: THREE.Mesh, a: THREE.Vector3, b: THREE.Vector3, r: number) {
  const d = new THREE.Vector3().subVectors(b, a)
  const len = d.length()
  if (len < 1e-4) {
    m.visible = false
    return
  }
  m.visible = true
  m.position.copy(a).addScaledVector(d, 0.5)
  m.quaternion.setFromUnitVectors(Y, d.divideScalar(len))
  m.scale.set(r, len, r)
}

/** black or white, whichever reads on a colour */
function inkOn(hex: string): string {
  const c = new THREE.Color(hex)
  return 0.299 * c.r + 0.587 * c.g + 0.114 * c.b > 0.25 ? '#0a1018' : '#ffffff'
}

/** a texture of stripes along the height: a volleyball's panels, an antenna's red and white */
function stripes(colours: string[], repeat = 1): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = 8
  c.height = 8 * colours.length
  const x = c.getContext('2d')!
  colours.forEach((colour, k) => {
    x.fillStyle = colour
    x.fillRect(0, k * 8, 8, 8)
  })
  const tex = new THREE.CanvasTexture(c)
  tex.wrapT = THREE.RepeatWrapping
  tex.repeat.set(1, repeat)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

// ------------------------------------------------------------------ player
const CYL = new THREE.CylinderGeometry(1, 1, 1, 12)
const SPH = new THREE.SphereGeometry(1, 16, 12)
const LIMBS: [number, number, number, 'body' | 'dark' | 'skin'][] = [
  [5, 7, 0.055, 'body'],
  [7, 9, 0.042, 'skin'],
  [6, 8, 0.055, 'body'],
  [8, 10, 0.042, 'skin'],
  [11, 13, 0.075, 'dark'],
  [13, 15, 0.055, 'skin'],
  [12, 14, 0.075, 'dark'],
  [14, 16, 0.055, 'skin'],
]

class PlayerRig {
  group = new THREE.Group()
  private limbs: THREE.Mesh[] = []
  private joints: THREE.Mesh[] = []
  private torso: THREE.Mesh
  private pelvis: THREE.Mesh
  private neck: THREE.Mesh
  private head: THREE.Mesh
  private shaft: THREE.Mesh | null = null
  private racket: THREE.Mesh | null = null
  private strings: THREE.Mesh | null = null
  private shoes: THREE.Mesh[] = []
  ring: THREE.Mesh
  label: THREE.Sprite
  private v = Array.from({ length: 17 }, () => new THREE.Vector3())

  /** `racket: false`: a player with bare hands; `ink`: the colour of the name on its label */
  constructor(name: string, color: string, opts: { racket?: boolean; ink?: string } = {}) {
    const body = new THREE.MeshStandardMaterial({ color: new THREE.Color(color), roughness: 0.55 })
    const dark = new THREE.MeshStandardMaterial({ color: shade(color, -0.55), roughness: 0.7 })
    const skin = new THREE.MeshStandardMaterial({ color: '#d9a07a', roughness: 0.6 })
    const mats = { body, dark, skin }
    for (const [, , , m] of LIMBS) {
      const mesh = new THREE.Mesh(CYL, mats[m])
      mesh.castShadow = true
      this.limbs.push(mesh)
      this.group.add(mesh)
    }
    for (let k = 0; k < 6; k++) {
      const mesh = new THREE.Mesh(SPH, k < 2 ? body : skin)
      mesh.castShadow = true
      this.joints.push(mesh)
      this.group.add(mesh)
    }
    this.torso = new THREE.Mesh(CYL, body)
    this.pelvis = new THREE.Mesh(SPH, dark)
    this.neck = new THREE.Mesh(CYL, skin)
    this.head = new THREE.Mesh(SPH, skin)
    for (const m of [this.torso, this.pelvis, this.neck, this.head]) {
      m.castShadow = true
      this.group.add(m)
    }
    const white = new THREE.MeshStandardMaterial({ color: '#f4f4f4', roughness: 0.5 })
    for (let k = 0; k < 2; k++) {
      const s = new THREE.Mesh(SPH, white)
      s.castShadow = true
      this.shoes.push(s)
      this.group.add(s)
    }
    if (opts.racket !== false) {
      this.shaft = new THREE.Mesh(CYL, new THREE.MeshStandardMaterial({ color: '#2a2a2a' }))
      this.racket = new THREE.Mesh(
        new THREE.TorusGeometry(0.1, 0.008, 6, 28),
        new THREE.MeshStandardMaterial({ color: '#d8323c', roughness: 0.4 }),
      )
      this.strings = new THREE.Mesh(
        new THREE.CircleGeometry(0.1, 24),
        new THREE.MeshBasicMaterial({
          color: '#ffffff',
          transparent: true,
          opacity: 0.18,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      )
      this.group.add(this.shaft, this.racket, this.strings)
    }
    this.ring = new THREE.Mesh(
      new THREE.RingGeometry(0.36, 0.45, 48),
      new THREE.MeshBasicMaterial({
        color: new THREE.Color(color),
        transparent: true,
        opacity: 0.75,
        depthWrite: false,
      }),
    )
    this.ring.position.z = 0.008
    this.group.add(this.ring)
    this.label = textSprite(name, opts.ink ?? '#ffffff', { bg: `${color}cc` })
    this.group.add(this.label)
  }

  set(j: Float32Array, ground: [number, number] | null) {
    const v = this.v
    for (let k = 0; k < 17; k++) v[k].set(j[k * 3], j[k * 3 + 1], j[k * 3 + 2])
    LIMBS.forEach(([a, b, r], i) => placeLimb(this.limbs[i], v[a], v[b], r))
    ;[5, 6, 7, 8, 13, 14].forEach((k, i) => {
      this.joints[i].position.copy(v[k])
      this.joints[i].scale.setScalar(k < 7 ? 0.075 : 0.058)
    })
    // torso: an elliptic cylinder from the hips to the shoulders, wide along the shoulders
    const hip = new THREE.Vector3().addVectors(v[11], v[12]).multiplyScalar(0.5)
    const sho = new THREE.Vector3().addVectors(v[5], v[6]).multiplyScalar(0.5)
    const up = new THREE.Vector3().subVectors(sho, hip)
    const len = up.length()
    if (len > 0.05) {
      up.divideScalar(len)
      const across = new THREE.Vector3().subVectors(v[6], v[5])
      const width = across.length()
      across.addScaledVector(up, -across.dot(up)).normalize()
      const fwd = new THREE.Vector3().crossVectors(across, up)
      const m = new THREE.Matrix4().makeBasis(across, up, fwd)
      this.torso.quaternion.setFromRotationMatrix(m)
      this.torso.position.copy(hip).addScaledVector(up, len * 0.5)
      this.torso.scale.set(Math.max(0.13, width * 0.55), len * 1.08, 0.11)
      this.pelvis.quaternion.copy(this.torso.quaternion)
      this.pelvis.position.copy(hip)
      this.pelvis.scale.set(Math.max(0.15, width * 0.5), 0.12, 0.12)
    }
    // head: between the ears, a little towards the nose
    const head = new THREE.Vector3().addVectors(v[3], v[4]).multiplyScalar(0.35).addScaledVector(v[0], 0.3)
    if (head.distanceTo(sho) > 0.45 || head.z < sho.z) head.copy(sho).addScaledVector(UP, 0.24)
    this.head.position.copy(head)
    this.head.scale.setScalar(0.105)
    placeLimb(this.neck, sho, head, 0.045)
    for (const [i, k] of [
      [0, 15],
      [1, 16],
    ] as const) {
      this.shoes[i].position.set(v[k].x, v[k].y, Math.max(0.04, v[k].z - 0.03))
      this.shoes[i].scale.set(0.07, 0.07, 0.045)
    }
    // racket in the right hand, along the forearm
    const dir = new THREE.Vector3().subVectors(v[10], v[8])
    if (this.shaft && this.racket && this.strings && dir.lengthSq() > 1e-6) {
      dir.normalize()
      const tip = v[10].clone().addScaledVector(dir, 0.42)
      placeLimb(this.shaft, v[10], tip, 0.009)
      const centre = tip.clone().addScaledVector(dir, 0.13)
      let normal = new THREE.Vector3().crossVectors(dir, UP)
      if (normal.lengthSq() < 1e-4) normal = new THREE.Vector3(1, 0, 0)
      normal.normalize()
      const x = new THREE.Vector3().crossVectors(dir, normal)
      const m = new THREE.Matrix4().makeBasis(x, dir, normal)
      for (const r of [this.racket, this.strings]) {
        r.position.copy(centre)
        r.quaternion.setFromRotationMatrix(m)
        r.scale.set(1, 1.3, 1)
      }
    }
    const g = ground ?? [hip.x, hip.y]
    this.ring.position.set(g[0], g[1], 0.008)
    this.label.position.set(head.x, head.y, head.z + 0.36)
  }
}

// ------------------------------------------------------------------ world
export class ReplayWorld {
  readonly renderer: THREE.WebGLRenderer
  readonly scene = new THREE.Scene()
  readonly camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.05, 200)
  readonly controls: OrbitControls
  toggles: Toggles = { names: true, path: false, trails: true, height: true }
  private data: WorldScene | null = null
  private dyn = new THREE.Group()
  private rigs: (PlayerRig | RacketPlayer)[] = []
  private joints: (Float32Array | null)[][] = []
  private tmp: Float32Array[] = []
  private shuttle = new THREE.Group()
  private halo: THREE.Sprite
  private drop: THREE.Line
  private shadow: THREE.Mesh
  private trail: THREE.InstancedMesh
  private paths = new THREE.Group()
  private landings: { mesh: THREE.Group; t: number; until?: number }[] = []
  private hits: { sprite: THREE.Sprite; t: number; pid: number; at?: V3 }[] = []
  private marks: { mesh: THREE.Mesh; t: number }[] = []
  /** sizes of what flies: a shuttle, or a volleyball */
  private size = { halo: 0.32, shadow: 0.06, trail: 0.022, tube: 0.012, tubeLight: 0.009 }
  private tint = SHUTTLE
  private anim: {
    p0: THREE.Vector3
    t0: THREE.Vector3
    p1: THREE.Vector3
    t1: THREE.Vector3
    fov0: number
    fov1: number
    start: number
  } | null = null
  view: ViewKey = 'video'

  constructor(
    canvas: HTMLCanvasElement,
    private labels: Labels,
    private venue: Venue = BADMINTON,
  ) {
    const volleyball = venue.sport === 'volleyball'
    const tennis = venue.sport === 'tennis'
    if (tennis) this.size = { halo: 0.42, shadow: 0.07, trail: 0.034, tube: 0.02, tubeLight: 0.014 }
    if (volleyball) {
      this.size = { halo: 0.62, shadow: 0.12, trail: 0.06, tube: 0.022, tubeLight: 0.016 }
      this.tint = BALL
    }
    THREE.Object3D.DEFAULT_UP.set(0, 0, 1)
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true })
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1))
    this.renderer.shadowMap.enabled = true
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping
    this.camera.up.set(0, 0, 1)
    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.enableDamping = true
    this.controls.maxDistance = 60
    this.controls.addEventListener('start', () => (this.anim = null))
    this.scene.background = new THREE.Color('#0c141c')
    this.scene.fog = new THREE.Fog('#0c141c', 35, 80)
    if (volleyball) this.buildVolleyballHall()
    else if (tennis) buildTennisCourt(this.scene)
    else this.buildHall()
    this.scene.add(this.dyn)

    // shuttle: cork + skirt, a halo so it stays visible from far, shadow and drop line
    if (volleyball) {
      // a volleyball instead: 21 cm across, its yellow and blue panels
      const ball = new THREE.Mesh(
        new THREE.SphereGeometry(0.105, 24, 18),
        new THREE.MeshStandardMaterial({
          map: stripes(['#ffd84a', '#2456c7', '#ffd84a', '#f4f4f4', '#2456c7', '#ffd84a']),
          roughness: 0.55,
          emissive: '#332b0a',
        }),
      )
      ball.rotation.set(0.6, 0.3, 0)
      ball.castShadow = true
      this.shuttle.add(ball)
    } else if (tennis) {
      const ball = new THREE.Mesh(
        new THREE.SphereGeometry(TENNIS_BALL, 20, 14),
        new THREE.MeshStandardMaterial({ color: '#d9f03a', roughness: 0.9, emissive: '#4a5410' }),
      )
      ball.castShadow = true
      this.shuttle.add(ball)
    } else {
      const cork = new THREE.Mesh(
        new THREE.SphereGeometry(0.03, 16, 12),
        new THREE.MeshStandardMaterial({ color: '#ffffff', emissive: '#555555' }),
      )
      const skirt = new THREE.Mesh(
        new THREE.ConeGeometry(0.034, 0.07, 14, 1, true),
        new THREE.MeshStandardMaterial({ color: '#ffffff', side: THREE.DoubleSide, transparent: true, opacity: 0.9 }),
      )
      skirt.name = 'skirt'
      cork.castShadow = skirt.castShadow = true
      this.shuttle.add(cork, skirt)
    }
    const haloTex = (() => {
      const c = document.createElement('canvas')
      c.width = c.height = 64
      const x = c.getContext('2d')!
      const g = x.createRadialGradient(32, 32, 2, 32, 32, 32)
      g.addColorStop(0, 'rgba(255,255,255,0.9)')
      g.addColorStop(0.35, 'rgba(255,255,255,0.35)')
      g.addColorStop(1, 'rgba(255,255,255,0)')
      x.fillStyle = g
      x.fillRect(0, 0, 64, 64)
      return new THREE.CanvasTexture(c)
    })()
    this.halo = new THREE.Sprite(
      new THREE.SpriteMaterial({ map: haloTex, color: this.tint, transparent: true, depthWrite: false }),
    )
    this.halo.scale.set(this.size.halo, this.size.halo, 1)
    this.shuttle.add(this.halo)
    this.drop = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineDashedMaterial({
        color: this.tint,
        dashSize: 0.08,
        gapSize: 0.06,
        transparent: true,
        opacity: 0.8,
      }),
    )
    this.shadow = new THREE.Mesh(
      new THREE.CircleGeometry(this.size.shadow, 20),
      new THREE.MeshBasicMaterial({ color: '#000000', transparent: true, opacity: 0.45, depthWrite: false }),
    )
    this.trail = new THREE.InstancedMesh(
      new THREE.SphereGeometry(1, 8, 6),
      new THREE.MeshBasicMaterial({ color: this.tint, transparent: true, opacity: 0.75 }),
      24,
    )
    this.trail.frustumCulled = false
    this.scene.add(this.shuttle, this.drop, this.shadow, this.trail, this.paths)
  }

  // -------------------------------------------------------------- static scene
  private buildHall() {
    const s = this.scene
    s.add(new THREE.HemisphereLight('#e8f1ff', '#3b2a1c', 1.1))
    s.add(new THREE.AmbientLight('#ffffff', 0.25))
    const sun = new THREE.DirectionalLight('#ffffff', 2.2)
    sun.position.set(11, -5, 16)
    sun.target.position.set(3.05, 6.7, 0)
    sun.castShadow = true
    sun.shadow.mapSize.set(2048, 2048)
    Object.assign(sun.shadow.camera, { left: -14, right: 14, top: 14, bottom: -14, near: 1, far: 50 })
    sun.shadow.bias = -0.0005
    s.add(sun, sun.target)

    // wooden floor with planks
    const planks = document.createElement('canvas')
    planks.width = 256
    planks.height = 256
    const px = planks.getContext('2d')!
    for (let i = 0; i < 8; i++) {
      px.fillStyle = i % 2 ? '#9b6a3f' : '#a3724a'
      px.fillRect(0, i * 32, 256, 32)
      px.fillStyle = 'rgba(60,35,15,0.35)'
      px.fillRect(0, i * 32, 256, 1)
      px.fillRect((i * 97) % 256, i * 32, 1, 32)
    }
    const tex = new THREE.CanvasTexture(planks)
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping
    tex.repeat.set(12, 12)
    tex.colorSpace = THREE.SRGBColorSpace
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(60, 60),
      new THREE.MeshStandardMaterial({ map: tex, roughness: 0.8 }),
    )
    floor.position.set(3.05, 6.7, 0)
    floor.receiveShadow = true
    s.add(floor)
    const mat = new THREE.Mesh(
      new THREE.PlaneGeometry(6.1 + 3.4, 13.4 + 3.4),
      new THREE.MeshStandardMaterial({ color: '#1c6d47', roughness: 0.9 }),
    )
    mat.position.set(3.05, 6.7, 0.003)
    mat.receiveShadow = true
    s.add(mat)
    // painted lines
    const W = 6.1
    const L = 13.4
    const lineMat = new THREE.MeshStandardMaterial({ color: '#f2f6f2', roughness: 0.7 })
    const line = (x0: number, y0: number, x1: number, y1: number) => {
      const len = Math.hypot(x1 - x0, y1 - y0)
      const m = new THREE.Mesh(new THREE.PlaneGeometry(len + 0.04, 0.04), lineMat)
      m.position.set((x0 + x1) / 2, (y0 + y1) / 2, 0.006)
      m.rotation.z = Math.atan2(y1 - y0, x1 - x0)
      m.receiveShadow = true
      s.add(m)
    }
    for (const x of [0, 0.46, W - 0.46, W]) line(x, 0, x, L)
    for (const y of [0, 0.76, 6.7 - 1.98, 6.7 + 1.98, L - 0.76, L]) line(0, y, W, y)
    line(W / 2, 0, W / 2, 6.7 - 1.98)
    line(W / 2, 6.7 + 1.98, W / 2, L)
    // net: posts, mesh, white tape
    const postMat = new THREE.MeshStandardMaterial({ color: '#1b3a8a', roughness: 0.4 })
    for (const x of [-0.02, W + 0.02]) {
      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 1.55, 12), postMat)
      post.rotation.x = Math.PI / 2
      post.position.set(x, 6.7, 0.775)
      post.castShadow = true
      s.add(post)
    }
    const grid = document.createElement('canvas')
    grid.width = grid.height = 32
    const gx = grid.getContext('2d')!
    gx.strokeStyle = 'rgba(20,20,24,0.85)'
    gx.lineWidth = 3
    gx.strokeRect(0, 0, 32, 32)
    const gt = new THREE.CanvasTexture(grid)
    gt.wrapS = gt.wrapT = THREE.RepeatWrapping
    gt.repeat.set(6.1 / 0.06, 0.76 / 0.06)
    const net = new THREE.Mesh(
      new THREE.PlaneGeometry(W, 0.76),
      new THREE.MeshBasicMaterial({ map: gt, transparent: true, side: THREE.DoubleSide, depthWrite: false }),
    )
    net.rotation.x = Math.PI / 2
    net.position.set(W / 2, 6.7, 1.55 - 0.38)
    s.add(net)
    const tape = new THREE.Mesh(
      new THREE.BoxGeometry(W, 0.012, 0.075),
      new THREE.MeshStandardMaterial({ color: '#ffffff' }),
    )
    tape.position.set(W / 2, 6.7, 1.524)
    tape.castShadow = true
    s.add(tape)
  }

  /** A volleyball court: its free zone, the court and its lines, the net between its posts, the antennas. */
  private buildVolleyballHall() {
    const s = this.scene
    const { width: W, length: L, beach } = this.venue
    const H = this.venue.netHeight ?? 2.43
    const cx = W / 2
    const cy = L / 2
    s.add(new THREE.HemisphereLight('#e8f1ff', beach ? '#6b5a3a' : '#3b2a1c', 1.1))
    s.add(new THREE.AmbientLight('#ffffff', 0.25))
    const sun = new THREE.DirectionalLight('#ffffff', 2.2)
    sun.position.set(cx + 10, cy - 12, 22)
    sun.target.position.set(cx, cy, 0)
    sun.castShadow = true
    sun.shadow.mapSize.set(2048, 2048)
    Object.assign(sun.shadow.camera, { left: -17, right: 17, top: 17, bottom: -17, near: 1, far: 70 })
    sun.shadow.bias = -0.0005
    s.add(sun, sun.target)

    const flat = (w: number, l: number, colour: string, z: number, rough = 0.85) => {
      const m = new THREE.Mesh(
        new THREE.PlaneGeometry(w, l),
        new THREE.MeshStandardMaterial({ color: colour, roughness: rough }),
      )
      m.position.set(cx, cy, z)
      m.receiveShadow = true
      s.add(m)
      return m
    }
    if (beach) flat(90, 90, '#d9c08a', 0, 1)
    else {
      flat(90, 90, '#2a333d', 0, 0.9)
      // the free zone around the court, then the court
      flat(W + 6, L + 10, '#1d5f73', 0.002)
      flat(W, L, '#cf7438', 0.004)
    }
    // lines: 5 cm, painted indoors, bands on the sand
    const lineMat = new THREE.MeshStandardMaterial({ color: beach ? '#1b3a8a' : '#f6f8f6', roughness: 0.7 })
    const T = beach ? 0.07 : 0.05
    const line = (x0: number, y0: number, x1: number, y1: number) => {
      const len = Math.hypot(x1 - x0, y1 - y0)
      const m = new THREE.Mesh(new THREE.PlaneGeometry(len + T, T), lineMat)
      m.position.set((x0 + x1) / 2, (y0 + y1) / 2, 0.007)
      m.rotation.z = Math.atan2(y1 - y0, x1 - x0)
      m.receiveShadow = true
      s.add(m)
    }
    line(0, 0, 0, L)
    line(W, 0, W, L)
    line(0, 0, W, 0)
    line(0, L, W, L)
    if (!beach) {
      line(0, cy, W, cy)
      const a = this.venue.attackLine
      if (a != null && a > 0) {
        line(0, cy - a, W, cy - a)
        line(0, cy + a, W, cy + a)
      }
    }
    // the posts, a metre outside the sidelines
    const POST = 1
    const postMat = new THREE.MeshStandardMaterial({ color: '#1b3a8a', roughness: 0.45 })
    for (const x of [-POST, W + POST]) {
      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 2.55, 14), postMat)
      post.rotation.x = Math.PI / 2
      post.position.set(x, cy, 1.275)
      post.castShadow = true
      s.add(post)
    }
    // the net: a metre tall under its top band, a little wider than the court
    const OVER = 0.25
    const netW = W + 2 * OVER
    const grid = document.createElement('canvas')
    grid.width = grid.height = 32
    const gx = grid.getContext('2d')!
    gx.strokeStyle = 'rgba(16,16,20,0.9)'
    gx.lineWidth = 3
    gx.strokeRect(0, 0, 32, 32)
    const gt = new THREE.CanvasTexture(grid)
    gt.wrapS = gt.wrapT = THREE.RepeatWrapping
    gt.repeat.set(netW / 0.1, 1 / 0.1)
    const net = new THREE.Mesh(
      new THREE.PlaneGeometry(netW, 1),
      new THREE.MeshBasicMaterial({ map: gt, transparent: true, side: THREE.DoubleSide, depthWrite: false }),
    )
    net.rotation.x = Math.PI / 2
    net.position.set(cx, cy, H - 0.5)
    s.add(net)
    const white = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 0.6 })
    const band = (w: number, h: number, x: number, z: number) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(w, 0.014, h), white)
      m.position.set(x, cy, z)
      m.castShadow = true
      s.add(m)
    }
    band(netW, 0.07, cx, H - 0.035) // top band
    band(netW, 0.05, cx, H - 1 + 0.025) // bottom band
    band(0.05, 1, 0, H - 0.5) // side bands, over the sidelines
    band(0.05, 1, W, H - 0.5)
    // cables from the net to the posts
    const cableMat = new THREE.MeshStandardMaterial({ color: '#c9d2da', roughness: 0.5 })
    for (const [x0, x1] of [
      [-POST, -OVER],
      [W + OVER, W + POST],
    ])
      for (const z of [H - 0.02, H - 1 + 0.02]) {
        const cable = new THREE.Mesh(new THREE.BoxGeometry(x1 - x0, 0.01, 0.01), cableMat)
        cable.position.set((x0 + x1) / 2, cy, z)
        s.add(cable)
      }
    // antennas: 1.80 m, red and white, 80 cm above the net, at the outer edge of each side band
    const antennaMat = new THREE.MeshStandardMaterial({ map: stripes(['#e23b3b', '#ffffff'], 9), roughness: 0.5 })
    for (const x of [-0.03, W + 0.03]) {
      const antenna = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 1.8, 8), antennaMat)
      antenna.rotation.x = Math.PI / 2
      antenna.position.set(x, cy, H - 1 + 0.9)
      antenna.castShadow = true
      s.add(antenna)
    }
  }

  // -------------------------------------------------------------- data
  load(data: WorldScene) {
    this.data = data
    this.clearMoment()
    const { sport } = this.venue
    const volleyball = sport === 'volleyball'
    this.joints = data.players.map((p) => resolveJoints(p, data.fps))
    this.rigs = data.players.map((p, k) => {
      const rig =
        sport === 'volleyball'
          ? new PlayerRig(p.name, p.color, { racket: false, ink: inkOn(p.color) })
          : new RacketPlayer(p, this.joints[k], data, textSprite(p.name, '#ffffff', { bg: `${p.color}cc` }), sport)
      this.dyn.add(rig.group)
      return rig
    })
    this.rigs.forEach((rig, k) => {
      // the figure could not be fetched: a mannequin plays instead
      if (rig instanceof RacketPlayer)
        rig.ready.catch(() => {
          if (this.rigs[k] !== rig) return
          this.free(rig.group)
          this.dyn.remove(rig.group)
          this.rigs[k] = new PlayerRig(data.players[k].name, data.players[k].color)
          this.dyn.add(this.rigs[k].group)
        })
    })
    this.tmp = data.players.map(() => new Float32Array(51))
    // shuttle path: measured parts solid, estimated parts lighter
    this.paths.clear()
    let run: THREE.Vector3[] = []
    let runSrc = -1
    const flush = () => {
      if (run.length >= 2) {
        const curve = new THREE.CatmullRomCurve3(run)
        const tube = new THREE.Mesh(
          new THREE.TubeGeometry(
            curve,
            Math.max(8, run.length * 2),
            runSrc === SRC.fit ? this.size.tube : this.size.tubeLight,
            6,
            false,
          ),
          new THREE.MeshBasicMaterial({
            color: this.tint,
            transparent: true,
            opacity: runSrc === SRC.fit ? 0.85 : 0.35,
            depthWrite: false,
          }),
        )
        this.paths.add(tube)
      }
      run = []
    }
    data.shuttle.forEach((p, i) => {
      const src = data.shuttle_src[i] === SRC.fit ? SRC.fit : SRC.plane
      if (!p || data.shuttle_src[i] === SRC.none) {
        flush()
        runSrc = -1
        return
      }
      if (runSrc !== -1 && src !== runSrc) {
        const last = run[run.length - 1]
        flush()
        if (last) run.push(last)
      }
      runSrc = src
      run.push(new THREE.Vector3(p[0], p[1], p[2]))
    })
    flush()
    // landings
    this.landings = []
    for (const r of data.rallies) {
      if (!r.landing) continue
      const good = r.landing_in ?? r.reason === 'winner'
      const col = good ? IN : OUT
      const g = new THREE.Group()
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.22, 0.3, 40),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.9, depthWrite: false }),
      )
      const ring2 = new THREE.Mesh(
        new THREE.RingGeometry(0.55, 0.58, 48),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.6, depthWrite: false }),
      )
      g.add(ring, ring2)
      g.position.set(r.landing[0], r.landing[1], 0.01)
      this.dyn.add(g)
      this.landings.push({ mesh: g, t: (r.landing_t ?? r.end_t) - data.t0 })
    }
    for (const b of data.bounces ?? []) {
      const g = new THREE.Group()
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.1, 0.15, 32),
        new THREE.MeshBasicMaterial({ color: this.tint, transparent: true, opacity: 0.75, depthWrite: false }),
      )
      g.add(ring)
      g.position.set(b.at[0], b.at[1], 0.01)
      this.dyn.add(g)
      this.landings.push({ mesh: g, t: b.t - data.t0, until: b.t - data.t0 + 4 })
    }
    // shot labels
    this.hits = []
    this.marks = []
    for (const h of data.hits) {
      const pl = data.players.find((p) => p.pid === h.pid)
      if (h.at) {
        // where the ball was touched, left in the air from then on
        const dot = new THREE.Mesh(
          new THREE.SphereGeometry(0.07, 14, 10),
          new THREE.MeshBasicMaterial({ color: pl?.color ?? '#ffffff', transparent: true, opacity: 0.85 }),
        )
        dot.position.set(h.at[0], h.at[1], h.at[2])
        dot.visible = false
        this.dyn.add(dot)
        this.marks.push({ mesh: dot, t: h.t - data.t0 })
      }
      if (h.inferred && (!h.shot || h.shot === 'unknown')) continue
      const txt = this.labels.shot(h.shot) + (h.speed_kmh ? `  ${Math.round(h.speed_kmh)} ${this.labels.speed}` : '')
      const bg = pl?.color ?? '#ffffff'
      const sp = textSprite(txt, volleyball ? inkOn(bg) : '#0a1018', { bg, size: 40 })
      sp.visible = false
      this.dyn.add(sp)
      this.hits.push({ sprite: sp, t: h.t - data.t0, pid: h.pid, at: h.at })
    }
  }

  /** what the last moment put in the scene, given back */
  private clearMoment() {
    for (const rig of this.rigs) if (rig instanceof RacketPlayer) rig.dispose()
    this.rigs = []
    this.free(this.dyn)
    this.dyn.clear()
  }

  get duration() {
    return this.data ? (this.data.n - 1) / this.data.fps : 0
  }

  // -------------------------------------------------------------- frame
  update(t: number) {
    const d = this.data
    if (!d) return
    const fi = Math.min(Math.max(0, t * d.fps), d.n - 1)
    const i0 = Math.floor(fi)
    const i1 = Math.min(d.n - 1, i0 + 1)
    const u = fi - i0
    d.players.forEach((p, k) => {
      const rig = this.rigs[k]
      rig.label.visible = this.toggles.names
      const a = this.joints[k][i0]
      const b = this.joints[k][i1]
      const pa = p.pos[i0]
      const pb = p.pos[i1] ?? pa
      const ground: [number, number] | null = pa && pb ? [pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u] : pa
      if (rig instanceof RacketPlayer) {
        rig.show(fi, ground)
        return
      }
      let j: Float32Array | null = null
      if (a && b) j = lerpArr(a, b, u, this.tmp[k])
      else if (a || b) j = (a ?? b) as Float32Array
      else if (ground) j = standingJoints(ground[0], ground[1], (p.end ?? p.side) === 0 ? 1 : -1)
      rig.group.visible = !!j
      if (j) rig.set(j, ground)
    })
    // shuttle
    const s0 = d.shuttle[i0]
    const s1 = d.shuttle[i1]
    const pos =
      s0 && s1
        ? new THREE.Vector3(s0[0] + (s1[0] - s0[0]) * u, s0[1] + (s1[1] - s0[1]) * u, s0[2] + (s1[2] - s0[2]) * u)
        : s0
          ? new THREE.Vector3(...(s0 as V3))
          : null
    this.shuttle.visible = !!pos
    this.shadow.visible = this.drop.visible = !!pos && this.toggles.height && pos.z > 0.05
    if (pos) {
      this.shuttle.position.copy(pos)
      const prev = d.shuttle[Math.max(0, i0 - 2)]
      const vel = prev ? pos.clone().sub(new THREE.Vector3(...(prev as V3))) : new THREE.Vector3()
      const skirt = this.shuttle.getObjectByName('skirt') as THREE.Mesh | undefined
      if (skirt && vel.lengthSq() > 1e-6) {
        vel.normalize()
        skirt.quaternion.setFromUnitVectors(Y, vel.clone().negate())
        skirt.position.copy(vel).multiplyScalar(-0.045)
      }
      this.shadow.position.set(pos.x, pos.y, 0.005)
      const g = this.drop.geometry as THREE.BufferGeometry
      g.setFromPoints([pos, new THREE.Vector3(pos.x, pos.y, 0.005)])
      this.drop.computeLineDistances()
    }
    // comet trail over the last 0.4 s
    const m = new THREE.Matrix4()
    let count = 0
    if (this.toggles.trails) {
      const span = Math.round(0.4 * d.fps)
      for (let k = 1; k <= Math.min(span, 24); k++) {
        const p = d.shuttle[i0 - k]
        if (!p) break
        const r = this.size.trail * (1 - k / (span + 1))
        m.makeScale(r, r, r).setPosition(p[0], p[1], p[2])
        this.trail.setMatrixAt(count++, m)
      }
    }
    this.trail.count = count
    this.trail.instanceMatrix.needsUpdate = true
    this.paths.visible = this.toggles.path
    // a long rally has many bounces: all of them are left with the ball's path, else the last few
    for (const l of this.landings) l.mesh.visible = t >= l.t - 0.02 && (this.toggles.path || t < (l.until ?? Infinity))
    for (const mark of this.marks) mark.mesh.visible = this.toggles.touches !== false && t >= mark.t - 0.02
    for (const h of this.hits) {
      const age = t - h.t
      const on = age >= 0 && age < 1.4
      h.sprite.visible = on
      if (!on) continue
      const k = d.players.findIndex((p) => p.pid === h.pid)
      const head = this.rigs[k]?.label.position
      if (h.at) h.sprite.position.set(h.at[0], h.at[1], h.at[2] + 0.5 + age * 0.15)
      else if (head) h.sprite.position.set(head.x, head.y, head.z + 0.3 + age * 0.15)
      ;(h.sprite.material as THREE.SpriteMaterial).opacity = age < 1 ? 1 : (1.4 - age) / 0.4
    }
  }

  // -------------------------------------------------------------- camera
  setSize(w: number, h: number) {
    this.renderer.setSize(w, h, false)
    this.camera.aspect = w / Math.max(1, h)
    this.camera.updateProjectionMatrix()
  }

  private preset(key: ViewKey): { pos: THREE.Vector3; target: THREE.Vector3; fov: number } {
    const c = this.data?.camera
    if (key === 'video' && c) {
      return { pos: new THREE.Vector3(...c.position), target: new THREE.Vector3(...c.target), fov: c.fov }
    }
    if (this.venue.sport === 'tennis') return tennisView(key === 'video' ? 'tvA' : key)
    if (this.venue.sport === 'volleyball') {
      // the same four views, placed from the size of the court
      const { width: W, length: L } = this.venue
      const cx = W / 2
      const cy = L / 2
      const back = L * 0.62
      switch (key) {
        case 'tvB':
          return { pos: new THREE.Vector3(cx, L + back, 8.5), target: new THREE.Vector3(cx, cy - 1, 0.8), fov: 42 }
        case 'side':
          return { pos: new THREE.Vector3(W + 14, cy, 7), target: new THREE.Vector3(cx, cy, 1), fov: 45 }
        case 'top':
          return { pos: new THREE.Vector3(cx, cy - 0.02, L + 11), target: new THREE.Vector3(cx, cy, 0), fov: 45 }
        default:
          return { pos: new THREE.Vector3(cx, -back, 8.5), target: new THREE.Vector3(cx, cy + 1, 0.8), fov: 42 }
      }
    }
    switch (key) {
      case 'tvB':
        return { pos: new THREE.Vector3(3.05, 21.5, 6.8), target: new THREE.Vector3(3.05, 5.8, 0), fov: 42 }
      case 'side':
        return { pos: new THREE.Vector3(15.5, 6.7, 6.5), target: new THREE.Vector3(3.05, 6.7, 0.4), fov: 45 }
      case 'top':
        return { pos: new THREE.Vector3(3.05, 6.68, 21), target: new THREE.Vector3(3.05, 6.7, 0), fov: 45 }
      default:
        return { pos: new THREE.Vector3(3.05, -8.1, 6.8), target: new THREE.Vector3(3.05, 7.6, 0), fov: 42 }
    }
  }

  setView(key: ViewKey, animate = true) {
    this.view = key
    const p = this.preset(key)
    if (!animate) {
      this.camera.position.copy(p.pos)
      this.controls.target.copy(p.target)
      this.camera.fov = p.fov
      this.camera.updateProjectionMatrix()
      this.controls.update()
      return
    }
    this.anim = {
      p0: this.camera.position.clone(),
      t0: this.controls.target.clone(),
      p1: p.pos,
      t1: p.target,
      fov0: this.camera.fov,
      fov1: p.fov,
      start: performance.now(),
    }
  }

  render() {
    if (this.anim) {
      const a = this.anim
      const u = Math.min(1, (performance.now() - a.start) / 700)
      const e = u * u * (3 - 2 * u)
      this.camera.position.lerpVectors(a.p0, a.p1, e)
      this.controls.target.lerpVectors(a.t0, a.t1, e)
      this.camera.fov = a.fov0 + (a.fov1 - a.fov0) * e
      this.camera.updateProjectionMatrix()
      if (u >= 1) this.anim = null
    }
    this.controls.update()
    this.renderer.render(this.scene, this.camera)
  }

  /**
   * The current view with a caption bar under it, drawn on a 2D canvas: a capture, or one
   * picture of a recorded video. `paint` adds a drawing over the view (it gets the size of
   * the view, without the bar). `keepSize` keeps the canvas as it is (a video cannot
   * change size while it is recorded) and scales the picture to it.
   */
  compose(
    c: HTMLCanvasElement,
    lines: string[],
    paint?: (x: CanvasRenderingContext2D, w: number, h: number) => void,
    keepSize = false,
  ) {
    const src = this.renderer.domElement
    if (!keepSize || !c.width || !c.height) {
      // even sizes: video encoders need them
      c.width = src.width - (src.width % 2)
      c.height = Math.round(src.height * 1.075) & ~1
    }
    const h = Math.round(c.height / 1.075)
    const bar = c.height - h
    const x = c.getContext('2d')!
    x.drawImage(src, 0, 0, c.width, h)
    paint?.(x, c.width, h)
    x.fillStyle = '#0a121a'
    x.fillRect(0, h, c.width, bar)
    x.fillStyle = '#4fd8ff'
    x.fillRect(0, h, c.width, Math.max(2, bar * 0.06))
    const fs = Math.round(bar * 0.38)
    x.font = `700 ${fs}px Bahnschrift, 'Segoe UI', sans-serif`
    x.textBaseline = 'middle'
    x.textAlign = 'left'
    x.fillStyle = '#e8eef4'
    x.fillText(lines.join('   ·   '), bar * 0.4, h + bar / 2)
    x.textAlign = 'right'
    x.fillStyle = '#5cf2a6'
    x.fillText('NitoMatch', c.width - bar * 0.4, h + bar / 2)
  }

  /** PNG of the current view with a caption bar (for coaches' notes), with an optional drawing */
  snapshot(lines: string[], paint?: (x: CanvasRenderingContext2D, w: number, h: number) => void): Promise<Blob | null> {
    this.render()
    const c = document.createElement('canvas')
    this.compose(c, lines, paint)
    return new Promise((ok) => c.toBlob(ok, 'image/png'))
  }

  dispose() {
    this.controls.dispose()
    this.clearMoment()
    void release()
    this.free(this.scene)
    this.renderer.dispose()
  }
  private free(root: THREE.Object3D) {
    root.traverse((o) => {
      const m = o as THREE.Mesh
      if (m.userData.shared) return // the figure: its shapes are every player's, the rest is given back by the player
      if (m.geometry && m.geometry !== CYL && m.geometry !== SPH) m.geometry.dispose()
      const mat = m.material as THREE.Material | THREE.Material[] | undefined
      for (const x of Array.isArray(mat) ? mat : mat ? [mat] : []) {
        ;(x as THREE.MeshBasicMaterial).map?.dispose()
        x.dispose()
      }
    })
  }
}
