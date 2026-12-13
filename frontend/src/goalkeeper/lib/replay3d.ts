/**
 * three.js world of a goalkeeper's 3D replay: the pitch in front of the goal and its lines, the goal and its net,
 * the goalkeeper as a mannequin driven by their 3D points (blue standing, orange on the ground), the ball and its
 * trail, and at each action the shooter's place with the angle they had on the goal. Metres in the goal's frame
 * (x along the goal line, y out on the pitch, z up), as GET /api/goalkeeper/sessions/:id/replay sends them
 * (backend goalkeeper/replay.py). Kept free of Vue: Replay3D.vue drives it.
 */
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'

export type V3 = [number, number, number]

export interface ReplayMoment {
  id: string
  /** seconds from the start of the scene */
  t: number
  strike_t: number | null
  end_t: number
  kind: string
  side: string | null
  outcome: string | null
  /** where the goalkeeper stood and where the ball was struck from, when measured: (x, y) metres */
  keeper: [number, number] | null
  shooter: [number, number] | null
}

export interface ReplayScene {
  version: number
  sport: 'goalkeeper'
  /** seconds of the video at the start of the scene */
  t0: number
  duration: number
  fps: number
  goal: {
    id: string
    width_m: number
    height_m: number
    ball_m: number
    spot_m: number | null
    area_m: [number, number] | null
    box_m: [number, number] | null
    arc_m: number | null
  }
  side: 'behind' | 'front'
  camera: { position: V3; target: V3; up: V3; fov: number; aspect: number }
  /** seconds from the start, one per row */
  t: number[]
  place: ([number, number] | null)[]
  /** 17 points (COCO order) per row, null for a point not seen; null for a row without the goalkeeper */
  joints: ((V3 | null)[] | null)[]
  down: boolean[]
  ball: (V3 | null)[]
  actions: ReplayMoment[]
  quality: { keeper_pct: number; ball_pct: number }
}

export type ViewKey = 'video' | 'behind' | 'shooter' | 'side' | 'top'
export interface Toggles {
  angle: boolean
  trail: boolean
  labels: boolean
}

const STANDING = '#4fd8ff'
const DOWN = '#ffb547'
const ANGLE = '#ffb547'
const UP = new THREE.Vector3(0, 0, 1)
const Y = new THREE.Vector3(0, 1, 0)

// ------------------------------------------------------------------ small helpers
function textSprite(text: string, color: string, bg: string) {
  const size = 40
  const c = document.createElement('canvas')
  const ctx = c.getContext('2d')!
  const font = `700 ${size}px Bahnschrift, 'Segoe UI', system-ui, sans-serif`
  ctx.font = font
  c.width = Math.ceil(ctx.measureText(text).width) + size
  c.height = Math.ceil(size * 1.5)
  ctx.font = font
  ctx.fillStyle = bg
  ctx.beginPath()
  ctx.roundRect(0, 0, c.width, c.height, c.height / 2)
  ctx.fill()
  ctx.fillStyle = color
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(text, c.width / 2, c.height / 2 + 2)
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }))
  const h = 0.24
  s.scale.set((h * c.width) / c.height, h, 1)
  s.renderOrder = 10
  return s
}

/** unit cylinder (radius 1, height 1, along +Y) placed between two points; hidden when one is unknown */
function placeLimb(m: THREE.Mesh, a: THREE.Vector3 | null, b: THREE.Vector3 | null, r: number) {
  if (!a || !b) {
    m.visible = false
    return
  }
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

function flatLine(points: [number, number][], material: THREE.Material, width = 0.06): THREE.Group {
  const g = new THREE.Group()
  for (let k = 1; k < points.length; k++) {
    const [x0, y0] = points[k - 1]
    const [x1, y1] = points[k]
    const len = Math.hypot(x1 - x0, y1 - y0)
    const m = new THREE.Mesh(new THREE.PlaneGeometry(len + width, width), material)
    m.position.set((x0 + x1) / 2, (y0 + y1) / 2, 0.006)
    m.rotation.z = Math.atan2(y1 - y0, x1 - x0)
    m.receiveShadow = true
    g.add(m)
  }
  return g
}

// ------------------------------------------------------------------ the goalkeeper
const CYL = new THREE.CylinderGeometry(1, 1, 1, 12)
const SPH = new THREE.SphereGeometry(1, 16, 12)
const LIMBS: [number, number, number][] = [
  [5, 7, 0.055],
  [7, 9, 0.045],
  [6, 8, 0.055],
  [8, 10, 0.045],
  [11, 13, 0.075],
  [13, 15, 0.055],
  [12, 14, 0.075],
  [14, 16, 0.055],
]
/** a standing body around the middle of the hips (x across, z up), for a point never seen */
const STAND: V3[] = [
  [0, 0, 0.72], [-0.04, 0, 0.75], [0.04, 0, 0.75], [-0.08, 0, 0.72], [0.08, 0, 0.72],
  [-0.2, 0, 0.5], [0.2, 0, 0.5], [-0.3, 0, 0.22], [0.3, 0, 0.22], [-0.34, 0, -0.05], [0.34, 0, -0.05],
  [-0.12, 0, 0], [0.12, 0, 0], [-0.12, 0, -0.45], [0.12, 0, -0.45], [-0.12, 0, -0.88], [0.12, 0, -0.88],
] // prettier-ignore

class KeeperRig {
  group = new THREE.Group()
  private limbs: THREE.Mesh[] = []
  private joints: THREE.Mesh[] = []
  private gloves: THREE.Mesh[] = []
  private torso: THREE.Mesh
  private pelvis: THREE.Mesh
  private neck: THREE.Mesh
  private head: THREE.Mesh
  private shirt: THREE.MeshStandardMaterial
  private shorts: THREE.MeshStandardMaterial
  ring: THREE.Mesh
  head_at = new THREE.Vector3()

  constructor() {
    this.shirt = new THREE.MeshStandardMaterial({ color: STANDING, roughness: 0.55 })
    this.shorts = new THREE.MeshStandardMaterial({ color: '#1d3a4a', roughness: 0.7 })
    const skin = new THREE.MeshStandardMaterial({ color: '#d9a07a', roughness: 0.6 })
    const glove = new THREE.MeshStandardMaterial({ color: '#f4f4f4', roughness: 0.45 })
    LIMBS.forEach(([a]) => {
      const mesh = new THREE.Mesh(CYL, a >= 11 ? this.shorts : this.shirt)
      mesh.castShadow = true
      this.limbs.push(mesh)
      this.group.add(mesh)
    })
    for (let k = 0; k < 6; k++) {
      const mesh = new THREE.Mesh(SPH, k < 4 ? this.shirt : this.shorts)
      mesh.castShadow = true
      this.joints.push(mesh)
      this.group.add(mesh)
    }
    for (let k = 0; k < 2; k++) {
      const mesh = new THREE.Mesh(SPH, glove)
      mesh.castShadow = true
      this.gloves.push(mesh)
      this.group.add(mesh)
    }
    this.torso = new THREE.Mesh(CYL, this.shirt)
    this.pelvis = new THREE.Mesh(SPH, this.shorts)
    this.neck = new THREE.Mesh(CYL, skin)
    this.head = new THREE.Mesh(SPH, skin)
    for (const m of [this.torso, this.pelvis, this.neck, this.head]) {
      m.castShadow = true
      this.group.add(m)
    }
    this.ring = new THREE.Mesh(
      new THREE.RingGeometry(0.3, 0.38, 48),
      new THREE.MeshBasicMaterial({ color: STANDING, transparent: true, opacity: 0.7, depthWrite: false }),
    )
    this.group.add(this.ring)
  }

  set(v: (THREE.Vector3 | null)[], down: boolean, ground: [number, number] | null) {
    const colour = down ? DOWN : STANDING
    this.shirt.color.set(colour)
    ;(this.ring.material as THREE.MeshBasicMaterial).color.set(colour)
    LIMBS.forEach(([a, b, r], i) => placeLimb(this.limbs[i], v[a], v[b], r))
    ;[5, 6, 7, 8, 11, 12].forEach((k, i) => {
      const p = v[k]
      this.joints[i].visible = !!p
      if (p) this.joints[i].position.copy(p)
      this.joints[i].scale.setScalar(k < 7 ? 0.075 : k < 9 ? 0.055 : 0.08)
    })
    ;[9, 10].forEach((k, i) => {
      const p = v[k]
      this.gloves[i].visible = !!p
      if (p) this.gloves[i].position.copy(p)
      this.gloves[i].scale.setScalar(0.075)
    })
    const hip = v[11] && v[12] ? new THREE.Vector3().addVectors(v[11], v[12]).multiplyScalar(0.5) : null
    const sho = v[5] && v[6] ? new THREE.Vector3().addVectors(v[5], v[6]).multiplyScalar(0.5) : null
    if (hip && sho) {
      const up = new THREE.Vector3().subVectors(sho, hip)
      const len = up.length()
      if (len > 0.05) {
        up.divideScalar(len)
        const across = new THREE.Vector3().subVectors(v[6]!, v[5]!)
        const width = across.length()
        across.addScaledVector(up, -across.dot(up))
        if (across.lengthSq() < 1e-6) across.set(1, 0, 0)
        across.normalize()
        const fwd = new THREE.Vector3().crossVectors(across, up)
        const m = new THREE.Matrix4().makeBasis(across, up, fwd)
        this.torso.quaternion.setFromRotationMatrix(m)
        this.torso.position.copy(hip).addScaledVector(up, len * 0.5)
        this.torso.scale.set(Math.max(0.13, width * 0.55), len * 1.08, 0.11)
        this.pelvis.quaternion.copy(this.torso.quaternion)
        this.pelvis.position.copy(hip)
        this.pelvis.scale.set(Math.max(0.15, width * 0.5), 0.12, 0.12)
      }
    }
    this.torso.visible = this.pelvis.visible = !!(hip && sho)
    // the head: between the ears, a little towards the nose; above the shoulders when it cannot be
    const ears = v[3] && v[4] ? new THREE.Vector3().addVectors(v[3], v[4]).multiplyScalar(0.35) : null
    const head = ears && v[0] ? ears.addScaledVector(v[0], 0.3) : (v[0]?.clone() ?? null)
    const top = head && sho && head.distanceTo(sho) < 0.45 ? head : sho ? sho.clone().addScaledVector(UP, 0.24) : head
    this.head.visible = this.neck.visible = !!top
    if (top) {
      this.head.position.copy(top)
      this.head.scale.setScalar(0.105)
      placeLimb(this.neck, sho, top, 0.045)
      this.head_at.copy(top)
    }
    const g = ground ?? (hip ? [hip.x, hip.y] : null)
    this.ring.visible = !!g
    if (g) this.ring.position.set(g[0], g[1], 0.01)
  }
}

/** every point of the goalkeeper on every row: an unseen one where it last was against the hips (or where it is
 * on someone standing); rows without the goalkeeper stay null */
export function resolveJoints(scene: ReplayScene): (THREE.Vector3 | null)[][] {
  const rel: (THREE.Vector3 | null)[] = new Array(17).fill(null)
  return scene.joints.map((row) => {
    if (!row) return new Array(17).fill(null)
    const hips =
      row[11] && row[12]
        ? [(row[11][0] + row[12][0]) / 2, (row[11][1] + row[12][1]) / 2, (row[11][2] + row[12][2]) / 2]
        : null
    return row.map((p, k) => {
      if (p) {
        const v = new THREE.Vector3(...p)
        if (hips) rel[k] = v.clone().sub(new THREE.Vector3(...(hips as V3)))
        return v
      }
      if (!hips) return null
      const r = rel[k] ?? new THREE.Vector3(...STAND[k])
      return new THREE.Vector3(...(hips as V3)).add(r)
    })
  })
}

// ------------------------------------------------------------------ the world
export class GoalkeeperWorld {
  readonly renderer: THREE.WebGLRenderer
  readonly scene = new THREE.Scene()
  readonly camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.05, 200)
  readonly controls: OrbitControls
  toggles: Toggles = { angle: true, trail: true, labels: true }
  view: ViewKey = 'video'
  private data: ReplayScene | null = null
  private pitch = new THREE.Group()
  /** the net's materials: faded when the view looks through the net from behind the goal */
  private nets: THREE.MeshBasicMaterial[] = []
  private dyn = new THREE.Group()
  private keeper = new KeeperRig()
  private joints: (THREE.Vector3 | null)[][] = []
  private ball: THREE.Mesh
  private shadow: THREE.Mesh
  private trail: THREE.InstancedMesh
  private moments: { group: THREE.Group; label: THREE.Sprite; m: ReplayMoment }[] = []
  private anim: {
    p0: THREE.Vector3
    t0: THREE.Vector3
    p1: THREE.Vector3
    t1: THREE.Vector3
    f0: number
    f1: number
    start: number
  } | null = null

  constructor(
    canvas: HTMLCanvasElement,
    private label: (m: ReplayMoment) => string,
  ) {
    THREE.Object3D.DEFAULT_UP.set(0, 0, 1)
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true })
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1))
    this.renderer.shadowMap.enabled = true
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping
    this.camera.up.set(0, 0, 1)
    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.enableDamping = true
    this.controls.maxDistance = 70
    this.controls.addEventListener('start', () => (this.anim = null))
    this.scene.background = new THREE.Color('#0c141c')
    this.scene.fog = new THREE.Fog('#0c141c', 40, 90)
    const s = this.scene
    s.add(new THREE.HemisphereLight('#e8f1ff', '#2a3a1c', 1.1))
    s.add(new THREE.AmbientLight('#ffffff', 0.25))
    const sun = new THREE.DirectionalLight('#ffffff', 2.2)
    sun.position.set(8, 12, 16)
    sun.target.position.set(0, 4, 0)
    sun.castShadow = true
    sun.shadow.mapSize.set(2048, 2048)
    Object.assign(sun.shadow.camera, { left: -16, right: 16, top: 16, bottom: -16, near: 1, far: 60 })
    sun.shadow.bias = -0.0005
    s.add(sun, sun.target, this.pitch, this.dyn)
    this.dyn.add(this.keeper.group)

    this.ball = new THREE.Mesh(
      new THREE.SphereGeometry(1, 24, 16),
      new THREE.MeshStandardMaterial({ color: '#ffffff', emissive: '#333333', roughness: 0.4 }),
    )
    this.ball.castShadow = true
    this.shadow = new THREE.Mesh(
      new THREE.CircleGeometry(1, 24),
      new THREE.MeshBasicMaterial({ color: '#000000', transparent: true, opacity: 0.4, depthWrite: false }),
    )
    this.trail = new THREE.InstancedMesh(
      new THREE.SphereGeometry(1, 8, 6),
      new THREE.MeshBasicMaterial({ color: '#fff36b', transparent: true, opacity: 0.7 }),
      30,
    )
    this.trail.frustumCulled = false
    s.add(this.ball, this.shadow, this.trail)
  }

  // -------------------------------------------------------------- the pitch and the goal
  private buildPitch(goal: ReplayScene['goal']) {
    const g = this.pitch
    g.clear()
    this.nets = []
    const w = goal.width_m / 2
    const h = goal.height_m
    const stripes = document.createElement('canvas')
    stripes.width = stripes.height = 64
    const sx = stripes.getContext('2d')!
    sx.fillStyle = '#2f7a3f'
    sx.fillRect(0, 0, 64, 64)
    sx.fillStyle = '#2a7039'
    sx.fillRect(0, 0, 64, 32)
    const tex = new THREE.CanvasTexture(stripes)
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping
    tex.repeat.set(1, 14)
    tex.colorSpace = THREE.SRGBColorSpace
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(70, 70),
      new THREE.MeshStandardMaterial({ map: tex, roughness: 0.9 }),
    )
    floor.position.set(0, 20, 0)
    floor.receiveShadow = true
    g.add(floor)
    const paint = new THREE.MeshStandardMaterial({ color: '#f2f6f2', roughness: 0.7 })
    const reach = Math.max(goal.box_m?.[1] ?? 0, goal.arc_m ?? 0, 8) + w + 6
    g.add(
      flatLine(
        [
          [-reach, 0],
          [reach, 0],
        ],
        paint,
      ),
    )
    const rect = (depth: number, past: number) =>
      g.add(
        flatLine(
          [
            [-w - past, 0],
            [-w - past, depth],
            [w + past, depth],
            [w + past, 0],
          ],
          paint,
        ),
      )
    if (goal.box_m) rect(goal.box_m[0], goal.box_m[1])
    if (goal.area_m) rect(goal.area_m[0], goal.area_m[1])
    if (goal.arc_m) {
      // futsal: a quarter circle around each post, joined by a straight line as wide as the goal
      const r = goal.arc_m
      const arc: [number, number][] = []
      for (let k = 0; k <= 16; k++) {
        const a = Math.PI - (k / 16) * (Math.PI / 2)
        arc.push([-w + r * Math.cos(a), r * Math.sin(a)])
      }
      for (let k = 0; k <= 16; k++) {
        const a = Math.PI / 2 - (k / 16) * (Math.PI / 2)
        arc.push([w + r * Math.cos(a), r * Math.sin(a)])
      }
      g.add(flatLine(arc, paint))
    }
    if (goal.spot_m) {
      const spot = new THREE.Mesh(new THREE.CircleGeometry(0.11, 20), paint)
      spot.position.set(0, goal.spot_m, 0.007)
      g.add(spot)
    }
    // the goal: posts and bar, the net behind
    const frame = new THREE.MeshStandardMaterial({ color: '#f7f7f7', roughness: 0.35 })
    const r = 0.05
    for (const x of [-w, w]) {
      const post = new THREE.Mesh(CYL, frame)
      placeLimb(post, new THREE.Vector3(x, 0, 0), new THREE.Vector3(x, 0, h), r)
      post.castShadow = true
      g.add(post)
    }
    const bar = new THREE.Mesh(CYL, frame)
    placeLimb(bar, new THREE.Vector3(-w - r, 0, h), new THREE.Vector3(w + r, 0, h), r)
    bar.castShadow = true
    g.add(bar)
    const grid = document.createElement('canvas')
    grid.width = grid.height = 32
    const gx = grid.getContext('2d')!
    gx.strokeStyle = 'rgba(235,240,245,0.75)'
    gx.lineWidth = 2
    gx.strokeRect(0, 0, 32, 32)
    const depth = Math.min(1.5, 0.6 + h * 0.3)
    const net = (width: number, height: number) => {
      const t = new THREE.CanvasTexture(grid)
      t.wrapS = t.wrapT = THREE.RepeatWrapping
      t.repeat.set(width / 0.12, height / 0.12)
      const material = new THREE.MeshBasicMaterial({
        map: t,
        transparent: true,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
      this.nets.push(material)
      return material
    }
    const back = new THREE.Mesh(new THREE.PlaneGeometry(goal.width_m, h), net(goal.width_m, h))
    back.rotation.x = Math.PI / 2
    back.position.set(0, -depth, h / 2)
    const roof = new THREE.Mesh(new THREE.PlaneGeometry(goal.width_m, depth), net(goal.width_m, depth))
    roof.position.set(0, -depth / 2, h)
    g.add(back, roof)
    for (const x of [-w, w]) {
      const side = new THREE.Mesh(new THREE.PlaneGeometry(depth, h), net(depth, h))
      side.rotation.set(Math.PI / 2, Math.PI / 2, 0)
      side.position.set(x, -depth / 2, h / 2)
      g.add(side)
    }
  }

  // -------------------------------------------------------------- data
  load(data: ReplayScene) {
    this.data = data
    this.buildPitch(data.goal)
    this.joints = resolveJoints(data)
    this.ball.scale.setScalar(data.goal.ball_m / 2)
    this.shadow.scale.setScalar(data.goal.ball_m / 2)
    for (const m of this.moments) this.dyn.remove(m.group, m.label)
    this.moments = []
    const w = data.goal.width_m / 2
    for (const m of data.actions) {
      const group = new THREE.Group()
      if (m.shooter) {
        const [x, y] = m.shooter
        const lineMat = new THREE.LineBasicMaterial({ color: ANGLE, transparent: true, opacity: 0.9 })
        const sides = [new THREE.Vector3(-w, 0, 0.02), new THREE.Vector3(x, y, 0.02), new THREE.Vector3(w, 0, 0.02)]
        group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(sides), lineMat))
        const fan = new THREE.Mesh(
          new THREE.BufferGeometry().setFromPoints(sides),
          new THREE.MeshBasicMaterial({
            color: ANGLE,
            transparent: true,
            opacity: 0.12,
            side: THREE.DoubleSide,
            depthWrite: false,
          }),
        )
        group.add(fan)
        const spot = new THREE.Mesh(
          new THREE.RingGeometry(0.18, 0.26, 32),
          new THREE.MeshBasicMaterial({ color: ANGLE, transparent: true, opacity: 0.95, depthWrite: false }),
        )
        spot.position.set(x, y, 0.015)
        group.add(spot)
        if (m.keeper) {
          // where the bisector of the shooter's angle meets the goalkeeper's line
          const bisector = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(x, y, 0.025), new THREE.Vector3(0, 0, 0.025)]),
            new THREE.LineDashedMaterial({
              color: '#ffffff',
              dashSize: 0.2,
              gapSize: 0.15,
              transparent: true,
              opacity: 0.6,
            }),
          )
          bisector.computeLineDistances()
          group.add(bisector)
        }
      }
      group.visible = false
      const label = textSprite(
        this.label(m),
        '#0a1018',
        m.outcome === 'goal' ? '#ff5a5fdd' : m.outcome === 'save' ? '#5cf2a6dd' : '#ffffffcc',
      )
      label.visible = false
      this.dyn.add(group, label)
      this.moments.push({ group, label, m })
    }
  }

  get duration() {
    return this.data?.duration ?? 0
  }

  /** the row before `t` and how far towards the next one */
  private at(t: number): [number, number, number] {
    const times = this.data!.t
    let lo = 0
    let hi = times.length - 1
    if (t <= times[0]) return [0, 0, 0]
    if (t >= times[hi]) return [hi, hi, 0]
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1
      if (times[mid] <= t) lo = mid
      else hi = mid
    }
    const span = times[hi] - times[lo]
    return [lo, hi, span > 0 ? (t - times[lo]) / span : 0]
  }

  // -------------------------------------------------------------- a moment of the scene
  update(t: number) {
    const d = this.data
    if (!d || !d.t.length) return
    const [i0, i1, u] = this.at(t)
    const a = this.joints[i0]
    const b = this.joints[i1]
    // two rows far apart (the goalkeeper unseen in between) are not blended
    const near = d.t[i1] - d.t[i0] < 0.5
    const v = a.map((p, k) => (p && b[k] && near ? p.clone().lerp(b[k]!, u) : (p ?? (near ? b[k] : null))))
    const seen = v.some((p) => p)
    this.keeper.group.visible = seen
    if (seen) {
      const pa = d.place[i0]
      const pb = d.place[i1]
      const ground: [number, number] | null = pa && pb ? [pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u] : pa
      this.keeper.set(v, d.down[u < 0.5 ? i0 : i1], ground)
    }
    // the ball, between two rows where it was seen
    const ba = d.ball[i0]
    const bb = d.ball[i1]
    const ball =
      ba && bb && near
        ? new THREE.Vector3(...ba).lerp(new THREE.Vector3(...bb), u)
        : ba
          ? new THREE.Vector3(...ba)
          : null
    this.ball.visible = this.shadow.visible = !!ball
    if (ball) {
      this.ball.position.copy(ball)
      this.shadow.position.set(ball.x, ball.y, 0.004)
    }
    // its trail over the last 0.4 s
    const m = new THREE.Matrix4()
    let count = 0
    if (this.toggles.trail) {
      for (let k = i0; k >= 0 && count < 30; k--) {
        const age = t - d.t[k]
        if (age > 0.4) break
        const p = d.ball[k]
        if (!p || k === i0) continue
        const r = (d.goal.ball_m / 2) * 0.6 * (1 - age / 0.45)
        m.makeScale(r, r, r).setPosition(p[0], p[1], p[2])
        this.trail.setMatrixAt(count++, m)
      }
    }
    this.trail.count = count
    this.trail.instanceMatrix.needsUpdate = true
    // each action: the shooter's angle from the strike to the end of the move; the name of the last one started
    // above the goalkeeper (one after another, never two on top of each other)
    let named: (typeof this.moments)[number] | null = null
    for (const x of this.moments) {
      const from = x.m.strike_t ?? x.m.t - 0.4
      const on = t >= from - 0.3 && t <= x.m.end_t + 1.2
      x.group.visible = on && this.toggles.angle
      x.label.visible = false
      if (on && t >= x.m.t - 0.1 && (!named || x.m.t >= named.m.t)) named = x
    }
    if (named && this.toggles.labels) {
      named.label.visible = true
      named.label.position.copy(this.keeper.head_at).add(new THREE.Vector3(0, 0, 0.45))
    }
  }

  // -------------------------------------------------------------- the camera
  setSize(w: number, h: number) {
    this.renderer.setSize(w, h, false)
    this.camera.aspect = w / Math.max(1, h)
    this.camera.updateProjectionMatrix()
  }

  /** where each view looks from */
  private preset(key: ViewKey): { pos: THREE.Vector3; target: THREE.Vector3; fov: number } {
    const d = this.data
    const c = d?.camera
    if (key === 'video' && c)
      return { pos: new THREE.Vector3(...c.position), target: new THREE.Vector3(...c.target), fov: c.fov }
    const shooter = d?.actions.find((a) => a.shooter)?.shooter
    switch (key) {
      case 'shooter': {
        const [x, y] = shooter ?? [0, Math.max(6, d?.goal.spot_m ?? 9)]
        const back = new THREE.Vector3(x, y, 0).normalize().multiplyScalar(1.5)
        return { pos: new THREE.Vector3(x + back.x, y + back.y, 1.65), target: new THREE.Vector3(0, 0, 1), fov: 50 }
      }
      case 'side':
        return { pos: new THREE.Vector3(11, 3.5, 3.2), target: new THREE.Vector3(0, 1.5, 0.9), fov: 45 }
      case 'top':
        return { pos: new THREE.Vector3(0, 5.5, 17), target: new THREE.Vector3(0, 5.6, 0), fov: 50 }
      default:
        return { pos: new THREE.Vector3(0, -6.5, 3.4), target: new THREE.Vector3(0, 5, 0.6), fov: 50 }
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
      f0: this.camera.fov,
      f1: p.fov,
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
      this.camera.fov = a.f0 + (a.f1 - a.f0) * e
      this.camera.updateProjectionMatrix()
      if (u >= 1) this.anim = null
    }
    this.controls.update()
    const behind = this.camera.position.y < -0.2
    for (const m of this.nets) m.opacity = behind ? 0.18 : 1
    this.renderer.render(this.scene, this.camera)
  }

  /** the view with a caption bar under it, on a 2D canvas: a capture, or a picture of a recorded video; `paint`
   * adds a drawing over the view; `keepSize` keeps the canvas as it is (a video cannot change size) */
  compose(
    c: HTMLCanvasElement,
    lines: string[],
    paint?: (x: CanvasRenderingContext2D, w: number, h: number) => void,
    keepSize = false,
  ) {
    const src = this.renderer.domElement
    if (!keepSize || !c.width || !c.height) {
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

  snapshot(lines: string[], paint?: (x: CanvasRenderingContext2D, w: number, h: number) => void): Promise<Blob | null> {
    this.render()
    const c = document.createElement('canvas')
    this.compose(c, lines, paint)
    return new Promise((ok) => c.toBlob(ok, 'image/png'))
  }

  dispose() {
    this.controls.dispose()
    this.scene.traverse((o) => {
      const m = o as THREE.Mesh
      if (m.geometry && m.geometry !== CYL && m.geometry !== SPH) m.geometry.dispose()
      const mat = m.material as THREE.Material | THREE.Material[] | undefined
      for (const x of Array.isArray(mat) ? mat : mat ? [mat] : []) {
        ;(x as THREE.MeshBasicMaterial).map?.dispose()
        x.dispose()
      }
    })
    this.renderer.dispose()
  }
}
