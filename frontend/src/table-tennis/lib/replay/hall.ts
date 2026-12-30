// The hall: the floor and its surrounds, the stands in the dark, the lamps, the table with its net. True sizes: the
// table and the net of the rules, a playing area of 14 x 7 metres closed by surrounds 75 cm high.
import * as THREE from 'three'
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js'
import { HEIGHT, LENGTH, NET_H, NET_Y, POST_OUT, WIDTH } from '../table'
import { FONT, picture } from '../../../lib/figure/canvas'

const FLOOR = -HEIGHT
const [MID_X, MID_Y] = [WIDTH / 2, NET_Y]
const AREA = { across: 7, along: 14, high: 0.75 }

/** what never moves drawn in as few times as it has materials: the graphics card is asked less often */
function still(parts: THREE.Mesh[]): THREE.Mesh[] {
  const alike = new Map<string, THREE.Mesh[]>()
  for (const m of parts) {
    const key = `${(m.material as THREE.Material).uuid} ${m.castShadow} ${m.receiveShadow} ${m.renderOrder}`
    alike.set(key, [...(alike.get(key) ?? []), m])
  }
  return [...alike.values()].map((same) => {
    const [first] = same
    const all = same.map((m) => {
      m.updateMatrix()
      return m.geometry.applyMatrix4(m.matrix)
    })
    const out = new THREE.Mesh(mergeGeometries(all), first.material)
    out.castShadow = first.castShadow
    out.receiveShadow = first.receiveShadow
    out.renderOrder = first.renderOrder
    for (const g of all) g.dispose()
    return out
  })
}

/** the lamps as everything shiny sees them: a dark room with bright panels above */
export function lamps(renderer: THREE.WebGLRenderer): THREE.Texture {
  const room = new THREE.Scene()
  const box = (w: number, d: number, h: number, x: number, y: number, z: number, color: string, k: number) => {
    const m = new THREE.Mesh(
      new THREE.BoxGeometry(w, d, h),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(k), side: THREE.DoubleSide }),
    )
    m.position.set(x, y, z)
    room.add(m)
  }
  box(30, 30, 14, 0, 0, 4, '#1a2938', 1)
  box(30, 30, 0.1, 0, 0, -2.4, '#20303d', 1)
  for (const y of [-7, 0, 7]) for (const x of [-3.4, 3.4]) box(1.1, 4.6, 0.1, x, y, 7, '#f4f8ff', 11)
  box(0.1, 18, 1.2, -13, 0, 3, '#3aa7d8', 2.2)
  box(0.1, 18, 1.2, 13, 0, 3, '#ffb873', 1.8)
  const maker = new THREE.PMREMGenerator(renderer)
  const map = maker.fromScene(room, 0.03).texture
  maker.dispose()
  room.traverse((o) => {
    const m = o as THREE.Mesh
    m.geometry?.dispose()
    ;(m.material as THREE.Material | undefined)?.dispose()
  })
  return map
}

export function lights(): THREE.Object3D[] {
  const sky = new THREE.HemisphereLight('#dcebff', '#2a2f3a', 0.55)
  sky.position.set(0, 0, 1)
  const key = new THREE.DirectionalLight('#fff6ea', 2.5)
  key.position.set(MID_X + 2.6, MID_Y - 1.6, 7)
  key.target.position.set(MID_X, MID_Y, FLOOR)
  key.castShadow = true
  key.shadow.mapSize.set(2048, 2048)
  Object.assign(key.shadow.camera, { left: -3.6, right: 3.6, top: 5.2, bottom: -5.2, near: 2, far: 12 })
  key.shadow.camera.up.set(0, 1, 0)
  key.shadow.bias = -0.0003
  key.shadow.normalBias = 0.012
  key.shadow.radius = 3.5
  // from behind on both sides: they draw the players' outlines against the dark
  const cold = new THREE.DirectionalLight('#8fd0ff', 1.25)
  cold.position.set(MID_X - 7, MID_Y + 5, 3.4)
  cold.target = key.target
  const warm = new THREE.DirectionalLight('#ffd2a0', 0.85)
  warm.position.set(MID_X + 7, MID_Y + 6, 3)
  warm.target = key.target
  return [sky, key, key.target, cold, warm]
}

function floor(): THREE.Object3D[] {
  const size = 1024
  // the sheets of the floor, with their joints, and a lighter pool of light in the middle
  const map = picture(size, size * 2, (x) => {
    x.fillStyle = '#5b1722'
    x.fillRect(0, 0, size, size * 2)
    const g = x.createRadialGradient(size / 2, size, size * 0.1, size / 2, size, size * 1.05)
    g.addColorStop(0, 'rgba(255,150,130,0.13)')
    g.addColorStop(0.55, 'rgba(255,150,130,0.02)')
    g.addColorStop(1, 'rgba(14,4,12,0.62)')
    x.fillStyle = g
    x.fillRect(0, 0, size, size * 2)
    x.fillStyle = 'rgba(20,4,10,0.22)'
    for (let i = 1; i < 5; i++) x.fillRect((i * size) / 5, 0, 2, size * 2)
  })
  const area = new THREE.Mesh(
    new THREE.PlaneGeometry(AREA.across, AREA.along),
    new THREE.MeshStandardMaterial({ map, roughness: 0.88, envMapIntensity: 0.4 }),
  )
  area.position.set(MID_X, MID_Y, FLOOR)
  area.receiveShadow = true
  const around = new THREE.Mesh(
    new THREE.PlaneGeometry(60, 60),
    new THREE.MeshStandardMaterial({ color: '#0d151e', roughness: 0.8, envMapIntensity: 0.35 }),
  )
  around.position.set(MID_X, MID_Y, FLOOR - 0.01)
  return [area, around]
}

/** a side of the hall: its surrounds and its stand, left out of the picture when the camera is behind them */
export class Side {
  readonly group = new THREE.Group()
  /** `angle`: where it is from the table; `away`: how far its surrounds are; `long`: how wide */
  constructor(
    private angle: number,
    private away: number,
    long: number,
    look: Look,
  ) {
    this.group.position.set(MID_X, MID_Y, FLOOR)
    this.group.rotation.z = angle
    this.group.add(surround(away, long, look), ...stand(away + 1.4, long + 3.5, look))
  }
  hideFrom(camera: THREE.Vector3) {
    const out = (camera.x - MID_X) * Math.cos(this.angle) + (camera.y - MID_Y) * Math.sin(this.angle)
    this.group.visible = out < this.away - 0.15
  }
}
interface Look {
  cloth: THREE.Material
  plain: THREE.Material
  concrete: THREE.Material
  seat: THREE.Material
}

export function sides(): Side[] {
  const map = picture(932, 300, (x) => {
    const g = x.createLinearGradient(0, 0, 0, 300)
    g.addColorStop(0, '#16283a')
    g.addColorStop(1, '#0d1824')
    x.fillStyle = g
    x.fillRect(0, 0, 932, 300)
    x.fillStyle = '#4fd8ff'
    x.fillRect(0, 0, 932, 6)
    x.font = `700 74px ${FONT}`
    x.textBaseline = 'middle'
    const from = 466 - x.measureText('NITOMATCH').width / 2
    x.fillStyle = 'rgba(232,238,244,0.62)'
    x.fillText('NITO', from, 160)
    x.fillStyle = 'rgba(79,216,255,0.62)'
    x.fillText('MATCH', from + x.measureText('NITO').width, 160)
  })
  const look: Look = {
    cloth: new THREE.MeshStandardMaterial({ map, roughness: 0.75, envMapIntensity: 0.5 }),
    plain: new THREE.MeshStandardMaterial({ color: '#101c28', roughness: 0.8 }),
    concrete: new THREE.MeshStandardMaterial({ color: '#0c141d', roughness: 0.95, envMapIntensity: 0.3 }),
    seat: new THREE.MeshStandardMaterial({ roughness: 0.6, envMapIntensity: 0.5 }),
  }
  const [x, y] = [AREA.across / 2, AREA.along / 2]
  return [
    new Side(0, x, AREA.along, look),
    new Side(Math.PI, x, AREA.along, look),
    new Side(Math.PI / 2, y, AREA.across, look),
    new Side(-Math.PI / 2, y, AREA.across, look),
  ]
}

/** the panels that close the playing area, `away` along x, their picture towards the table */
function surround(away: number, long: number, { cloth, plain }: Look): THREE.Object3D {
  const n = Math.round(long / 2.33)
  const wide = long / n - 0.03
  const panel = new THREE.BoxGeometry(0.035, wide, AREA.high)
  // the side of the box that looks at the table has its picture lying down
  const [uv, at] = [panel.getAttribute('uv'), panel.getAttribute('position')]
  for (let i = 4; i < 8; i++) uv.setXY(i, 0.5 - at.getY(i) / wide, at.getZ(i) / AREA.high + 0.5)
  const all = new THREE.InstancedMesh(panel, [plain, cloth, plain, plain, plain, plain], n)
  const m = new THREE.Matrix4()
  for (let i = 0; i < n; i++) all.setMatrixAt(i, m.makeTranslation(away, ((i + 0.5) / n - 0.5) * long, AREA.high / 2))
  all.receiveShadow = true
  all.frustumCulled = false
  return all
}

/** rows of empty seats that vanish in the dark */
function stand(away: number, long: number, { concrete, seat }: Look): THREE.Object3D[] {
  const steps: THREE.Mesh[] = []
  const places: [number, number, number][] = []
  for (let r = 0; r < 6; r++) {
    const [x, z] = [away + r * 0.85, 0.3 + r * 0.42]
    const step = new THREE.Mesh(new THREE.BoxGeometry(0.85, long, z), concrete)
    step.position.set(x, 0, z / 2)
    steps.push(step)
    const n = Math.floor(long / 0.55)
    for (let i = 0; i < n; i++) places.push([x + 0.05, (i - (n - 1) / 2) * 0.55, z])
  }
  const shape = mergeGeometries([
    new THREE.BoxGeometry(0.4, 0.44, 0.05).translate(-0.05, 0, 0.36),
    new THREE.BoxGeometry(0.05, 0.44, 0.42).rotateY(0.16).translate(0.18, 0, 0.58),
    new THREE.BoxGeometry(0.06, 0.06, 0.34).translate(0.06, 0, 0.17),
  ])
  const all = new THREE.InstancedMesh(shape, seat, places.length)
  const m = new THREE.Matrix4()
  places.forEach((p, i) => {
    all.setMatrixAt(i, m.makeTranslation(...p))
    all.setColorAt(i, SEATS[(i * 7 + (i >> 4) * 3) % SEATS.length])
  })
  all.frustumCulled = false
  return [...still(steps), all]
}
const SEATS = ['#1d3b54', '#1b3247', '#234a63', '#183044'].map((c) => new THREE.Color(c))

/** the rows of lamps over the table, seen from low cameras */
function ceiling(): THREE.Mesh[] {
  const bright = new THREE.MeshBasicMaterial({ color: '#eef5ff', toneMapped: false, fog: false })
  const dark = new THREE.MeshStandardMaterial({ color: '#0c131b', roughness: 0.9 })
  return [-1, 1].flatMap((s) => {
    const beam = new THREE.Mesh(new THREE.BoxGeometry(0.16, 15, 0.16), dark)
    beam.position.set(MID_X + s * 3.4, MID_Y, 5.3)
    const tubes = [-5.2, -1.75, 1.75, 5.2].map((y) => {
      const lamp = new THREE.Mesh(new THREE.BoxGeometry(0.34, 2.1, 0.05), bright)
      lamp.position.set(MID_X + s * 3.4, MID_Y + y, 5.18)
      return lamp
    })
    return [beam, ...tubes]
  })
}

function table(): THREE.Mesh[] {
  const out: THREE.Mesh[] = []
  const add = (g: THREE.BufferGeometry, m: THREE.Material, x: number, y: number, z: number) => {
    const mesh = new THREE.Mesh(g, m)
    mesh.position.set(x, y, z)
    mesh.castShadow = mesh.receiveShadow = true
    out.push(mesh)
    return mesh
  }
  const steel = new THREE.MeshStandardMaterial({ color: '#2a323c', roughness: 0.38, metalness: 0.75 })
  const edge = new THREE.MeshStandardMaterial({ color: '#0b3c70', roughness: 0.5 })
  // the lines are part of the top's picture: 2 cm on the edges, 3 mm in the middle
  const px = 1024 / WIDTH
  const paint = picture(1024, Math.round(LENGTH * px), (x) => {
    const [w, h] = [1024, Math.round(LENGTH * px)]
    x.fillStyle = '#0f5ba8'
    x.fillRect(0, 0, w, h)
    x.fillStyle = '#f6f9fb'
    const l = 0.02 * px
    x.fillRect(0, 0, l, h)
    x.fillRect(w - l, 0, l, h)
    x.fillRect(0, 0, w, l)
    x.fillRect(0, h - l, w, l)
    x.fillRect(w / 2 - 0.0017 * px, 0, 0.0034 * px, h)
  })
  paint.anisotropy = 16
  add(new THREE.BoxGeometry(WIDTH, LENGTH, 0.025), edge, MID_X, MID_Y, -0.0126)
  const top = add(
    new THREE.PlaneGeometry(WIDTH, LENGTH),
    new THREE.MeshStandardMaterial({ map: paint, roughness: 0.42, envMapIntensity: 0.75 }),
    MID_X,
    MID_Y,
    0,
  )
  top.castShadow = false
  // the frame under the top, set back from its edges, and two trestles on wheels
  for (const x of [0.09, WIDTH - 0.09]) add(new THREE.BoxGeometry(0.025, LENGTH - 0.2, 0.05), steel, x, MID_Y, -0.05)
  for (const y of [0.1, NET_Y - 0.03, NET_Y + 0.03, LENGTH - 0.1])
    add(new THREE.BoxGeometry(WIDTH - 0.18, 0.025, 0.05), steel, MID_X, y, -0.05)
  const tube = (a: THREE.Vector3, b: THREE.Vector3, r: number) => {
    const m = add(new THREE.CylinderGeometry(r, r, a.distanceTo(b), 14), steel, 0, 0, 0)
    m.position.copy(a).add(b).multiplyScalar(0.5)
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize())
  }
  const rubber = new THREE.MeshStandardMaterial({ color: '#11151a', roughness: 0.8 })
  const P = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z)
  for (const s of [-1, 1]) {
    const [near, far] = [MID_Y + s * 0.36, MID_Y + s * 0.95]
    for (const x of [0.24, WIDTH - 0.24]) {
      tube(P(x, far, -0.06), P(x, far, FLOOR + 0.07), 0.021)
      tube(P(x, near, FLOOR + 0.1), P(x, far, FLOOR + 0.1), 0.017)
      tube(P(x, near, FLOOR + 0.1), P(x, far - s * 0.12, -0.06), 0.014)
      for (const y of [near, far])
        add(new THREE.CylinderGeometry(0.05, 0.05, 0.028, 20).rotateZ(Math.PI / 2), rubber, x, y, FLOOR + 0.05)
    }
    tube(P(0.24, far, FLOOR + 0.32), P(WIDTH - 0.24, far, FLOOR + 0.32), 0.014)
    tube(P(0.24, near, FLOOR + 0.1), P(WIDTH - 0.24, near, FLOOR + 0.1), 0.014)
  }
  out.push(...net(steel))
  return out
}

function net(steel: THREE.Material): THREE.Mesh[] {
  const wide = WIDTH + 2 * POST_OUT
  const mesh = picture(64, 64, (x) => {
    x.clearRect(0, 0, 64, 64)
    x.strokeStyle = 'rgba(16,24,32,1)'
    x.lineWidth = 11
    x.strokeRect(0, 0, 64, 64)
  })
  mesh.wrapS = mesh.wrapT = THREE.RepeatWrapping
  mesh.repeat.set(wide / 0.0125, NET_H / 0.0125)
  const threads = new THREE.Mesh(
    new THREE.PlaneGeometry(wide, NET_H - 0.012).rotateX(Math.PI / 2),
    new THREE.MeshStandardMaterial({ map: mesh, transparent: true, side: THREE.DoubleSide, roughness: 0.9 }),
  )
  threads.position.set(MID_X, NET_Y, (NET_H - 0.012) / 2)
  threads.renderOrder = 2
  const white = new THREE.MeshStandardMaterial({ color: '#f4f7fa', roughness: 0.6 })
  const tape = new THREE.Mesh(new THREE.BoxGeometry(wide, 0.007, 0.015), white)
  tape.position.set(MID_X, NET_Y, NET_H - 0.0075)
  tape.castShadow = true
  const posts = [-POST_OUT, WIDTH + POST_OUT].flatMap((x) => {
    const inner = x < 0 ? 0 : WIDTH
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, NET_H + 0.05, 14).rotateX(Math.PI / 2), steel)
    post.position.set(x, NET_Y, (NET_H - 0.05) / 2)
    const clamp = new THREE.Mesh(new THREE.BoxGeometry(POST_OUT + 0.06, 0.05, 0.022), steel)
    clamp.position.set((x + inner) / 2 + (x < 0 ? 0.03 : -0.03), NET_Y, -0.037)
    post.castShadow = clamp.castShadow = true
    return [post, clamp]
  })
  return [threads, tape, ...posts]
}

export const hall = (): THREE.Object3D[] => [...lights(), ...floor(), ...still([...ceiling(), ...table()])]
