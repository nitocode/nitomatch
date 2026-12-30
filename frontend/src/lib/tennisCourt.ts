/**
 * The tennis court of the 3D replay, in the metres of the ITF's rules (tennis/lib/court.ts): x across from the left
 * doubles sideline, y along from the camera's baseline, z up. A hard court under its lamps, screens behind the
 * baselines, the net between its posts with its strap.
 */
import * as THREE from 'three'
import { court } from '../tennis/lib/court'

const { ALLEY, LENGTH, NET_Y, SERVICE_FROM_NET, WIDTH } = court(false)

const POST_OUT = 0.914
const POST_H = 1.07
const CENTRE_H = 0.914
/** the middle of a tennis racket's strings is where its ball comes from: 6.7 cm across */
export const TENNIS_BALL = 0.0335

/** the height of the net's tape: it sags to its middle */
export function netHeight(x: number): number {
  const u = (x - WIDTH / 2) / (WIDTH / 2 + POST_OUT)
  return CENTRE_H + (POST_H - CENTRE_H) * u * u
}

function drawn(w: number, h: number, paint: (x: CanvasRenderingContext2D) => void): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  paint(c.getContext('2d')!)
  const map = new THREE.CanvasTexture(c)
  map.wrapS = map.wrapT = THREE.RepeatWrapping
  map.colorSpace = THREE.SRGBColorSpace
  map.anisotropy = 8
  return map
}

/** the grain of the paint: the same every time */
function grain(color: string): THREE.CanvasTexture {
  let seed = 7
  const any = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  return drawn(256, 256, (x) => {
    x.fillStyle = color
    x.fillRect(0, 0, 256, 256)
    for (let i = 0; i < 5200; i++) {
      x.fillStyle = any() > 0.5 ? 'rgba(255,255,255,0.045)' : 'rgba(0,0,0,0.06)'
      x.fillRect(any() * 256, any() * 256, 1.6, 1.6)
    }
  })
}

export function buildTennisCourt(scene: THREE.Scene) {
  const cx = WIDTH / 2
  const put = <T extends THREE.Object3D>(o: T, x: number, y: number, z: number): T => {
    o.position.set(x, y, z)
    scene.add(o)
    return o
  }
  scene.add(new THREE.HemisphereLight('#e6f0ff', '#25402f', 1.15), new THREE.AmbientLight('#ffffff', 0.25))
  const sun = put(new THREE.DirectionalLight('#fff6e6', 2.3), cx + 14, NET_Y - 15, 26)
  sun.target.position.set(cx, NET_Y, 0)
  sun.castShadow = true
  sun.shadow.mapSize.set(4096, 4096)
  Object.assign(sun.shadow.camera, { left: -21, right: 21, top: 21, bottom: -21, near: 1, far: 80 })
  sun.shadow.bias = -0.0004
  sun.shadow.normalBias = 0.02
  scene.add(sun.target)

  const flat = (w: number, l: number, color: string, z: number) => {
    const map = grain(color)
    map.repeat.set(w / 3, l / 3)
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, l), new THREE.MeshStandardMaterial({ map, roughness: 0.92 }))
    m.receiveShadow = true
    return put(m, cx, NET_Y, z)
  }
  // what is around, the run-off, the court
  const around = new THREE.Mesh(
    new THREE.PlaneGeometry(160, 160),
    new THREE.MeshStandardMaterial({ color: '#16232c', roughness: 1 }),
  )
  put(around, cx, NET_Y, -0.01)
  const [SIDE, BACK] = [4.2, 7]
  flat(WIDTH + 2 * SIDE, LENGTH + 2 * BACK, '#2f6b52', 0)
  flat(WIDTH, LENGTH, '#2b5c9e', 0.003)

  const paint = new THREE.MeshStandardMaterial({ color: '#f4f7f4', roughness: 0.75 })
  /** a line from its outer edge inwards, as the rules measure */
  const box = (x0: number, y0: number, x1: number, y1: number) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(Math.abs(x1 - x0), Math.abs(y1 - y0)), paint)
    m.receiveShadow = true
    put(m, (x0 + x1) / 2, (y0 + y1) / 2, 0.006)
  }
  const [T, B] = [0.05, 0.1]
  for (const x of [0, ALLEY]) {
    box(x, 0, x + T, LENGTH)
    box(WIDTH - x - T, 0, WIDTH - x, LENGTH)
  }
  box(0, 0, WIDTH, B)
  box(0, LENGTH - B, WIDTH, LENGTH)
  for (const y of [NET_Y - SERVICE_FROM_NET, NET_Y + SERVICE_FROM_NET]) box(ALLEY, y - T / 2, WIDTH - ALLEY, y + T / 2)
  box(cx - T / 2, NET_Y - SERVICE_FROM_NET, cx + T / 2, NET_Y + SERVICE_FROM_NET)
  box(cx - T / 2, B, cx + T / 2, B + 0.1)
  box(cx - T / 2, LENGTH - B - 0.1, cx + T / 2, LENGTH - B)

  // the net: its mesh from the floor to the tape, which sags, and the strap that holds its middle down
  const mesh = drawn(32, 32, (x) => {
    x.strokeStyle = 'rgba(12,14,18,0.92)'
    x.lineWidth = 4
    x.strokeRect(0, 0, 32, 32)
  })
  const [from, wide, CUTS] = [-POST_OUT, WIDTH + 2 * POST_OUT, 48]
  const sheet = (low: (x: number) => number, high: (x: number) => number, u = 1, v = 1) => {
    const g = new THREE.PlaneGeometry(1, 1, CUTS, 1)
    const [p, uv] = [g.attributes.position, g.attributes.uv]
    for (let i = 0; i < p.count; i++) {
      const x = from + wide * (p.getX(i) + 0.5)
      const z = p.getY(i) > 0 ? high(x) : low(x)
      p.setXYZ(i, x, NET_Y, z)
      uv.setXY(i, (x / 0.045) * u, (z / 0.045) * v)
    }
    g.computeVertexNormals()
    return g
  }
  const net = new THREE.Mesh(
    sheet(
      () => 0.01,
      (x) => netHeight(x) - 0.04,
    ),
    new THREE.MeshBasicMaterial({ map: mesh, transparent: true, side: THREE.DoubleSide, depthWrite: false }),
  )
  scene.add(net)
  const white = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 0.7, side: THREE.DoubleSide })
  const tape = new THREE.Mesh(
    sheet((x) => netHeight(x) - 0.06, netHeight),
    white,
  )
  tape.castShadow = true
  scene.add(tape)
  put(new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.02, CENTRE_H), white), cx, NET_Y, CENTRE_H / 2)
  const dark = new THREE.MeshStandardMaterial({ color: '#17202a', roughness: 0.4, metalness: 0.4 })
  for (const x of [-POST_OUT, WIDTH + POST_OUT]) {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, POST_H, 16), dark)
    post.rotation.x = Math.PI / 2
    post.castShadow = true
    put(post, x, NET_Y, POST_H / 2)
  }

  // the screens behind the baselines, seen from the court only: a camera behind one looks through it
  const H = 3
  const cloth = drawn(1024, 128, (x) => {
    x.fillStyle = '#163a34'
    x.fillRect(0, 0, 1024, 128)
    x.fillStyle = 'rgba(255,255,255,0.04)'
    for (let i = 0; i < 1024; i += 64) x.fillRect(i, 0, 2, 128)
    x.fillStyle = 'rgba(255,255,255,0.22)'
    x.font = "700 40px Bahnschrift, 'Segoe UI', sans-serif"
    x.textAlign = 'center'
    x.textBaseline = 'middle'
    for (const at of [256, 768]) x.fillText('NITOMATCH', at, 66)
  })
  const screen = (w: number, x: number, y: number, turn: number) => {
    const m = new THREE.Mesh(
      new THREE.PlaneGeometry(w, H),
      new THREE.MeshStandardMaterial({ map: cloth, roughness: 1 }),
    )
    m.rotation.set(Math.PI / 2, turn, 0, 'XYZ')
    put(m, x, y, H / 2)
  }
  screen(WIDTH + 2 * SIDE, cx, LENGTH + BACK, 0)
  screen(WIDTH + 2 * SIDE, cx, -BACK, Math.PI)

  // the umpire's chair, at the net
  const wood = new THREE.MeshStandardMaterial({ color: '#dfe5ea', roughness: 0.6 })
  const beam = (a: THREE.Vector3, b: THREE.Vector3, r = 0.025) => {
    const d = b.clone().sub(a)
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, d.length(), 8), wood)
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize())
    m.castShadow = true
    put(m, (a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2)
  }
  const v = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z)
  const X = -POST_OUT - 1.1
  for (const s of [-1, 1]) {
    beam(v(X + 0.55, NET_Y + s * 0.42, 0), v(X + 0.1, NET_Y + s * 0.27, 1.8))
    beam(v(X - 0.6, NET_Y + s * 0.42, 0), v(X - 0.25, NET_Y + s * 0.27, 1.8))
  }
  for (let k = 1; k < 5; k++) {
    const u = k / 5
    const [x, w] = [X + 0.55 - 0.45 * u, 0.42 - 0.15 * u]
    beam(v(x, NET_Y - w, 1.8 * u), v(x, NET_Y + w, 1.8 * u), 0.018)
  }
  const slab = (w: number, l: number, h: number, x: number, z: number) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, l, h), wood)
    m.castShadow = true
    put(m, x, NET_Y, z)
  }
  slab(0.45, 0.58, 0.05, X - 0.07, 1.82)
  slab(0.05, 0.58, 0.55, X - 0.28, 2.12)
}

/** where the replay's views stand */
export function tennisView(key: 'tvA' | 'tvB' | 'side' | 'top') {
  const cx = WIDTH / 2
  const v = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z)
  switch (key) {
    case 'tvB':
      return { pos: v(cx, LENGTH + 15, 8.2), target: v(cx, NET_Y + 1.5, 0.3), fov: 31 }
    case 'side':
      return { pos: v(WIDTH + 19, NET_Y, 8.5), target: v(cx, NET_Y, 0.4), fov: 36 }
    case 'top':
      return { pos: v(cx, NET_Y - 0.03, 37), target: v(cx, NET_Y, 0), fov: 48 }
    default:
      return { pos: v(cx, -15, 8.2), target: v(cx, NET_Y - 1.5, 0.3), fov: 31 }
  }
}
