/**
 * A badminton player of the 3D replay: the figure all the sports share (lib/figure), posed on the keypoints measured
 * in the video (lib/figure/posed.ts), with a racket. The mannequin of lib/replay3d.ts stands in when it cannot be had.
 */
import * as THREE from 'three'
import { Doll } from './figure/doll'
import { Posed } from './figure/posed'
import { standingJoints, type ReplayPlayer, type V3 } from './replay'

/** what the figure needs of the scene around a player */
export interface Around {
  fps: number
  t0: number
  camera: { position: V3 } | null
  /** the bodies were not filmed: every joint is where it says */
  simulated?: boolean
  shuttle: (V3 | null)[]
  hits: { t: number; pid: number; stroke?: string | null }[]
}

/** A racket of 67.5 cm, from the middle of the hand: z along the handle, the strings across y. */
function racket(): THREE.Group {
  const out = new THREE.Group()
  const add = (g: THREE.BufferGeometry, m: THREE.Material) => {
    const mesh = new THREE.Mesh(g, m)
    mesh.castShadow = true
    out.add(mesh)
  }
  const tube = (r0: number, r1: number, from: number, to: number) =>
    new THREE.CylinderGeometry(r1, r0, to - from, 14).rotateX(Math.PI / 2).translate(0, 0, (from + to) / 2)
  const dark = new THREE.MeshStandardMaterial({ color: '#20242c', roughness: 0.35, metalness: 0.3 })
  add(tube(0.0145, 0.0125, -0.09, 0.08), new THREE.MeshStandardMaterial({ color: '#e9ecef', roughness: 0.85 }))
  add(tube(0.0095, 0.0042, 0.08, 0.115), dark)
  add(tube(0.0036, 0.0036, 0.115, 0.335), dark)
  // the head: an oval of 22 by 28 cm, a little narrower at the shaft
  const [wide, long, middle] = [0.105, 0.128, 0.46]
  const at = (a: number, k = 1) =>
    new THREE.Vector3(k * wide * Math.cos(a) * (1 + 0.07 * Math.sin(a)), 0, middle + k * long * Math.sin(a))
  const oval = Array.from({ length: 48 }, (_, i) => at((i / 48) * 2 * Math.PI))
  add(
    new THREE.TubeGeometry(new THREE.CatmullRomCurve3(oval, true), 72, 0.0048, 8, true),
    new THREE.MeshStandardMaterial({ color: '#d8323c', roughness: 0.35, metalness: 0.2 }),
  )
  const strings: THREE.Vector3[] = []
  const across = (x: number) => Math.sqrt(Math.max(0, 1 - x * x))
  for (let i = -9; i <= 9; i++) {
    const u = i / 10
    strings.push(at(Math.acos(u)), at(-Math.acos(u)))
    const h = wide * across(u)
    strings.push(new THREE.Vector3(-h, 0, middle + long * u), new THREE.Vector3(h, 0, middle + long * u))
  }
  out.add(
    new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(strings),
      new THREE.LineBasicMaterial({ color: '#f4f6f8', transparent: true, opacity: 0.55 }),
    ),
  )
  return out
}

export class BadmintonPlayer {
  readonly group = new THREE.Group()
  readonly ring: THREE.Mesh
  readonly ready: Promise<void>
  private doll: Doll
  private posed: Posed
  private far: boolean

  /** `joints`: the player's, filled (`resolveJoints`); `label`: their name, over their head */
  constructor(
    player: ReplayPlayer,
    private joints: (Float32Array | null)[],
    around: Around,
    readonly label: THREE.Sprite,
  ) {
    const { fps, t0 } = around
    const place = (p: V3 | null | undefined) => (p ? new THREE.Vector3(...p) : null)
    const facing = player.side === 0 ? 1 : -1
    this.far = facing < 0
    this.joints = joints.map((j, i) => {
      const at = player.pos[i]
      return j ?? (at ? standingJoints(at[0], at[1], facing) : null)
    })
    this.posed = new Posed({
      joints: this.joints,
      fps,
      facing,
      leftHanded: player.hand === 'left',
      eye: around.simulated ? null : place(around.camera?.position),
      contacts: around.hits
        .filter((h) => h.pid === player.pid)
        .map((h) => {
          const at = (h.t - t0) * fps
          return { at, shuttle: place(around.shuttle[Math.round(at)]), backhand: h.stroke === 'backhand' }
        }),
      shuttle: around.shuttle.map(place),
    })
    const { mirror, size } = this.posed
    this.doll = new Doll({ color: player.color, name: player.name, mirrored: mirror < 0, brown: !this.far }, racket())
    this.ready = this.doll.ready
    this.doll.group.scale.set(mirror * size, size, size)
    this.ring = new THREE.Mesh(
      new THREE.RingGeometry(0.36, 0.4, 48),
      new THREE.MeshBasicMaterial({ color: player.color, transparent: true, opacity: 0.6, depthWrite: false }),
    )
    this.group.add(this.doll.group, this.ring, label)
  }

  /** at picture `i`, between two of them too */
  show(i: number, ground: [number, number] | null) {
    const f = this.posed.at(i)
    this.group.visible = !!f
    if (!f) return
    this.doll.pose(f)
    const { size, mirror } = this.posed
    const { p } = f.pelvis
    this.ring.position.set(ground?.[0] ?? p.x * size * mirror, ground?.[1] ?? p.y * size, 0.009)
    const head = f.head.p
    this.label.position.set(head.x * size * mirror, head.y * size, head.z * size + 0.42)
  }

  dispose() {
    this.doll.dispose()
  }
}
