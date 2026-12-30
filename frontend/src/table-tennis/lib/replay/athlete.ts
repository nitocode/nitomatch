// A player in the scene: the figure all the sports share (lib/figure), the racket in their hand, moved by motion.ts.
import * as THREE from 'three'
import { free, Label } from '../../../lib/figure/canvas'
import { Doll } from '../../../lib/figure/doll'
import type { Hand } from '../api'
import { HEIGHT, NET_Y, WIDTH } from '../table'
import type { Body, Motion } from './motion'
import { BLADE_THICK, REACH } from './racket'

/** the racket, from the middle of the hand on its handle: z along the handle to the blade, y the forehand side */
function racket(): THREE.Group {
  const out = new THREE.Group()
  const layer = (s: THREE.Shape, thick: number, y: number, m: THREE.Material) => {
    const g = new THREE.ExtrudeGeometry(s, { depth: thick, bevelEnabled: false, curveSegments: 40 })
    const mesh = new THREE.Mesh(g.rotateX(Math.PI / 2).translate(0, y + thick / 2, REACH), m)
    mesh.castShadow = true
    out.add(mesh)
  }
  const blade = (r: number, handle: boolean) => {
    const s = new THREE.Shape()
    const from = -Math.PI / 2 + (handle ? 0.24 : 0.42)
    s.absellipse(0, 0, 0.0755 * r, 0.079 * r, from, 1.5 * Math.PI - (handle ? 0.24 : 0.42), false, 0)
    if (handle) {
      s.lineTo(-0.013, -0.09)
      s.lineTo(-0.0145, -0.178)
      s.lineTo(0.0145, -0.178)
      s.lineTo(0.013, -0.09)
    }
    s.closePath()
    return s
  }
  const wood = new THREE.MeshStandardMaterial({ color: '#c79a62', roughness: 0.6 })
  const rubber = (color: string) => new THREE.MeshStandardMaterial({ color, roughness: 0.72, envMapIntensity: 0.5 })
  const sheet = (BLADE_THICK - 0.006) / 2
  layer(blade(1, true), 0.006, 0, wood)
  layer(blade(0.985, false), sheet, 0.003 + sheet / 2, rubber('#d3202e'))
  layer(blade(0.985, false), sheet, -0.003 - sheet / 2, rubber('#16181c'))
  const grip = new THREE.Mesh(
    new THREE.CapsuleGeometry(0.0135, 0.075, 4, 14).rotateX(Math.PI / 2).translate(0, 0, REACH - 0.132),
    new THREE.MeshStandardMaterial({ color: '#7c4a2a', roughness: 0.7 }),
  )
  grip.castShadow = true
  out.add(grip)
  return out
}

export class Athlete {
  readonly group: THREE.Group
  readonly label: Label
  /** what they do now */
  body: Body
  private doll: Doll
  private ground: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>
  /** the figure is there (it is fetched the first time) */
  readonly ready: Promise<void>

  constructor(
    readonly motion: Motion,
    color: string,
    name: string,
    hand: Hand,
    shade: THREE.Texture,
  ) {
    const { fx, fy } = motion.home
    this.doll = new Doll({ color, name, mirrored: fx * fy < 0, brown: fy > 0 }, racket())
    this.group = this.doll.group
    this.ready = this.doll.ready
    // the player's space in the scene: turned for the far end, mirrored for a left-hander
    this.group.position.set(WIDTH / 2, NET_Y, -HEIGHT)
    this.group.scale.set(fx, fy, 1)
    // the soft shadow of the hall's many lamps, under the player
    this.ground = new THREE.Mesh(
      new THREE.PlaneGeometry(1.5, 1.25),
      new THREE.MeshBasicMaterial({ map: shade, color: '#000', transparent: true, opacity: 0.55, depthWrite: false }),
    )
    this.ground.position.z = 0.004
    this.group.add(this.ground)
    this.label = new Label(name, color, 24)
    this.group.add(this.label.sprite)
    this.body = motion.at(0)
  }

  pose(t: number) {
    this.body = this.motion.at(t)
    const { frames } = this.body
    this.doll.pose(frames)
    const { p } = frames.pelvis
    this.ground.position.set(p.x, p.y + 0.06, 0.004)
    this.label.sprite.position.set(frames.head.p.x, frames.head.p.y, frames.head.p.z + 0.42)
  }
  /** the free hand's palm in the scene */
  palm(): THREE.Vector3 {
    return this.body.palm.clone().applyMatrix4(this.group.matrixWorld)
  }

  dispose() {
    this.doll.dispose()
    this.ground.material.map = null // the scene's, not ours
    free(this.group)
  }
}
