// A player in the scene: the figure (figure.ts) on its bones, in their colour with their name on the back, the racket
// in their hand, moved by motion.ts.
import * as THREE from 'three'
import type { Hand } from '../api'
import { HEIGHT, NET_Y, WIDTH } from '../table'
import { FONT, free, Label, picture } from './canvas'
import { type Figure, figure, PARTS } from './figure'
import type { Body, Motion } from './motion'
import { BLADE_THICK, BONES, HELD, HOLD, REACH, REST } from './rig'

/** The shirt's picture, cut like the cloth of the figure's: the front on the left, the back in the middle with the name,
 * the two sleeves on the right. `mirrored`: for a player drawn in a mirror, whose name must still be read. */
function jersey(color: string, name: string, mirrored: boolean): THREE.CanvasTexture {
  const [w, h] = [2048, 860]
  const base = new THREE.Color(color)
  const shade = (k: number) => `#${base.clone().multiplyScalar(k).getHexString()}`
  const dark = '#10161f'
  const map = picture(w, h, (x) => {
    x.fillStyle = shade(0.74)
    x.fillRect(0, 0, w, h)
    for (const [left, right] of [
      [28, 712],
      [832, 1366],
    ]) {
      const mid = (left + right) / 2
      // darker to the hem, dark flanks
      const g = x.createLinearGradient(0, h * 0.4, 0, h)
      g.addColorStop(0, 'rgba(8,13,21,0)')
      g.addColorStop(1, 'rgba(8,13,21,0.72)')
      x.fillStyle = g
      x.fillRect(left - 20, 0, right - left + 40, h)
      x.fillStyle = dark
      for (const side of [-1, 1]) {
        const edge = side < 0 ? left : right
        x.beginPath()
        x.moveTo(edge + side * 30, h * 0.36)
        x.lineTo(edge - side * 14, h * 0.36)
        x.quadraticCurveTo(edge - side * 90, h * 0.7, edge - side * 40, h)
        x.lineTo(edge + side * 30, h)
        x.fill()
      }
      if (left < 100) {
        x.save()
        x.beginPath()
        x.rect(left - 20, 0, right - left + 40, h)
        x.clip()
        for (const [k, c] of [shade(0.5), '#f4f6f8', dark].entries()) {
          x.strokeStyle = c
          x.lineWidth = k === 1 ? 12 : 24
          x.beginPath()
          x.moveTo(left - 40, h * 0.25 + k * 24)
          x.lineTo(mid, h * 0.47 + k * 24)
          x.lineTo(right + 40, h * 0.25 + k * 24)
          x.stroke()
        }
        x.restore()
      }
    }
    // the ends of the sleeves
    x.fillStyle = dark
    for (const y of [214, 530]) {
      x.save()
      x.beginPath()
      x.rect(1400, y, w, 316)
      x.clip()
      x.beginPath()
      x.ellipse(1664, y + 360, 300, 118, 0, 0, 2 * Math.PI)
      x.fill()
      x.restore()
    }
    x.translate(1066, 0)
    if (mirrored) x.scale(-1, 1)
    x.fillStyle = '#ffffff'
    x.textAlign = 'center'
    const text = name.toUpperCase().slice(0, 14)
    let size = 84
    do x.font = `700 ${size}px ${FONT}`
    while (x.measureText(text).width > 330 && (size -= 4) > 20)
    x.fillText(text, 0, h * 0.36)
  })
  map.flipY = false
  return map
}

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
  out.matrixAutoUpdate = false
  return out
}

const ONE = new THREE.Vector3(1, 1, 1)
const IN_HAND = new THREE.Matrix4().compose(HELD, HOLD, ONE)

export class Athlete {
  readonly group = new THREE.Group()
  readonly label: Label
  /** what they do now */
  body: Body
  private bones = BONES.map(() => new THREE.Bone())
  private skeleton: THREE.Skeleton
  private racket = racket()
  private ground: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>
  private gone = false
  private own: { dispose(): void }[] = []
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
    // the player's space in the scene: turned for the far end, mirrored for a left-hander
    this.group.position.set(WIDTH / 2, NET_Y, -HEIGHT)
    this.group.scale.set(fx, fy, 1)
    const skeleton = (this.skeleton = new THREE.Skeleton(
      this.bones,
      BONES.map((b) => new THREE.Matrix4().compose(REST[b].p, REST[b].q, ONE).invert()),
    ))
    for (const b of this.bones) b.matrixAutoUpdate = false
    this.group.add(...this.bones, this.racket)
    this.ready = figure().then((f) => {
      if (!this.gone) this.dress(f, color, name)
    })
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

  private dress(f: Figure, color: string, name: string) {
    const { fx, fy } = this.motion.home
    for (const part of PARTS) {
      const { shape, look } = f[part]
      const m = look.clone()
      if (part === 'shirt') {
        m.map = jersey(color, name, fx * fy < 0)
        m.roughness = 0.82
        this.own.push(m.map)
      }
      if (part === 'shirt' || part === 'shorts') m.side = THREE.DoubleSide
      if (part === 'shorts') m.color.set('#141922')
      if (part === 'hair') {
        // dark, and a little browner at one end than at the other
        m.color.setRGB(...((fy > 0 ? [2.6, 2.0, 1.6] : [1.5, 1.4, 1.35]) as [number, number, number]))
        m.roughness = 0.8
        m.envMapIntensity = 0.7
        Object.assign(m, { transparent: false, alphaTest: 0.5, side: THREE.DoubleSide })
        // the hairline melts into the skin: what the locks leave out is laid over them
        const thin = m.clone()
        Object.assign(thin, { transparent: true, alphaTest: 0.02, depthWrite: false })
        this.wear(shape, thin, false)
      }
      if (part === 'skin') m.roughness = 0.58
      if (part === 'eyes') m.roughness = 0.12
      this.wear(shape, m, part !== 'brows' && part !== 'lashes' && part !== 'eyes')
    }
  }
  private wear(shape: THREE.BufferGeometry, look: THREE.Material, shadow: boolean) {
    this.own.push(look)
    const mesh = new THREE.SkinnedMesh(shape, look)
    mesh.userData.shared = true
    mesh.bind(this.skeleton, new THREE.Matrix4())
    mesh.castShadow = shadow
    mesh.receiveShadow = true
    mesh.frustumCulled = false
    this.group.add(mesh)
  }

  pose(t: number) {
    this.body = this.motion.at(t)
    const { frames } = this.body
    BONES.forEach((b, i) => this.bones[i].matrix.compose(frames[b].p, frames[b].q, ONE))
    this.racket.matrix.compose(frames.handR.p, frames.handR.q, ONE).multiply(IN_HAND)
    this.group.updateMatrixWorld(true)
    const { p } = frames.pelvis
    this.ground.position.set(p.x, p.y + 0.06, 0.004)
    this.label.sprite.position.set(frames.head.p.x, frames.head.p.y, frames.head.p.z + 0.42)
  }
  /** the free hand's palm in the scene */
  palm(): THREE.Vector3 {
    return this.body.palm.clone().applyMatrix4(this.group.matrixWorld)
  }

  dispose() {
    this.gone = true
    for (const o of this.own) o.dispose()
    this.skeleton.dispose()
    this.ground.material.map = null // the scene's, not ours
    free(this.group)
  }
}
