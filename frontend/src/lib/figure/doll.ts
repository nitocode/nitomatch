// A player in a scene, whatever the sport: the figure (figure.ts) on its bones, in their colour with their name on the
// back. What moves it says where every bone is (`Frames`, rig.ts); a sport adds what the player holds.
import * as THREE from 'three'
import { FONT, picture } from './canvas'
import { type Figure, figure, PARTS } from './figure'
import { BONES, type Frames, HELD, HOLD, REST } from './rig'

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

const ONE = new THREE.Vector3(1, 1, 1)
/** a racket in the right hand: z along its handle, y the forehand side */
export const IN_HAND = new THREE.Matrix4().compose(HELD, HOLD, ONE)

export interface Look {
  color: string
  name: string
  /** the figure is drawn in a mirror (a left-hander): the name must still be read */
  mirrored: boolean
  /** dark hair, or a little browner: two sides told apart */
  brown: boolean
}

export class Doll {
  readonly group = new THREE.Group()
  /** the figure is there (it is fetched the first time) */
  readonly ready: Promise<void>
  private bones = BONES.map(() => new THREE.Bone())
  private skeleton: THREE.Skeleton
  private gone = false
  private own: { dispose(): void }[] = []

  /** `held`: what the right hand holds, as `IN_HAND` lays it */
  constructor(
    look: Look,
    private held: THREE.Object3D | null = null,
  ) {
    this.skeleton = new THREE.Skeleton(
      this.bones,
      BONES.map((b) => new THREE.Matrix4().compose(REST[b].p, REST[b].q, ONE).invert()),
    )
    for (const b of this.bones) b.matrixAutoUpdate = false
    this.group.add(...this.bones)
    if (held) {
      held.matrixAutoUpdate = false
      this.group.add(held)
    }
    this.ready = figure().then((f) => {
      if (!this.gone) this.dress(f, look)
    })
  }

  private dress(f: Figure, { color, name, mirrored, brown }: Look) {
    for (const part of PARTS) {
      const { shape, look } = f[part]
      const m = look.clone()
      if (part === 'shirt') {
        m.map = jersey(color, name, mirrored)
        m.roughness = 0.82
        this.own.push(m.map)
      }
      if (part === 'shirt' || part === 'shorts') m.side = THREE.DoubleSide
      if (part === 'shorts') m.color.set('#141922')
      if (part === 'hair') {
        m.color.setRGB(...((brown ? [2.6, 2.0, 1.6] : [1.5, 1.4, 1.35]) as [number, number, number]))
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

  /** every bone where `frames` says, in the group's space */
  pose(frames: Frames) {
    BONES.forEach((b, i) => this.bones[i].matrix.compose(frames[b].p, frames[b].q, ONE))
    this.held?.matrix.compose(frames.handR.p, frames.handR.q, ONE).multiply(IN_HAND)
    this.group.updateMatrixWorld(true)
  }

  /** what is this player's own; the figure's shapes are everybody's (figure.ts) */
  dispose() {
    this.gone = true
    for (const o of this.own) o.dispose()
    this.skeleton.dispose()
  }
}
