// Pictures drawn for the scene: labels, soft spots, patterns.
import * as THREE from 'three'

export const FONT = 'Bahnschrift, "DIN Alternate", "Segoe UI", sans-serif'

export function picture(w: number, h: number, draw: (c: CanvasRenderingContext2D) => void): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  draw(c.getContext('2d')!)
  const map = new THREE.CanvasTexture(c)
  map.colorSpace = THREE.SRGBColorSpace
  map.anisotropy = 8
  return map
}

/** a round spot that fades out */
export const spot = (hard = 0.12) =>
  picture(128, 128, (x) => {
    const g = x.createRadialGradient(64, 64, 0, 64, 64, 64)
    g.addColorStop(0, 'rgba(255,255,255,1)')
    g.addColorStop(hard, 'rgba(255,255,255,0.55)')
    g.addColorStop(0.45, 'rgba(255,255,255,0.13)')
    g.addColorStop(1, 'rgba(255,255,255,0)')
    x.fillStyle = g
    x.fillRect(0, 0, 128, 128)
  })

/** a label that faces the camera; `height` in pixels of the page, whatever the distance (`fit`) */
export class Label {
  readonly sprite: THREE.Sprite
  private ratio: number
  constructor(
    text: string,
    color: string,
    private height: number,
    strong = false,
  ) {
    const size = 44
    const measure = document.createElement('canvas').getContext('2d')!
    const font = `${strong ? 700 : 600} ${size}px ${FONT}`
    measure.font = font
    const short = text.length > 22 ? `${text.slice(0, 21)}…` : text
    const w = Math.ceil(measure.measureText(short).width) + 72
    const h = size + 30
    this.ratio = w / h
    const map = picture(w, h, (x) => {
      x.fillStyle = 'rgba(8,14,21,0.8)'
      x.beginPath()
      x.roundRect(0, 0, w, h, h / 2)
      x.fill()
      x.fillStyle = color
      x.beginPath()
      x.arc(33, h / 2, 10, 0, 7)
      x.fill()
      x.fillStyle = '#fff'
      x.font = font
      x.textBaseline = 'middle'
      x.fillText(short, 52, h / 2 + 3)
    })
    this.sprite = new THREE.Sprite(
      new THREE.SpriteMaterial({ map, transparent: true, depthTest: false, sizeAttenuation: false, toneMapped: false }),
    )
    this.sprite.renderOrder = 20
  }
  /** `unit`: what a pixel of the page measures in the picture, at one metre */
  fit(unit: number) {
    this.sprite.scale.set(this.height * this.ratio * unit, this.height * unit, 1)
  }
  set shown(opacity: number) {
    this.sprite.visible = opacity > 0.01
    this.sprite.material.opacity = opacity
  }
}

/** everything a part of the scene holds on the graphics card, given back */
export function free(root: THREE.Object3D) {
  root.traverse((o) => {
    const m = o as THREE.Mesh
    if (!m.userData.shared) m.geometry?.dispose?.()
    for (const one of [m.material].flat()) {
      if (!one) continue
      for (const value of Object.values(one)) if (value instanceof THREE.Texture) value.dispose()
      one.dispose()
    }
  })
}
