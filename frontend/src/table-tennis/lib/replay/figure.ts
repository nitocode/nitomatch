// The shape of a player, the same for everybody: nothing of the real players' looks is read from the video. A figure
// made from MakeHuman's by scripts/player.mjs, at rest, with the bones every point follows (rig.ts).
import type { BufferGeometry, Mesh, MeshStandardMaterial } from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import file from '../../assets/player.glb?url'

export const PARTS = ['skin', 'eyes', 'brows', 'lashes', 'hair', 'shirt', 'shorts', 'shoes'] as const
export type Part = (typeof PARTS)[number]
export type Figure = Record<Part, { shape: BufferGeometry; look: MeshStandardMaterial }>

let made: Promise<Figure> | null = null
/** the figure, fetched once for all the players */
export function figure(): Promise<Figure> {
  made ??= new GLTFLoader().loadAsync(file).then(({ scene }) => {
    const out = {} as Figure
    for (const name of PARTS) {
      const mesh = scene.getObjectByName(name) as Mesh<BufferGeometry, MeshStandardMaterial>
      out[name] = { shape: mesh.geometry, look: mesh.material }
    }
    return out
  })
  // a file that did not come is asked for again the next time
  made.catch(() => (made = null))
  return made
}
/** what the figure holds on the graphics card, given back (it is kept for the next replay) */
export async function release() {
  const all = await made?.catch(() => null)
  for (const { shape, look } of Object.values(all ?? {})) {
    shape.dispose()
    for (const map of [look.map, look.normalMap, look.aoMap]) map?.dispose()
    look.dispose()
  }
}
