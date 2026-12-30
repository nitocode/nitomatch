// Makes the figure of the 3D replay's players (src/table-tennis/assets/player.glb) from MakeHuman's body, clothes and
// textures, all of them CC0. Only needed to change the figure: the app uses the file it leaves.
//
//   node scripts/player.mjs <folder>        (Node 23 or later, and ffmpeg for the pictures)
//
// <folder> holds, from https://github.com/makehumancommunity/makehuman (makehuman/data): base.obj, default.mhskel,
// default_weights.mhw and the *.target files named below, under `base/`; and, under `pack/`, the content of
// makehuman_system_assets_cc0.zip (https://static.makehumancommunity.org/assets/assetpacks/).
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Matrix4, Quaternion, Vector3 } from 'three'
import { BONES, HELD, HOLD, JOINTS, REST } from '../src/table-tennis/lib/replay/rig.ts'

const from = process.argv[2]
const text = (...p) => readFileSync(join(from, ...p), 'utf8')
const lines = (...p) => text(...p).split(/\r?\n/)
const v = (x, y, z) => new Vector3(x, y, z)

// ---- the body: MakeHuman's base, brought to a young athlete's build by its targets
const HEIGHT = 1.76
const BUILD = {
  'caucasian-male-young': 1,
  'universal-male-young-averagemuscle-averageweight': 0.8,
  'universal-male-young-maxmuscle-averageweight': 0.2,
  'male-young-averagemuscle-averageweight-idealproportions': 0.8,
  'male-young-maxmuscle-averageweight-idealproportions': 0.2,
}

/** an OBJ file: places, places on the picture, and faces cut in triangles of [place, place on the picture] */
function obj(...path) {
  const out = { at: [], uv: [], faces: [], groups: {} }
  let group = ''
  for (const l of lines(...path)) {
    const [k, ...r] = l.trim().split(/\s+/)
    if (k === 'v') out.at.push(r.slice(0, 3).map(Number))
    else if (k === 'vt') out.uv.push(r.slice(0, 2).map(Number))
    else if (k === 'g') group = r[0]
    else if (k === 'f') {
      const c = r.map((x) => x.split('/').map((n) => Number(n) - 1))
      for (let i = 2; i < c.length; i++) (out.groups[group] ??= []).push([c[0], c[i - 1], c[i]])
    }
  }
  out.faces = Object.values(out.groups).flat()
  return out
}
const base = obj('base', 'base.obj')
for (const [name, w] of Object.entries(BUILD))
  for (const l of lines('base', `${name}.target`)) {
    if (!l.trim() || l.startsWith('#')) continue
    const [i, ...d] = l.trim().split(/\s+/).map(Number)
    for (const c of [0, 1, 2]) base.at[i][c] += w * d[c]
  }
const skin = base.groups.body
const used = new Set(skin.flat().map(([i]) => i))
const tall = [...used].map((i) => base.at[i][1])
const low = Math.min(...tall)
const SCALE = HEIGHT / (Math.max(...tall) - low)
/** from MakeHuman (decimetres, y up, facing +z) to a player's own space (rig.ts) */
const place = ([x, y, z]) => v(-x * SCALE, z * SCALE, (y - low) * SCALE)

// ---- the bones: MakeHuman's 163, gathered on the replay's own
const OURS = [
  [/^(root|pelvis\..|spine05)$/, () => 'pelvis'],
  [/^spine0[43]$/, () => 'spine'],
  [/^(spine0[21]|clavicle\..|breast\..)$/, () => 'chest'],
  [/^neck0[123]$/, () => 'neck'],
  [/^(shoulder01|upperarm01)\.(.)$/, (m) => `cap${m[2]}`],
  [/^upperarm02\.(.)$/, (m) => `arm${m[1]}`],
  [/^lowerarm01\.(.)$/, (m) => `fore${m[1]}`],
  [/^lowerarm02\.(.)$/, (m) => `twist${m[1]}`],
  [/^(wrist|metacarpal\d|finger\d-\d)\.(.)$/, (m) => `hand${m[2]}`],
  [/^upperleg0[12]\.(.)$/, (m) => `thigh${m[1]}`],
  [/^lowerleg0[12]\.(.)$/, (m) => `shin${m[1]}`],
  [/^foot\.(.)$/, (m) => `foot${m[1]}`],
  [/^toe\d-\d\.(.)$/, (m) => `toe${m[1]}`],
]
const ours = (bone) => {
  for (const [re, f] of OURS) {
    const m = re.exec(bone)
    if (m) return f(m)
  }
  return 'head' // the bones of the face
}
const theirs = JSON.parse(text('base', 'default_weights.mhw')).weights
const carried = base.at.map(() => new Map())
const fingers = base.at.map(() => new Map())
for (const [bone, list] of Object.entries(theirs)) {
  const to = ours(bone)
  for (const [i, w] of list) {
    carried[i].set(to, (carried[i].get(to) ?? 0) + w)
    if (/finger/.test(bone)) fingers[i].set(bone, w)
  }
}
const skeleton = JSON.parse(text('base', 'default.mhskel'))
const joint = (bone, end = 'head') => {
  const of = skeleton.joints[skeleton.bones[bone][end]]
  return of.reduce((s, i) => s.add(place(base.at[i])), v(0, 0, 0)).divideScalar(of.length)
}
// the skeleton the app moves is written down in rig.ts: it must be this body's
for (const [ours, bone] of [
  ['elbow', 'lowerarm01.R'],
  ['wrist', 'wrist.R'],
  ['knee', 'lowerleg01.R'],
  ['ankle', 'foot.R'],
])
  if (joint(bone).distanceTo(JOINTS[ours]) > 0.01) throw new Error(`rig.ts: ${ours} should be ${joint(bone).toArray()}`)

// ---- the hands: the right one holds the racket, the left one is open and at ease
const turn = (axis, angle) => new Quaternion().setFromAxisAngle(axis, angle)
const ONE = v(1, 1, 1)
const [X, Y] = [v(1, 0, 0), v(0, 1, 0)]
/** a place around the racket's handle, in the hand's space: across it (to the fingers' side), towards the forehand
 * side, along it to the blade */
const held = (across, front, along) => v(across, front, along).applyQuaternion(HOLD).add(HELD)
const around = (p) => {
  const q = p.clone().sub(HELD).applyQuaternion(HOLD.clone().invert())
  return { u: q.z, d: Math.hypot(q.x, q.y), x: q.x, y: q.y }
}

const NOTHING = () => 0
const sq = (x) => x * x
/** how far a finger goes: to the side, around itself, and at its three joints */
const BEND = [
  [-0.6, 0.6],
  [-0.5, 0.5],
  [-0.2, 1.55],
  [0, 1.85],
  [-0.05, 1.2],
]

function hand(side, wanted) {
  const { p, q } = REST[`hand${side}`]
  const into = new Matrix4().compose(p, q, ONE).invert()
  const out = into.clone().invert()
  // on the left hand the thumb is on the side of +x
  const s = side === 'R' ? 1 : -1
  const moves = new Map()
  for (const f of [1, 2, 3, 4, 5]) {
    const names = [1, 2, 3].map((k) => `finger${f}-${k}.${side}`)
    const at = [...names.map((n) => joint(n)), joint(names[2], 'tail')].map((a) => a.applyMatrix4(into))
    const way = at[3].clone().sub(at[0]).normalize()
    // the axis a finger bends around, so that it closes on the palm
    const bendAxis = (f === 1 ? v(-0.35 * s, -0.25, -0.9 * s) : way.clone().cross(Y)).normalize()
    const chain = ([spread, swing, a, b, c]) => {
      const m = new Matrix4()
      const steps = [
        turn(Y, spread * s)
          .multiply(turn(way, swing * s))
          .multiply(turn(bendAxis, a)),
        turn(bendAxis, b),
        turn(bendAxis, c),
      ]
      return steps.map((r, k) => {
        m.multiply(new Matrix4().makeTranslation(at[k]))
          .multiply(new Matrix4().makeRotationFromQuaternion(r))
          .multiply(new Matrix4().makeTranslation(at[k].clone().negate()))
        return m.clone()
      })
    }
    const put = (angles) => {
      const m = chain(angles)
      return [
        at[0],
        at[1].clone().applyMatrix4(m[0]),
        at[2].clone().applyMatrix4(m[1]),
        at[3].clone().applyMatrix4(m[2]),
      ]
    }
    const goal = wanted[f - 1]
    let best = [...goal.near]
    const cost = (x) =>
      goal.miss(put(x)) +
      x.reduce(
        (sum, a, i) =>
          sum + 0.00002 * sq((a - goal.near[i]) / goal.free[i]) + sq(Math.max(0, BEND[i][0] - a, a - BEND[i][1])),
        0,
      )
    let least = cost(best)
    // a search by small random steps, always the same ones
    let seed = 7
    const chance = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5
    for (let k = 0; goal.miss !== NOTHING && k < 20000; k++) {
      const size = 0.6 * (1 - k / 20000) ** 2 + 0.01
      const x = best.map((a, i) => a + chance() * size * goal.free[i] * 2)
      const c = cost(x)
      if (c < least) [best, least] = [x, c]
    }
    if (process.env.SHOW)
      console.log(
        side,
        f,
        best.map((a) => Math.round(a * 57.3)).join(' '),
        least.toExponential(1),
        put(best)
          .map((p) =>
            p
              .toArray()
              .map((x) => x.toFixed(3))
              .join(','),
          )
          .join(' | '),
      )
    chain(best).forEach((m, k) => moves.set(names[k], out.clone().multiply(m).multiply(into)))
  }
  return moves
}
const FREE = [0.12, 0.1, 0.5, 0.5, 0.4]
/** a finger closed around the handle, `r` from its middle, at the height its knuckle has */
const closed = (r) => ({
  near: [0, 0, 0.9, 1.35, 0.8],
  free: FREE,
  miss: ([, b, c, d]) => {
    const [m, n] = [b.clone().lerp(c, 0.5), c.clone().lerp(d, 0.6)]
    return [c, m, n, d].reduce((s, p) => s + sq(around(p).d - r), 0) + sq(Math.max(0, r - around(b).d)) * 3
  },
})
const to = (near, free, ...goals) => ({
  near,
  free,
  miss: (p) => goals.reduce((s, [i, g]) => s + p[i].distanceToSquared(g), 0),
})
if (process.env.SHOW) {
  const into = new Matrix4().compose(REST.handR.p, REST.handR.q, ONE).invert()
  for (const [x, z] of [
    [-0.02, 0.09],
    [0, 0.07],
    [0, 0.09],
    [0.02, 0.05],
    [0.02, 0.08],
    [0.03, 0.04],
  ]) {
    const near = [...used]
      .map((i) => place(base.at[i]).applyMatrix4(into))
      .filter((p) => Math.hypot(p.x - x, p.z - z) < 0.009 && Math.abs(p.y) < 0.06)
    console.log(
      'palm',
      x,
      z,
      near
        .map((p) => p.y.toFixed(3))
        .sort()
        .join(' '),
    )
  }
}
const posed = {
  R: hand('R', [
    // the thumb across the foot of the forehand rubber, the first finger along the edge of the backhand one
    to(
      [0, 0, 0.3, 0.2, 0.2],
      [0.9, 0.7, 0.9, 0.5, 0.5],
      [3, held(-0.004, 0.0165, 0.066)],
      [2, held(-0.018, 0.0175, 0.04)],
    ),
    to(
      [0, 0, 0.3, 0.3, 0.2],
      [0.35, 0.2, 0.6, 0.5, 0.3],
      [3, held(0.05, -0.0155, 0.088)],
      [2, held(0.044, -0.0165, 0.066)],
    ),
    closed(0.0235),
    closed(0.0232),
    closed(0.0225),
  ]),
  L: hand(
    'L',
    [
      [0, 0, 0.12, 0.12, 0.15],
      [0, 0, 0.16, 0.22, 0.14],
      [0, 0, 0.2, 0.26, 0.16],
      [0, 0, 0.24, 0.28, 0.18],
      [0, 0, 0.27, 0.28, 0.2],
    ].map((near) => ({ near, free: FREE, miss: NOTHING })),
  ),
}
const body = base.at.map((p, i) => {
  const at = place(p)
  const of = fingers[i]
  if (!of.size) return at
  const out = v(0, 0, 0)
  let rest = 1
  for (const [bone, w] of of) {
    const m = posed[bone.slice(-1)].get(bone)
    out.addScaledVector(at.clone().applyMatrix4(m), w)
    rest -= w
  }
  return out.addScaledVector(at, rest)
})

// ---- what is worn is tied to the body: every point to three of its own
function worn(folder, name) {
  const shape = obj('pack', folder, name, `${name}.obj`)
  const scale = [1, 1, 1]
  const tied = []
  const hidden = new Set()
  let part = ''
  for (const l of lines('pack', folder, name, `${name}.mhclo`)) {
    const r = l.trim().split(/\s+/)
    const axis = { x_scale: 0, y_scale: 1, z_scale: 2 }[r[0]]
    if (axis !== undefined) scale[axis] = Math.abs(base.at[r[1]][axis] - base.at[r[2]][axis]) / Number(r[3])
    else if (r[0] === 'verts' || r[0] === 'delete_verts') part = r[0]
    else if (!/^\d/.test(r[0] ?? '')) continue
    else if (part === 'verts') tied.push(r.length > 3 ? r.map(Number) : [+r[0], +r[0], +r[0], 1, 0, 0, 0, 0, 0])
    else if (part === 'delete_verts')
      for (const [, a, b] of l.matchAll(/(\d+)(?:\s*-\s*(\d+))?/g)) for (let i = +a; i <= +(b ?? a); i++) hidden.add(i)
  }
  const points = tied.map(([a, b, c, u, w, x, dx, dy, dz]) => {
    const p = [0, 1, 2].map(
      (k) => u * base.at[a][k] + w * base.at[b][k] + x * base.at[c][k] + [dx, dy, dz][k] * scale[k],
    )
    const bones = new Map()
    for (const [i, k] of [
      [a, u],
      [b, w],
      [c, x],
    ])
      for (const [n, m] of carried[i]) bones.set(n, (bones.get(n) ?? 0) + k * m)
    return { p: place(p), bones }
  })
  return { faces: shape.faces.map((f) => f.map(([i, t]) => ({ ...points[i], i, uv: shape.uv[t] }))), hidden }
}
/** the part of the faces where `side` is above 0, cut clean */
function cut(faces, side) {
  const out = []
  let fresh = 1e6
  const made = new Map()
  const between = (a, b) => {
    const key = [a.i, b.i].sort((x, y) => x - y).join()
    if (!made.has(key)) made.set(key, fresh++)
    const u = side(a.p) / (side(a.p) - side(b.p))
    const bones = new Map()
    for (const [m, k] of [
      [a.bones, 1 - u],
      [b.bones, u],
    ])
      for (const [n, w] of m) bones.set(n, (bones.get(n) ?? 0) + k * w)
    return { p: a.p.clone().lerp(b.p, u), uv: a.uv.map((x, c) => x + (b.uv[c] - x) * u), bones, i: made.get(key) }
  }
  for (const f of faces) {
    const kept = f.flatMap((a, k) => {
      const b = f[(k + 1) % 3]
      const [x, y] = [side(a.p) > 0, side(b.p) > 0]
      return [...(x ? [a] : []), ...(x !== y ? [between(a, b)] : [])]
    })
    for (let k = 2; k < kept.length; k++) out.push([kept[0], kept[k - 1], kept[k]])
  }
  return out
}

const suit = worn('clothes', 'male_casualsuit06')
const shoes = worn('clothes', 'shoes05')
// on the suit's pictures the shirt is above the trousers
const SHIRT = 0.42
const shirt = suit.faces.filter((f) => f.every((c) => 1 - c.uv[1] < SHIRT))
const jeans = suit.faces.filter((f) => f.every((c) => 1 - c.uv[1] >= SHIRT))
/** how far down the thigh, 0 at the hip and 1 at the knee */
const thigh = JOINTS.knee.clone().sub(JOINTS.hip)
const down = (p) => v(Math.abs(p.x), p.y, p.z).sub(JOINTS.hip).dot(thigh) / thigh.lengthSq()
const HEM = 0.6
// shorts: the trousers cut above the knee, and wider towards the hem
const shorts = cut(jeans, (p) => HEM - down(p)).map((f) =>
  f.map((c) => {
    const u = Math.max(0, down(c.p))
    const axis = JOINTS.hip.clone().addScaledVector(thigh, u)
    axis.x *= Math.sign(c.p.x) || 1
    const off = c.p.clone().sub(axis)
    off.z = 0
    // and drawn in at the waist, under the shirt
    const waist = Math.min(1, Math.max(0, (c.p.z - 0.9) / 0.06))
    return {
      ...c,
      p: c.p.clone().addScaledVector(off.normalize(), 0.004 - 0.018 * waist + 0.03 * Math.min(1, u / HEM)),
    }
  }),
)
const hidden = (i) =>
  shoes.hidden.has(i) || (suit.hidden.has(i) && !(place(base.at[i]).z < 0.95 && down(place(base.at[i])) > HEM - 0.16))
const bare = skin
  .filter((f) => !f.every(([i]) => hidden(i)))
  .map((f) => f.map(([i, t]) => ({ i, p: body[i], bones: carried[i], uv: base.uv[t] })))

// ---- the file
const PARTS = {
  skin: { faces: bare, picture: ['skins/young_caucasian_male/young_lightskinned_male_diffuse.png', 1024] },
  // without the clear skin over the iris, drawn in a corner of the picture
  eyes: {
    faces: worn('eyes', 'high-poly').faces.filter((f) => !f.every((c) => c.uv[0] > 0.86 && c.uv[1] < 0.14)),
    picture: ['eyes/materials/brown_eye.png', 256],
  },
  brows: {
    faces: worn('eyebrows', 'eyebrow001').faces,
    picture: ['eyebrows/eyebrow001/eyebrow001.png', 256],
    clear: true,
  },
  lashes: {
    faces: worn('eyelashes', 'eyelashes01').faces,
    picture: ['eyelashes/eyelashes01/eyelashes01.png', 256],
    clear: true,
  },
  hair: { faces: worn('hair', 'short01').faces, picture: ['hair/short01/short01_diffuse.png', 1024], clear: true },
  shirt: {
    faces: shirt,
    folds: ['clothes/male_casualsuit06/male_casualsuit06_normal.png', 1024],
    hollows: ['clothes/male_casualsuit06/male_casualsuit06_ao.png', 512],
    band: [0, SHIRT],
  },
  shorts: {
    faces: shorts,
    folds: ['clothes/male_casualsuit06/male_casualsuit06_normal.png', 1024],
    band: [SHIRT, 0.78],
  },
  shoes: { faces: shoes.faces, picture: ['clothes/shoes05/shoes05_diffuse.png', 512] },
}
const chunks = []
let size = 0
const views = []
const add = (data, more = {}) => {
  const b = Buffer.from(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength ?? data.length)
  const padded = Buffer.concat([b, Buffer.alloc((4 - (b.length % 4)) % 4)])
  views.push({ buffer: 0, byteOffset: size, byteLength: b.length, ...more })
  chunks.push(padded)
  size += padded.length
  return views.length - 1
}
const file = {
  asset: { version: '2.0', generator: 'NitoMatch scripts/player.mjs', copyright: 'MakeHuman (CC0 1.0)' },
  extensionsUsed: ['KHR_mesh_quantization', 'EXT_texture_webp'],
  extensionsRequired: ['KHR_mesh_quantization', 'EXT_texture_webp'],
  scene: 0,
  scenes: [{ nodes: [] }],
  nodes: [],
  meshes: [],
  materials: [],
  textures: [],
  images: [],
  accessors: [],
  bufferViews: views,
  buffers: [],
}
const accessor = (data, componentType, type, count, stride, more = {}) => {
  const bufferView = add(data, more.target === 34963 ? { target: 34963 } : { target: 34962, byteStride: stride })
  const { target: _, ...rest } = more
  return file.accessors.push({ bufferView, componentType, type, count, ...rest }) - 1
}
/** a picture of the file, `width` pixels wide; `band`: the part of its height that is used */
const picture = ([path, width], [top, end] = [0, 1]) => {
  const webp = execFileSync(
    'ffmpeg',
    [
      '-v',
      'error',
      '-i',
      join(from, 'pack', path),
      '-vf',
      `crop=iw:ih*${end - top}:0:ih*${top},scale=${width}:-2:flags=lanczos`,
      '-c:v',
      'libwebp',
      '-quality',
      '84',
      '-f',
      'webp',
      '-',
    ],
    { maxBuffer: 1e8 },
  )
  const image = file.images.push({ bufferView: add(webp), mimeType: 'image/webp' }) - 1
  return { index: file.textures.push({ extensions: { EXT_texture_webp: { source: image } } }) - 1 }
}
for (const [name, part] of Object.entries(PARTS)) {
  // the light goes smoothly over a point whatever the picture does there
  const normals = new Map()
  for (const f of part.faces) {
    const n = f[1].p.clone().sub(f[0].p).cross(f[2].p.clone().sub(f[0].p))
    for (const c of f) normals.set(c.i, (normals.get(c.i) ?? v(0, 0, 0)).add(n))
  }
  const corners = new Map()
  const list = []
  const index = part.faces.flatMap((f) =>
    f.map((c) => {
      const key = `${c.i} ${c.uv}`
      if (!corners.has(key)) corners.set(key, list.push(c) - 1)
      return corners.get(key)
    }),
  )
  const n = list.length
  const [top, end] = part.band ?? [0, 1]
  const [at, normal, uv, joints, weights] = [
    new Float32Array(3 * n),
    new Int8Array(4 * n),
    new Float32Array(2 * n),
    new Uint8Array(4 * n),
    new Uint8Array(4 * n),
  ]
  list.forEach((c, i) => {
    at.set(c.p.toArray(), 3 * i)
    normal.set(
      normals
        .get(c.i)
        .normalize()
        .toArray()
        .map((x) => Math.round(x * 127)),
      4 * i,
    )
    uv.set([c.uv[0], (1 - c.uv[1] - top) / (end - top)], 2 * i)
    // what is tied a little outside its three points has shares below 0: a bone cannot push away
    const most = [...c.bones]
      .filter(([, w]) => w > 0)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 4)
    const all = most.reduce((s, [, w]) => s + w, 0)
    const shares = most.map(([, w]) => Math.round((255 * w) / all))
    shares[0] += 255 - shares.reduce((s, w) => s + w, 0)
    most.forEach(([b], k) => {
      joints[4 * i + k] = BONES.indexOf(b)
      weights[4 * i + k] = shares[k]
    })
  })
  const [min, max] = [Math.min, Math.max].map((f) =>
    [0, 1, 2].map((k) => list.reduce((s, c) => f(s, Math.fround(c.p.getComponent(k))), c0(f))),
  )
  const attributes = {
    POSITION: accessor(at, 5126, 'VEC3', n, 12, { min, max }),
    NORMAL: accessor(normal, 5120, 'VEC3', n, 4, { normalized: true }),
    TEXCOORD_0: accessor(uv, 5126, 'VEC2', n, 8),
    JOINTS_0: accessor(joints, 5121, 'VEC4', n, 4),
    WEIGHTS_0: accessor(weights, 5121, 'VEC4', n, 4, { normalized: true }),
  }
  const indices = accessor(new Uint16Array(index), 5123, 'SCALAR', index.length, 0, { target: 34963 })
  const look = { name, pbrMetallicRoughness: { metallicFactor: 0, roughnessFactor: 0.7 } }
  if (part.picture) look.pbrMetallicRoughness.baseColorTexture = picture(part.picture)
  if (part.folds) look.normalTexture = picture(part.folds, part.band)
  if (part.hollows) look.occlusionTexture = picture(part.hollows, part.band)
  if (part.clear) Object.assign(look, { alphaMode: 'BLEND' })
  file.materials.push(look)
  file.meshes.push({ name, primitives: [{ attributes, indices, material: file.materials.length - 1 }] })
  file.scenes[0].nodes.push(file.nodes.push({ name, mesh: file.meshes.length - 1 }) - 1)
  console.log(name.padEnd(7), n, 'points', index.length / 3, 'triangles', 'z', min[2].toFixed(3), max[2].toFixed(3))
}
function c0(f) {
  return f === Math.min ? Infinity : -Infinity
}
file.buffers.push({ byteLength: size })
const json = Buffer.from(JSON.stringify(file))
const head = Buffer.concat([json, Buffer.alloc((4 - (json.length % 4)) % 4, ' ')])
const word = (...n) => Buffer.from(new Uint32Array(n).buffer)
const glb = Buffer.concat([
  word(0x46546c67, 2, 28 + head.length + size),
  word(head.length, 0x4e4f534a),
  head,
  word(size, 0x004e4942),
  ...chunks,
])
const out = join(dirname(fileURLToPath(import.meta.url)), '../src/table-tennis/assets/player.glb')
mkdirSync(dirname(out), { recursive: true })
writeFileSync(out, glb)
console.log((glb.length / 1024).toFixed(0), 'KB')
