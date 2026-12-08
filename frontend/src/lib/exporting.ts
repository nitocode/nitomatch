/** Images and files to keep or share: a chart (SVG) or a drawing (canvas) as a PNG, data as JSON. */

export function download(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 2000)
}

export function downloadJson(data: unknown, filename: string): void {
  download(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }), filename)
}

export const canvasToBlob = (canvas: HTMLCanvasElement): Promise<Blob> =>
  new Promise((resolve, reject) =>
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('the image could not be made'))), 'image/png'),
  )

/** An <svg> drawn on a canvas, on the given background, `scale` times sharper than on screen. */
export async function svgToCanvas(svg: SVGSVGElement, background: string, scale = 2): Promise<HTMLCanvasElement> {
  const box = svg.viewBox.baseVal
  const width = box?.width || svg.clientWidth
  const height = box?.height || svg.clientHeight
  const clone = svg.cloneNode(true) as SVGSVGElement
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg')
  clone.setAttribute('width', String(width))
  clone.setAttribute('height', String(height))
  const source = new XMLSerializer().serializeToString(clone)
  const image = new Image()
  image.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(source)
  await image.decode()
  const canvas = document.createElement('canvas')
  canvas.width = Math.round(width * scale)
  canvas.height = Math.round(height * scale)
  const ctx = canvas.getContext('2d')!
  ctx.fillStyle = background
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  ctx.drawImage(image, 0, 0, canvas.width, canvas.height)
  return canvas
}

export const svgToBlob = async (svg: SVGSVGElement, background: string, scale = 2): Promise<Blob> =>
  canvasToBlob(await svgToCanvas(svg, background, scale))

export interface TitleOptions {
  title: string
  detail?: string
  background: string
  ink: string
  ink2: string
  scale?: number
}

/**
 * A drawing (canvas) with its title above it and a margin around: what it shows (the stat of a ranking, the
 * player of a heat map...), then the match. Out of its page the drawing alone says neither. `scale`: image
 * pixels for one pixel of the page (2 for a chart drawn twice as sharp), so the title has the size it would
 * have next to the drawing's own text.
 */
export function titled(
  image: HTMLCanvasElement,
  { title, detail = '', background, ink, ink2, scale = 2 }: TitleOptions,
): HTMLCanvasElement {
  const FONT = 'Bahnschrift, "DIN Alternate", "Segoe UI", system-ui, -apple-system, sans-serif'
  const pad = Math.round(16 * scale)
  const gap = Math.round(5 * scale)
  const room = image.width
  const canvas = document.createElement('canvas')
  let ctx = canvas.getContext('2d')!
  const lines = [
    { text: title, size: 19 * scale, weight: 700, colour: ink },
    { text: detail, size: 13 * scale, weight: 500, colour: ink2 },
  ].filter((l) => l.text)
  for (const l of lines) {
    // too long for the image: smaller, down to 70 %, then cut
    const wide = () => {
      ctx.font = `${l.weight} ${l.size}px ${FONT}`
      return ctx.measureText(l.text).width
    }
    if (wide() > room) l.size = Math.max(0.7 * l.size, (l.size * room) / wide())
    while (l.text.length > 2 && wide() > room) l.text = l.text.slice(0, -2).trimEnd() + '…'
  }
  const band =
    lines.reduce((h, l) => h + Math.round(l.size * 1.2) + gap, 0) + (lines.length ? Math.round(7 * scale) : 0)
  canvas.width = image.width + 2 * pad
  canvas.height = pad + band + image.height + pad
  ctx = canvas.getContext('2d')!
  ctx.fillStyle = background
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  ctx.textBaseline = 'top'
  let y = pad
  for (const l of lines) {
    ctx.font = `${l.weight} ${l.size}px ${FONT}`
    ctx.fillStyle = l.colour
    ctx.fillText(l.text, pad, y)
    y += Math.round(l.size * 1.2) + gap
  }
  ctx.drawImage(image, pad, pad + band)
  return canvas
}

/**
 * Shares a file through the phone's share sheet when the browser can, else downloads it. Browsers only allow
 * sharing on https or localhost: from a phone on http://<PC>, the image is downloaded and shared from the gallery.
 */
export async function shareOrDownload(
  blob: Blob,
  filename: string,
  title = 'NitoMatch',
): Promise<'shared' | 'cancelled' | 'downloaded'> {
  const file = new File([blob], filename, { type: blob.type })
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title })
      return 'shared'
    } catch (error) {
      if ((error as Error).name === 'AbortError') return 'cancelled'
    }
  }
  download(blob, filename)
  return 'downloaded'
}

export const canShareFiles = (): boolean => {
  try {
    return !!navigator.canShare && navigator.canShare({ files: [new File([''], 'x.png', { type: 'image/png' })] })
  } catch {
    return false
  }
}
