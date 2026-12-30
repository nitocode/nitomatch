import { detailMessage, roomMessage } from './room'

/** kept free by the server too (backend room.py) */
const MARGIN = 1e9

/**
 * Sends a video as the raw body of the request: the server writes it once, in its place (a form would be written
 * twice). With progress, which fetch does not have. What cannot fit is refused before anything is sent: a server
 * that refuses while the browser is still sending only shows as a cut connection.
 */
export async function sendVideo<T>(
  url: string,
  file: File,
  onProgress: (frac: number) => void,
  noAnswer: string,
): Promise<T> {
  const disk: { folder: string; free_bytes: number | null } | null = await fetch('/api/storage')
    .then((r) => (r.ok ? r.json() : null))
    .catch(() => null)
  if (disk && disk.free_bytes !== null && file.size + MARGIN > disk.free_bytes)
    throw new Error(
      roomMessage({ code: 'no_room', folder: disk.folder, needed: file.size + MARGIN, free: disk.free_bytes }),
    )
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total)
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(JSON.parse(xhr.responseText))
      // what the interface's own server answers when it cannot reach the API
      else if (xhr.status >= 502 && xhr.status <= 504) reject(new Error(noAnswer))
      else {
        let msg = `${xhr.status}`
        try {
          msg = detailMessage(JSON.parse(xhr.responseText).detail ?? msg)
        } catch {
          /* ignore */
        }
        reject(new Error(msg))
      }
    }
    xhr.onerror = () => reject(new Error(noAnswer))
    xhr.open('PUT', `${url}?name=${encodeURIComponent(file.name)}`)
    xhr.send(file)
  })
}
