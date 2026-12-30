import { i18n } from '../i18n'

/** Not enough room on the disk of the data folder, as the server says it (backend room.py). */
export interface NoRoom {
  code: 'no_room'
  folder: string
  /** bytes; null when the disk filled up on the way */
  needed: number | null
  free: number | null
}

/** Said in the language of the interface. */
export function roomMessage(room: NoRoom): string {
  const { t, n } = i18n.global
  const gb = (bytes: number | null) => n(Math.round((bytes ?? 0) / 1e8) / 10)
  const said =
    room.needed === null
      ? t('room.full', { folder: room.folder, free: gb(room.free) })
      : t('room.short', { folder: room.folder, needed: gb(room.needed), free: gb(room.free) })
  return `${said} ${t('room.fix')}`
}

/** The message of the `detail` of a refused request. */
export function detailMessage(detail: unknown): string {
  if (typeof detail === 'string') return detail
  if ((detail as NoRoom | null)?.code === 'no_room') return roomMessage(detail as NoRoom)
  return JSON.stringify(detail)
}
