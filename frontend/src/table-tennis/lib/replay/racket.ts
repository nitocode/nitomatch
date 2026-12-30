// The size of a table tennis racket, in the hand that holds it (lib/figure/rig.ts).
import { Vector3 } from 'three'
import { HELD, HOLD } from '../../../lib/figure/rig'

/** from the middle of the hand to the middle of the blade */
export const REACH = 0.122
export const BLADE = new Vector3(0, 0, REACH).applyQuaternion(HOLD).add(HELD)
export const BLADE_THICK = 0.013
