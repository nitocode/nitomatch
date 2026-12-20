# Indoor five-a-side V2

Experimental worker profile for two calibrated fixed cameras and two teams of five.
The default football path is unchanged. Set the job setting `football_profile` to
`indoor-v2` only on a CUDA worker with provisioned weights. A local Python caller
can use `nitomatch.sports.football.indoor_v2.start(app, match)` on an isolated match.
This reruns detection and dependent stages. Use synchronized videos at normal
frame rates. This version has no automatic fallback for time-lapse cameras.

Set `NITOMATCH_INDOOR_WEIGHTS` to a trusted directory containing `best.pth`
and `five.pt`. The package checks both SHA-256 digests before launching.
Weights are distributed separately. Provision the usual RF-DETR models as well.

The worker additionally sends `indoor-v2.json`. Each item spans two seconds
starting at `start + id * window_s`, clipped to `end`. The actions list uses
`passe`, `tir` and `interception`. Empty means no proposal. Review flags
are heuristics. Classic events and dashboard statistics remain separate.

## Shots read from the strike (2.1)

A shot is struck hard: the ball blurs, the detector sees it faintly or not at
all, and the classic events read "a pass nobody got, then an interception by an
opponent". Since version 2.1 (`"version": "2.1"` in `indoor-v2.json`) the last
step ends with `strikes.py`, which reads the shot from the strike itself. It
uses the tracks, the raw detections and the classic events: no video is read
again, and it takes about a second for five minutes of match.

- A failed pass that ends in front of the goal its team attacks, in an
  opponent's feet, with the ball never seen sharp on its way nor again where it
  was struck, is a shot. When no flight was seen either, the window is flagged
  for review (`tir déduit sans vol vu`).
- A fast straight run (40 km/h and more) of faint detections leaving the player
  who had the ball, towards that goal, while the ball is seen sharp nowhere
  else, is a shot. This reading is off when a camera gives fewer than 10 frames
  a second: it could not tell that the ball is elsewhere.
- A close-range strike made only by a mark of the pitch that the detector takes
  for a ball all match long is removed.

When the shot was a failed pass of the classic events, that pass leaves its
window; a goalkeeper's stop on the line is no interception, a defender's block
further out is one.

Measured on one match (one hall, two fixed cameras, 16 December 2026), on
windows validated blind by a person, before then after:

| | 5 min 20 used to set it (70 windows) | sealed exam, five other parts (63 windows) | the exam's windows, this engine end to end |
|---|---|---|---|
| Shots found | 0 of 7, then 6 of 7 | 3 of 10, then 9 of 10 | 3 of 10, then 8 of 10 |
| False shots | 2, then 0 | 1, then 2 | 1, then 2 |
| False alerts, all actions | 13, then 7 | 5, then 4 | 6, then 6 |
| Passes found | 24 of 31, then 24 of 31 | 23 of 29, then 21 of 29 | 23 of 29, then 22 of 29 |
| Interceptions found | 4 of 16, then 5 of 16 | 1 of 5, then 1 of 5 | 1 of 5, then 1 of 5 |

The sealed exam: five parts of 5 min 20 never looked at before, the answers of
both versions frozen and the rule written before the person answered. The two
versions differ there on 11 windows of 780. The first two columns come from the
chain this reading was written on, which ran an earlier engine. The last one is
this profile run end to end, detection included, on the exam's videos: its
classic events differ a little from the earlier engine's, one of the shots is
not found, and the reading changes 14 windows of 800. That run took 66 minutes
of computing per hour of match on an RTX 4060 laptop. Three other validated
sets (two of 30 November, one of 7 December with a camera at 2 frames a second)
come out unchanged. Known weak points: when a pass and a shot share a window
the pass can be lost, interceptions stay weak, and nothing was measured in
another hall.
