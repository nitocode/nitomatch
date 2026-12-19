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
