"""Noise test on calibrated cameras. Supply engine output folders in P3000, FIP, amateur order.

Use the backend environment with PYTHONPATH=backend. Only fully in-frame
trajectories count. This tests the reflection fit with known endpoints,
not the ability to track a ball or locate its initial bounce in footage.
"""

import json
import sys
from pathlib import Path
import numpy as np
from nitomatch.sports.padel import cache, reading
from nitomatch.sports.padel.glass import reflected


def benchmark(folders):
    rng = np.random.default_rng(42)
    results = {}
    for z, d in zip(("p3000", "fip", "amateur"), folders, strict=True):
        cam = cache.load(d)["cam"]
        results[z] = {}
        for axes in [(0, 1), (1, 0), (0,), (1,), ()]:
            ok = double = n = 0
            for i in range(400):
                # Ballistic motion with no drag, restitution varying by impact.
                origin = np.array([rng.choice([0, 10]), rng.choice([0, 20])])
                sign = np.where(origin == 0, 1, -1)
                dur = rng.uniform(0.55, 0.9)
                t = np.arange(0.03, dur, 0.05)
                height = rng.uniform(0.6, 1.7)
                xy = []
                start = []
                end = []
                for axis in (0, 1):
                    if axis in axes:
                        tau = dur * (rng.uniform(0.24, 0.38) if axes.index(axis) == 0 else rng.uniform(0.58, 0.73))
                        e = rng.uniform(0.68, 0.84)
                        v = rng.uniform(3.2, 5.6)

                        def x(ts, tau=tau, v=v, e=e):
                            return np.maximum(v * (tau - ts), e * v * (ts - tau))
                    else:
                        a, b = rng.uniform(0.6, 2.7, 2)

                        def x(ts, a=a, b=b, dur=dur):
                            return a + (b - a) * ts / dur

                    xy.append(origin[axis] + sign[axis] * x(t))
                    start.append(origin[axis] + sign[axis] * x(0))
                    end.append(origin[axis] + sign[axis] * x(dur))
                p = np.array(start + [0.0])
                q = np.array(end + [height])
                obs = cam.project(np.column_stack([*xy, 4.905 * t * (dur - t) + height * t / dur]))
                visible = (obs[:, 0] > 0) & (obs[:, 0] < cam.width) & (obs[:, 1] > 0) & (obs[:, 1] < cam.height)
                if not np.all(visible):
                    continue
                obs = obs + rng.normal(0, cam.width * 0.001, obs.shape)
                direct = reading.flight_between(p, q, dur, t)[0]
                tol = cam.width * 0.006
                err = np.linalg.norm(cam.project(direct) - obs, axis=1) / tol
                wall = reflected(p, q, t, dur, cam, obs, tol, np.sqrt(np.mean(np.minimum(err, 4) ** 2)))[1]
                answer = "_".join(["side", "back"][j] for j in axes) or None
                ok += wall == answer
                double += wall in ("side_back", "back_side")
                n += 1
            results[z][answer or "direct"] = dict(total=n, correct=ok, double=double)
    return results


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    print(json.dumps(benchmark([Path(v) for v in sys.argv[1:]]), indent=2))
