"""Test single and double reflections after a floor bounce against the observed pixels."""

import numpy as np

from .court import WIDTH, LENGTH, NET_Y


def reflected(start, end, samples, seconds, camera, observed, tolerance, direct_error):
    """Unfold the court at each nearby wall. Only accept a material improvement
    with observations on both sides of the reflection, below the glass top.
    The normal component loses speed, the tangential component continues.
    """
    from .reading import flight_between

    best, wall = direct_error, None
    if len(samples) < 6 or direct_error < 0.85 or seconds < 0.18:
        return best, wall
    for axis, plane in ((0, 0), (0, WIDTH), (1, 0 if start[1] < NET_Y else LENGTH)):
        a, b = start[axis] - plane, end[axis] - plane
        if a * b <= 0 or abs(a) > 4 or abs(b) > 4:
            continue
        target = end.copy()
        target[axis] = plane - b / 0.76
        path, speed = flight_between(start, target, seconds, samples)
        beyond = (path[:, axis] - plane) * a < 0
        if speed > 40 or beyond.sum() < 2 or (~beyond).sum() < 2:
            continue
        hit = path[np.argmin(abs(path[:, axis] - plane))]
        if not 0.08 < hit[2] < 3 or (axis == 0 and abs(hit[1] - NET_Y) < 6):
            continue
        path[beyond, axis] = plane - 0.76 * (path[beyond, axis] - plane)
        residual = np.linalg.norm(camera.project(path) - observed, axis=1) / tolerance
        error = float(np.sqrt(np.mean(np.minimum(residual, 4) ** 2)))
        if error < 1.5 and error + 0.4 < best:
            best, wall = error, "side" if axis == 0 else "back"
    if len(samples) >= 7 and best > 0.5:
        planes = np.where(start[:2] < [WIDTH / 2, NET_Y], 0.0, [WIDTH, LENGTH])
        a, b = start[:2] - planes, end[:2] - planes
        if np.all(a * b > 0) and np.max(np.abs([a, b])) <= 4:
            target = end.copy()
            target[:2] = planes - b / 0.76
            path, speed = flight_between(start, target, seconds, samples)
            if speed <= 40:
                # The two panes need not absorb the same fraction of speed.
                # Compare the drag model with short, nearly ballistic legs.
                restitution = np.array([[x, y] for x in (0.68, 0.76, 0.84) for y in (0.68, 0.76, 0.84)])
                linear = a - (a + b / restitution[:, None, :]) * (samples[:, None] / seconds)
                delta = np.concatenate([(path[None, :, :2] - planes), linear])
                losses = np.vstack(([0.76, 0.76], restitution))
                beyond = delta * a < 0
                legs = beyond.sum(axis=2)
                valid = np.logical_and.reduce([(legs == i).sum(axis=1) >= 2 for i in range(3)])
                heights = path[np.argmin(abs(delta), axis=1), 2]
                valid &= np.all((heights > 0.08) & (heights < 3), axis=1)
                if valid.any():
                    paths = np.broadcast_to(path, (int(valid.sum()), *path.shape)).copy()
                    paths[:, :, :2] = planes + np.where(
                        beyond[valid], -losses[valid, None, :] * delta[valid], delta[valid]
                    )
                    pixels = camera.project(paths.reshape(-1, 3)).reshape(len(paths), -1, 2)
                    residual = np.linalg.norm(pixels - observed, axis=2) / tolerance
                    errors = np.sqrt(np.mean(np.minimum(residual, 4) ** 2, axis=1))
                    k = int(np.argmin(errors))
                    if errors[k] < 1.2 and errors[k] + 0.5 < best:
                        x, y = beyond[valid][k].sum(axis=0)
                        return float(errors[k]), "side_back" if x > y else "back_side"
    return best, wall


def spots(frame):
    """Centres and equivalent radii of bright yellow objects on a 640px view."""
    import cv2

    im = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)[90:]
    mask = cv2.inRange(cv2.cvtColor(im, cv2.COLOR_BGR2HSV), (18, 82, 125), (55, 255, 255))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    return [
        (x + w / 2, y + 90 + h / 2, float(np.sqrt(n / np.pi)))
        for x, y, w, h, n in stats
        if 5 <= n <= 200 and 2 <= w <= 23 and 2 <= h <= 23 and max(w, h) <= 3 * min(w, h)
    ][:24]


def _leg(frames, f, center, step, count):
    """Follow a moving blob away from a possible reflection in either direction."""
    p = np.asarray(center)
    options = []
    for q in frames[f + step]:
        v = np.subtract(q, p)
        if not (3 < np.linalg.norm(v[:2]) < 45 and 0.60 < q[2] / p[2] < 1.13):
            continue
        path = [p, np.asarray(q)]
        for j in range(2, count + 1):
            target = path[-1] + v
            choices = frames[f + step * j]
            if not choices:
                break

            def cost(x):
                return np.linalg.norm(np.subtract(x[:2], target[:2])) + 3 * abs(x[2] - path[-1][2])

            b = min(choices, key=cost)
            if cost(b) > max(18, 1.05 * np.linalg.norm(v[:2]) + 6) or b[2] > 1.15 * p[2]:
                break
            path.append(np.asarray(b))
            v = (path[-1] - p) / j
        if len(path) == count + 1 and path[-1][2] < 0.85 * p[2] and np.linalg.norm(path[-1][:2] - p[:2]) > 30:
            options.append(path)
    return options


def back_contacts(frames, sps):
    """Near back glass: apparent ball size peaks as depth reverses.
    Require movement on both legs and reversal of horizontal perspective.
    """
    count = max(3, round(0.2 * sps))
    for f in range(count, len(frames) - count):
        for p in frames[f]:
            if p[2] < 3.2 or abs(p[0] - 320) < 90:
                continue
            if any(abs(q[0] - p[0]) + abs(q[1] - p[1]) < 3 for j in (f - 2, f + 2) for q in frames[j]):
                continue
            for a in _leg(frames, f, p, -1, count):
                for b in _leg(frames, f, p, 1, count):
                    if min((p[0] - q[-1][0]) * np.sign(p[0] - 320) for q in (a, b)) > 12:
                        yield f, p


def recover(rallies, signs, frames):
    """Match a near-wall reversal to the following stroke, never to the
    racket at the reversal itself. Keep the impact timestamp for review.
    """
    from .events import _add
    from .reading import _at_depth
    from .touch import Touch

    s, pl, cam = signs.sps, signs.players, signs.cam
    last = -s
    for f, p in back_contacts(frames, s):
        if f - last < 0.35 * s:
            continue
        r = next((r for r in rallies if r.f0 < f < r.f_end), None)
        if r is None or any(abs(h.f - f) < 0.3 * s for h in r.hits):
            continue
        xy = np.array([p[0] * cam.width / 640, p[1] * cam.height / 360])
        wall = _at_depth(cam, xy, 0.0)
        if wall is None or not (0 < wall[0] < WIDTH and 0.12 < wall[2] < 3):
            continue
        # The spot must be consistent with a ball at the back plane.
        radius = abs(cam.project(np.array([wall + [0.033, 0, 0]]))[0, 0] - xy[0]) * 640 / cam.width
        if not 0.65 * radius < p[2] < 1.85 * radius:
            continue
        hit = next((h for h in r.hits if h.f > f), None)
        if hit and hit.f - f < 0.95 * s and hit.end == 0 and hit.pos[1] < 4:
            target = hit
        else:
            stop = min(r.f_end, f + round(0.9 * s), hit.f - round(0.3 * s) if hit else r.f_end)
            start = f + round(0.25 * s)
            candidates = []
            for k in np.flatnonzero(pl.side == 0):
                for i in range(start, stop):
                    x, y = pl.pos[k, i, :2]
                    v = float(np.exp(signs.swings.fast[k, i]))
                    if v >= 2.55 and 0 < y < 3.5 and abs(x - wall[0]) < 2:
                        candidates.append((v, i, int(k)))
            if not candidates:
                continue
            top = max(c[0] for c in candidates)
            strong = [c for c in candidates if c[0] >= top * 0.98]
            _, i, k = strong[len(strong) // 2]
            if any(f < c <= i for c in signs.cuts):
                continue
            state = (r.f_end, r.net, r.twice)
            _add(r, [Touch(i, k, 0, 1.0, None)], signs)
            r.f_end, r.net, r.twice = state
            target = r.hits[-1]
            r.hits.sort(key=lambda h: h.f)
        if any(f < c <= target.f for c in signs.cuts):
            continue
        previous = target.detail.get("wall")
        if previous == "side":
            side = target.detail.get("wall_t")
            back = round(f / s, 3)
            if side is None or not 0.10 <= abs(side - back) <= 0.8 or min(wall[0], WIDTH - wall[0]) > 4:
                continue
            target.detail.pop("wall_t")
            target.detail.update(wall="side_back" if side < back else "back_side", wall_times=sorted([side, back]))
        elif previous not in (None, "unknown", "back"):
            continue
        else:
            target.detail.update(wall="back", wall_t=round(f / s, 3))
        target.bounced = True
        last = f


def mirrored(h, prev, cands, cam, sps):
    """The ball and its mirror image coincide at side-glass contact.
    Fit their separation before and after the instant of contact. The two
    slopes should have opposite signs and meet at the same time.
    """
    if h.detail.get("wall") or h.f - prev.f < 0.65 * sps or h.end == prev.end:
        return
    pairs = []
    for f in range(max(prev.f + 1, h.f - round(1.6 * sps)), h.f):
        a = cands[f]
        if len(a) != 2:
            continue
        x, y = a[:, :2].mean(axis=0)
        if abs(a[0, 1] - a[1, 1]) > 0.008 * cam.height or abs(x / cam.width - 0.5) < 0.2:
            continue
        if (x / cam.width - 0.5) * (h.pos[0] - WIDTH / 2) < 0:
            continue
        pairs.append((f, abs(a[0, 0] - a[1, 0]) / cam.width))
    if len(pairs) < 6:
        return
    times, gaps = np.array(pairs).T
    times = (times - h.f) / sps
    for i in range(3, len(times) - 2):
        a, b = slice(max(0, i - 5), i), slice(i, i + 5)
        if times[i] - times[i - 1] > 0.28 or times[i] > -0.08:
            continue
        if np.any(np.diff(gaps[a]) >= 0) or np.any(np.diff(gaps[b]) <= 0):
            continue
        m, c = np.polyfit(times[a], gaps[a], 1)
        n, d = np.polyfit(times[b], gaps[b], 1)
        if m > -0.18 or n < 0.12 or min(gaps[i - 1 : i + 1]) > 0.08:
            continue
        left, right = -c / m, -d / n
        contact = (left + right) / 2
        if abs(left - right) > 0.09 or not times[i - 1] - 0.04 < contact < times[i] + 0.04:
            continue
        h.detail.update(wall="side", wall_t=round(h.f / sps + contact, 3))
        h.bounced = True
        return
