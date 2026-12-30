"""3D ball flights from a single camera.

Between two hits a tennis ball feels gravity, air drag (quadratic in speed, a = g - k |v| v with
k = rho Cd A / 2m ~ 0.02 /m: a 150 km/h serve loses about a quarter of its speed before it bounces) and bounces
on the court (the vertical speed comes back at ~75 %, the horizontal at ~70 %: ITF ball and court-pace tests).
Topspin pulls the ball down and slice holds it up (Magnus): at 110 km/h a topspin forehand falls almost twice as
fast as gravity alone would have it, so one number says how much. A flight is described by where it leaves the racket
p0, its velocity v0 and that lift (7 numbers), found by
matching the projected flight to the ball seen in the picture, with soft priors that the ball leaves the hitter's
racket and reaches the next hitter's racket. Gravity gives the metric scale, which is what makes depth
recoverable from one camera (as for the shuttle in badminton).

From a fitted flight: where it bounces (in or out, even when the bounce itself is hidden), its height and
clearance over the net, its speed off the racket and at the bounce, the contact height.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nitobad.cancel import checkpoint

from .camera import Camera, net_height
from .court import LENGTH, NET_Y, WIDTH

G = 9.81
DRAG_K = 0.0195  # 1/m: rho 1.2 kg/m3, Cd 0.55, ball 6.7 cm and 57.5 g
BOUNCE_Z = 0.75  # vertical speed kept by a bounce
BOUNCE_H = 0.70  # horizontal speed kept by a bounce
SUB = 2  # integration steps per sample (within 5 cm of a hundred steps up to the bounce)
PX_SIGMA = 3.0  # ball position noise, pixels of a 1080p picture
ROBUST_C = 2.0
PM_SIGMA = 0.06  # and metres: close to the camera a fast ball is a long smear
LIFT_SIGMA, LIFT_MAX = 0.004, 0.011  # 1/m, like DRAG_K: lift coefficients reach ~0.3 with heavy spin
MAX_V0 = 75.0  # m/s (270 km/h, above the fastest serve)
_GVEC = np.array([0.0, 0.0, -G])
_LO = np.array([-8, -12, 0.0, -MAX_V0, -MAX_V0, -40.0, -LIFT_MAX])
_HI = np.array([WIDTH + 8, LENGTH + 12, 3.6, MAX_V0, MAX_V0, 40.0, LIFT_MAX])
_EPS = np.array([1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2, 1e-5])


# ------------------------------------------------------------------ physics
def simulate(p0: np.ndarray, v0: np.ndarray, n: int, fps: float, sub: int = SUB, bounces: int = 2, lift=0.0):
    """Positions at frames 0..n after the start, batched: (B, 3) -> (B, n + 1, 3), and the (fractional) frame of
    the first bounce of each (B,) (inf: none within n frames). `lift`: 1/m, below 0 for topspin; gone at the bounce."""
    p = np.array(p0, dtype=np.float64, ndmin=2)
    v = np.array(v0, dtype=np.float64, ndmin=2)
    B = p.shape[0]
    h = 1.0 / (fps * sub)
    out = np.empty((B, n + 1, 3))
    out[:, 0] = p
    first = np.full(B, np.inf)
    left = np.full(B, bounces)
    lift = np.broadcast_to(np.asarray(lift, dtype=np.float64), (B,)).copy()[:, None]
    for i in range(1, n + 1):
        for s in range(sub):
            sp = np.linalg.norm(v, axis=1, keepdims=True)
            flat = np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-6)[:, None]
            up = np.concatenate([-v[:, 2:] * v[:, :2] / flat, flat], axis=1)  # across the flight, as long as v
            a = _GVEC - DRAG_K * sp * v + lift * sp * up
            v_new = v + a * h
            p_new = p + 0.5 * (v + v_new) * h
            hit = (p_new[:, 2] < 0) & (v_new[:, 2] < 0) & (left > 0)
            if hit.any():
                frac = p[hit, 2] / np.maximum(p[hit, 2] - p_new[hit, 2], 1e-12)
                t_b = (i - 1) + (s + frac) / sub
                first[hit] = np.minimum(first[hit], np.where(np.isinf(first[hit]), t_b, first[hit]))
                vb = v_new[hit]
                vb[:, 2] = -BOUNCE_Z * vb[:, 2]
                vb[:, :2] *= BOUNCE_H
                pb = p_new[hit]
                pb[:, 2] = -BOUNCE_Z * pb[:, 2]
                v_new[hit] = vb
                p_new[hit] = pb
                left[hit] -= 1
                lift[hit] = 0.0
            p, v = p_new, v_new
        out[:, i] = p
    return out, first


def _batched_lm(fun, X0: np.ndarray, lo: np.ndarray, hi: np.ndarray, iters: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Levenberg-Marquardt on several starting points at once (all starts and finite-difference columns go through
    the simulator in one batch). `fun` maps (B, P) parameters to (B, m) residuals."""
    X = np.clip(np.array(X0, dtype=np.float64), lo, hi)
    M, P = X.shape
    lam = np.full(M, 1e-2)
    cost = 0.5 * (fun(X) ** 2).sum(1)
    active = np.ones(M, bool)
    eye = np.eye(P)
    eps = _EPS[:P]
    for _ in range(iters):
        idx = np.nonzero(active)[0]
        if not len(idx):
            break
        Xa = X[idx]
        batch = np.concatenate([Xa[:, None, :], Xa[:, None, :] + eye[None] * eps[None, :, None]], axis=1)
        R = fun(batch.reshape(-1, P)).reshape(len(idx), P + 1, -1)
        r0 = R[:, 0]
        J = ((R[:, 1:] - r0[:, None]) / eps[None, :, None]).transpose(0, 2, 1)
        JTJ = J.transpose(0, 2, 1) @ J
        g = (J.transpose(0, 2, 1) @ r0[..., None])[..., 0]
        D = np.einsum("kii->ki", JTJ) + 1e-9
        A = JTJ + lam[idx, None, None] * (D[:, :, None] * eye[None])
        try:
            dx = -np.linalg.solve(A, g[..., None])[..., 0]
        except np.linalg.LinAlgError:
            dx = -g / D
        Xn = np.clip(Xa + dx, lo, hi)
        cn = 0.5 * (fun(Xn) ** 2).sum(1)
        better = cn < cost[idx]
        gain = np.where(better, (cost[idx] - cn) / np.maximum(cost[idx], 1e-12), 0.0)
        X[idx[better]] = Xn[better]
        cost[idx[better]] = cn[better]
        lam[idx] = np.where(better, lam[idx] * 0.3, lam[idx] * 8.0)
        done = (better & (gain < 1e-4)) | (lam[idx] > 1e7)
        active[idx[done]] = False
    return X, cost


# ------------------------------------------------------------------- flights
@dataclass
class Flight:
    f0: int  # hit sample (start of the flight)
    f1: int  # next hit, or last sample used
    p0: np.ndarray
    v0: np.ndarray
    n_obs: int
    rms_px: float
    path: np.ndarray = field(repr=False, default=None)  # (m, 3) per sample from f0
    bounce: tuple[float, float] | None = None  # first bounce (court metres)
    bounce_f: float = -1.0  # sample of the first bounce (fractional)
    bounce_seen: bool = False  # the ball is seen around the bounce: a measured, not extrapolated, landing
    net_z: float | None = None  # height when crossing the net plane
    net_x: float | None = None
    apex: float = 0.0
    speed_bounce: float = 0.0  # m/s just before the bounce
    outliers: int = 0
    first_gap: int = 0  # samples between the hit and the first observation
    lift: float = 0.0  # 1/m: below 0 topspin, above slice
    ok: bool = False
    speed_ok: bool = False

    @property
    def speed_kmh(self) -> float:
        return float(np.linalg.norm(self.v0) * 3.6)

    @property
    def elevation_deg(self) -> float:
        h = float(np.hypot(self.v0[0], self.v0[1]))
        return float(np.degrees(np.arctan2(self.v0[2], max(h, 1e-6))))

    @property
    def net_clearance(self) -> float | None:
        if self.net_z is None or self.net_x is None:
            return None
        return float(self.net_z - net_height(self.net_x))

    def at(self, f: int) -> np.ndarray | None:
        i = f - self.f0
        if self.path is None or i < 0 or i >= len(self.path):
            return None
        return self.path[i]

    def to_json(self, fps: float) -> dict:
        nc = self.net_clearance
        return {
            "speed_kmh": round(self.speed_kmh, 1),
            "speed_bounce_kmh": round(self.speed_bounce * 3.6, 1),
            "elevation_deg": round(self.elevation_deg, 1),
            "contact_z": round(float(self.p0[2]), 2),
            "apex_m": round(self.apex, 2),
            "net_clearance_m": None if nc is None else round(nc, 2),
            "bounce": None if self.bounce is None else [round(v, 2) for v in self.bounce],
            "bounce_t": round(self.bounce_f / fps, 2) if self.bounce_f >= 0 else None,
            "bounce_seen": self.bounce_seen,
            "n_obs": self.n_obs,
            "rms_px": round(self.rms_px, 1),
            "lift": round(self.lift, 4),
            "ok": self.ok,
            # the fitted flight, every other sample from the hit (court metres, z up): the replay draws it
            **(
                {"path": np.round(self.path[::2], 2).tolist(), "path_dt": round(2 / fps, 4)}
                if self.ok and self.path is not None
                else {}
            ),
        }


class FlightFitter:
    def __init__(self, cam: Camera, fps: float):
        self.cam = cam
        self.fps = fps
        self.px = max(float(cam.height), 1.0) / 1080.0

    def _sigma(self, pts: np.ndarray) -> np.ndarray:
        """Noise of the ball's place, in pixels of this picture, for balls at `pts`."""
        far = np.maximum(np.linalg.norm(pts - self.cam.center, axis=-1), 1.0)
        return np.maximum(PX_SIGMA * self.px, PM_SIGMA * float(self.cam.K[0, 0]) / far)

    def _residuals(self, th, n, obs_i, obs_uv, start, end):
        th = np.atleast_2d(th)
        path, _ = simulate(th[:, :3], th[:, 3:6], n, self.fps, lift=th[:, 6])
        res = []
        if len(obs_i):
            pts = path[:, obs_i]
            e = np.linalg.norm(self.cam.project(pts) - obs_uv[None], axis=2) / self._sigma(pts)
            res.append(np.sqrt(2 * ROBUST_C**2 * (np.sqrt(1 + (e / ROBUST_C) ** 2) - 1)))
        sxy, sz, s_xy, s_z = start
        res.append((th[:, :2] - sxy) / s_xy)
        res.append(((th[:, 2] - sz) / s_z)[:, None])
        if end is not None:
            exy, ez, e_xy, e_z = end
            pe = path[:, n]
            res.append((pe[:, :2] - exy) / e_xy)
            res.append(((pe[:, 2] - ez) / e_z)[:, None])
        res.append(th[:, 6:7] / LIFT_SIGMA)
        sp = np.linalg.norm(th[:, 3:6], axis=1)
        res.append((np.maximum(sp - MAX_V0, 0.0) / 3.0)[:, None])
        return np.concatenate(res, axis=1)

    def fit(
        self,
        f0: int,
        f1: int,
        obs_f: np.ndarray,
        obs_uv: np.ndarray,
        start: tuple,
        end: tuple | None,
        target: np.ndarray | None = None,
    ) -> Flight | None:
        """One flight from sample f0 (the hit) to f1 (the next hit, or the last sample to explain when `end` is
        None). start / end: (xy, z, sigma_xy, sigma_z) priors on the racket positions. target: a court point the
        ball heads to (the opponent's half), for the starting guesses."""
        checkpoint()
        obs_f = np.asarray(obs_f, dtype=int)
        obs_uv = np.asarray(obs_uv, dtype=np.float64)
        n = int(f1 - f0)
        if n < 3 or len(obs_f) < 3:
            return None
        obs_i = obs_f - f0
        sxy, sz = np.asarray(start[0], float), float(start[1])
        if target is None:
            target = np.array([WIDTH / 2, LENGTH - sxy[1] if abs(sxy[1] - NET_Y) > 1 else NET_Y])
        T = n / self.fps
        p0s = [np.r_[sxy, np.clip(sz, 0.1, 3.4)]]
        # the first sight of the ball, at the hitter's depth: a start that already projects right
        if obs_i[0] <= max(4, int(0.15 * self.fps)):
            c, ray = self.cam.ray(obs_uv[0])
            if abs(ray[1]) > 1e-3:
                s_ = (sxy[1] - c[1]) / ray[1]
                q = c + s_ * ray
                if s_ > 0 and 0.1 < q[2] < 3.6 and abs(q[0] - sxy[0]) < 3.0:
                    p0s.append(q)
        inits = []
        for p in p0s:
            to = np.asarray(target if end is None else end[0], float) - p[:2]
            far = max(float(np.linalg.norm(to)), 1e-6)
            if end is not None:
                # drag and gravity leave one flight between two points in a given time; when the end is a racket the
                # ball may have bounced on the way: flatter starts too
                v = (np.exp(DRAG_K * min(far, 40)) - 1) / (DRAG_K * max(T, 1e-3))
                vz = (float(end[1]) - p[2] + 0.5 * G * T * T) / T
                speeds = [(v, vz), (v * 1.1, vz - 2.0)] if end[3] < 0.2 else [
                    (v * k, z) for k in (0.8, 1.15) for z in (-4.0, 1.0, 5.0, 10.0)]  # fmt: skip
            else:
                speeds = [(v, z) for v in (12.0, 22.0, 35.0) for z in (-4.0, 1.0, 5.0, 10.0)]
            inits += [np.r_[p, to / far * v, vz, 0.0] for v, vz in speeds]
        inits = np.array(inits)

        def fun(th, oi=obs_i, ouv=obs_uv):
            return self._residuals(th, n, oi, ouv, start, end)

        X, cost = _batched_lm(fun, inits, _LO, _HI, iters=25)
        best = X[int(np.argmin(cost))]
        outliers = 0
        if len(obs_i) >= 6:
            path, _ = simulate(best[:3], best[3:6], n, self.fps, lift=best[6])
            err = np.linalg.norm(self.cam.project(path[0, obs_i]) - obs_uv, axis=1) / self._sigma(path[0, obs_i])
            keep = err < max(5.0, 3 * float(np.median(err)))
            if 0 < (~keep).sum() and keep.sum() >= 5:
                obs_f, obs_i, obs_uv = obs_f[keep], obs_i[keep], obs_uv[keep]
                X, _ = _batched_lm(
                    lambda th: self._residuals(th, n, obs_i, obs_uv, start, end), best[None], _LO, _HI, 25
                )
                best = X[0]
                outliers = int((~keep).sum())
        path, _ = simulate(best[:3], best[3:6], n, self.fps, lift=best[6])
        err = np.linalg.norm(self.cam.project(path[0, obs_i]) - obs_uv, axis=1) / self.px
        rms = float(np.sqrt(np.mean(np.minimum(err, 60) ** 2)))
        off = err * self.px / self._sigma(path[0, obs_i])  # in noises
        fl = Flight(
            f0=int(f0),
            f1=int(f1),
            p0=best[:3].copy(),
            v0=best[3:6].copy(),
            lift=float(best[6]),
            n_obs=int(len(obs_i)),
            rms_px=rms,
            outliers=outliers,
            first_gap=int(obs_i[0]),
        )
        self._extend(fl, obs_i)
        span = (obs_i[-1] - obs_i[0]) / self.fps
        fl.ok = bool(
            fl.n_obs >= 5
            and float(np.sqrt(np.mean(np.minimum(off, 20) ** 2))) <= 2.7
            and span >= 0.15
            and outliers <= 0.3 * (fl.n_obs + outliers)
            and float(np.linalg.norm(best[:2] - sxy)) < 2.5
            and fl.speed_kmh < 260
        )
        fl.speed_ok = bool(fl.ok and fl.first_gap <= max(3, round(0.1 * self.fps)))
        return fl

    def _extend(self, fl: Flight, obs_i: np.ndarray, max_s: float = 4.0) -> None:
        """Fly on: first bounce, net crossing, apex."""
        m = int(max(fl.f1 - fl.f0, max_s * self.fps))
        path, first = simulate(fl.p0, fl.v0, m, self.fps, lift=fl.lift)
        path = path[0]
        fb = float(first[0])
        if np.isfinite(fb):
            j = int(np.floor(fb))
            a = fb - j
            pt = path[j] + a * (path[min(j + 1, m)] - path[j])
            fl.bounce = (float(pt[0]), float(pt[1]))
            fl.bounce_f = fl.f0 + fb
            vel = (path[j] - path[max(j - 1, 0)]) * self.fps
            fl.speed_bounce = float(np.linalg.norm(vel))
            # seen around it: observations on both sides of the bounce, close to it
            fl.bounce_seen = bool(
                len(obs_i)
                and (obs_i <= fb).any()
                and (obs_i >= fb).any()
                and np.min(np.abs(obs_i - fb)) <= max(2, 0.08 * self.fps)
            )
        keep = int(max(fl.f1 - fl.f0, np.ceil(fb) + 1 if np.isfinite(fb) else 0)) + 1
        fl.path = path[: min(keep, len(path))]
        upto = int(np.ceil(fb)) + 1 if np.isfinite(fb) else len(path)
        fl.apex = float(path[:upto, 2].max())
        side0 = np.sign(fl.p0[1] - NET_Y)
        cross = np.nonzero(np.sign(path[:upto, 1] - NET_Y) != side0)[0]
        if len(cross) and cross[0] > 0:
            j = int(cross[0])
            a = (NET_Y - path[j - 1, 1]) / (path[j, 1] - path[j - 1, 1])
            pt = path[j - 1] + a * (path[j] - path[j - 1])
            fl.net_z, fl.net_x = float(pt[2]), float(pt[0])
