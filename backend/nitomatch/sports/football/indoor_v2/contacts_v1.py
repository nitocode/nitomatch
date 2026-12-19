"""Contacts V1 decisions. A tick is 100 ms. Inputs use the laboratory 960 x 540 plane."""

import numpy as np


def links(pair):
    for n, cam in enumerate(pair):
        for h, v in enumerate(cam):
            for (x, l, u), (y, r, w) in zip(v["runs"], v["runs"][1:]):
                a, b = l[-1], r[0]
                if x == y or b < 8 or a > 28 or b - a > 15:
                    continue
                s = np.linalg.norm(np.subtract(v["track"][str(a)], v["track"][str(b)]))
                yield n, h, a, b, len(l), len(r), round(abs(u - w), 2), round(s)


def release(q):
    # Last sustained foot contact before a continuous departure.
    ball = {int(k): np.array(v) for k, v in q["ball"].items()}
    for run, j in ((run, v[0]) for run in q["runs"] for v in run[2:]):
        if len(run) < 3 or not all(k in ball for k in range(j - 2, j + 4)):
            continue
        steps = np.diff([ball[k] for k in range(j - 2, j + 4)], axis=0)
        speed = np.linalg.norm(steps, axis=1)
        travel = np.linalg.norm(ball[j + 3] - ball[j])
        if speed[:2].mean() < 0.02 and max(speed[2:]) < 0.12 and travel > 0.08 and travel > 0.8 * sum(speed[2:]):
            return j


def predict(r, q, pair, base, intervals, enabled):
    pred = set(base)
    t = r["time"]
    why = []
    local = [(a / 25 - t, b / 25 - t, k) for a, b, k, *_ in intervals if a / 25 < t + 1 and b / 25 > t - 1.8]
    if "R" in enabled:
        j = release(q)
        if j is not None:
            for i, (a, b, k) in enumerate(local):
                start = (j - 18) / 10
                if k == "auto" and a + 0.8 < start < b and b - start <= 3:
                    local[i] = (a, start, k)
                    why.append(f"reprise {b:.2f} -> {start:.2f}")

    def live(j):
        return not any(a <= (j - 18) / 10 < b for a, b, k in local)

    evidence = list(links(pair))
    if "P" in enabled and not pred and not r["v5"]:
        for n, h, a, b, l, m, d, s in evidence:
            if not (8 <= a <= 28 and 8 <= b <= 28 and live(a) and live(b)):
                continue
            if d > 0.2 or b - a < 3 or s < 70 or s / (b - a) < 10:
                continue
            support = any(
                nn == n and hh != h and abs(aa - a) <= 2 and abs(bb - b) <= 2 and dd < 0.2
                for nn, hh, aa, bb, ll, mm, dd, ss in evidence
            )
            if support or (s >= 250 and max(l, m) >= 4):
                pred.add("passe")
                why.append(f"passe caméra {n + 1} {a}-{b}")
                break
    if (
        "I" in enabled
        and "interception" not in base
        and "passe" in base
        and q["duel"] >= 2
        and q["turn"] > 0.5
        and q["brake"] > 0.25
    ):
        for n, h, a, b, l, m, d, s in evidence:
            if d > 0.7 and 8 <= a <= 28 and b - a <= 6 and live(a) and live(b) and s >= 20:
                pred.add("interception")
                why.append(f"duel caméra {n + 1} {a}-{b}")
                break
    return sorted(pred), why
