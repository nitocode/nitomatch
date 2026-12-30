"""Evaluate match.json files on manually reviewed excerpts. No footage is stored in the repository.

Run with one or more pairs of a clip ID and a path to the engine result, e.g.
python scripts/padel_review.py fip path/to/match.json
"""

import json
import sys
from pathlib import Path


def overlap(a, b):
    """Temporal intersection over union."""
    return max(0, min(a[1], b[1]) - max(a[0], b[0])) / max(0.001, max(a[1], b[1]) - min(a[0], b[0]))


def pair(ref, found, quality):
    """Chronological one-to-one matching, maximizing count first, then total quality."""
    row = [(0, 0.0, ())] * (len(found) + 1)
    for i, a in enumerate(ref):
        prev, row = row, [row[0]]
        for j, b in enumerate(found):
            best = max(prev[j + 1], row[-1])
            q = quality(a, b)
            if q is not None:
                count, value, pairs = prev[j]
                best = max(best, (count + 1, value + q, pairs + ((i, j),)))
            row.append(best)
    return row[-1][2]


def evaluate(ref, match):
    if match["sport"] != "padel" or abs(match["video"]["duration_s"] - ref["seconds"]) > 0.25:
        raise ValueError("Check sport and clip duration")
    intervals = [(p["t0"], p["t1"]) for p in match["points"]]
    hits = [h for p in match["points"] for r in p["rallies"] for h in r["hits"]]
    points = pair(ref["points"], intervals, lambda a, b: overlap(a, b) if overlap(a, b) >= 0.5 else None)
    # Match the closest impacts independently of their predicted label.
    shots = pair(ref["shots"], hits, lambda a, h: -abs(a[0] - h["t"]) if abs(a[0] - h["t"]) <= 0.30 + 1e-9 else None)
    labels = {i: hits[j]["kind"] for i, j in shots}
    groups = {}
    for i, (_, kind) in enumerate(ref["shots"]):
        groups.setdefault(kind, []).append(i)
    extra = {}
    if "winners" in ref:
        known = {i: w for i, w in enumerate(ref["winners"]) if w is not None}
        ends = {i: match["points"][j]["winner_end"] for i, j in points if not match["points"][j].get("incomplete")}
        walls = [h for h in hits if h.get("wall")]
        glass = pair(
            ref["glass"], walls, lambda a, h: -abs(a[0] - h["t"]) if abs(a[0] - h["t"]) <= 0.30 + 1e-9 else None
        )
        if ref.get("score_masked") and any(p.get("broadcast_winner_end") is not None for p in match["points"]):
            raise ValueError("Unexpected TV result in a masked evaluation")
        extra = {
            "winners_reviewed": len(known),
            "winners_matched": sum(i in ends for i in known),
            "winners_correct": sum(ends.get(i) == w for i, w in known.items()),
            "winner_errors": [[ref["points"][i], w, ends.get(i)] for i, w in known.items() if ends.get(i) != w],
            "glass_reviewed": len(ref["glass"]),
            "glass_proposed": len(walls),
            "glass_found": len(glass),
            "glass_details": [
                [ref["glass"][i], walls[j]["t"], walls[j]["wall"], walls[j].get("wall_t")] for i, j in glass
            ],
        }
    return {
        **extra,
        "points": len(points),
        "reference": len(ref["points"]),
        "proposed": len(intervals),
        "shots_found": len(shots),
        "by_kind": {
            kind: {
                "reviewed": len(indices),
                "found": sum(i in labels for i in indices),
                "correct": sum(labels.get(i) == kind for i in indices),
            }
            for kind, indices in groups.items()
        },
        "shots_correct": sum(labels.get(i) == kind for i, (_, kind) in enumerate(ref["shots"])),
        "shots_reviewed": len(ref["shots"]),
        "missed_points": [a for i, a in enumerate(ref["points"]) if i not in dict(points)],
        "extra_intervals": [a for j, a in enumerate(intervals) if j not in dict(points).values()],
        "shot_errors": [(t, kind, labels.get(i)) for i, (t, kind) in enumerate(ref["shots"]) if labels.get(i) != kind],
    }


if __name__ == "__main__":
    refs = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8-sig"))
    if len(sys.argv) < 3 or len(sys.argv) % 2 == 0:
        sys.exit(__doc__)
    for key, path in zip(sys.argv[1::2], sys.argv[2::2]):
        print(key, json.dumps(evaluate(refs[key], json.loads(Path(path).read_text(encoding="utf-8")))))
