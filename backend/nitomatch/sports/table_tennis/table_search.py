"""The table looked for along a video (find_table.py does it in one picture), and the picture that shows it best.

A player often hides a corner, an edge is lost in the light of a moment, and a video may open on a close-up. So several
pictures are looked at, spread over the video, and the best is proposed. The page looks at one picture per request
(`step`), to say how far it is; `search` does it all at once, for evaluate.py.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

START_S = 5.0  # the first picture looked at (setup page: TableTennisSetup.vue)
SHARES = (0.5, 0.25, 0.75, 0.12, 0.62, 0.37, 0.87)  # the next ones, of the video: each far from those before
SAME = 0.05  # of a table's longest side: how far its corners may be from a picture to another
CLEAR = 0.9  # of each side of the table: seen this much, no better picture is needed


def moments(start: float, duration: float) -> list[float]:
    return [start, *(s * duration for s in SHARES)]


def same_table(a, b) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    side = np.linalg.norm(np.roll(a, -1, axis=0) - a, axis=1).max()
    return bool((np.linalg.norm(a[:, None] - b[None], axis=2).min(axis=1) < SAME * side).all())


def best(seen: list[dict], refused: list[int] = ()) -> tuple[int | None, bool]:
    """(the one to propose, by its place in `seen`; whether no other picture is needed).

    Of the table found in the most pictures (the next table can be all there is to see when a player hides ours), the
    picture where the least seen of its edges is seen the furthest. A table the user refused comes back only when there
    is nothing else."""
    left = [i for i in range(len(seen)) if i not in refused]
    corners = [s["corners"] for s in seen]
    others = [i for i in left if not any(same_table(corners[i], corners[r]) for r in refused)]
    among = others or left
    if not among:
        return None, False
    times = {i: sum(same_table(corners[i], corners[j]) for j in among) for i in among}
    top = max(among, key=lambda i: (times[i], seen[i]["edges"]))
    return top, times[top] > 1 and seen[top]["edges"] >= CLEAR


def step(look: Callable[[float], dict | None], duration: float, start: float, looked=0, seen=(), refused=()) -> dict:
    """One more picture looked at, if one is needed. `look(t)`: what find_table.py proposes for the picture at `t`."""
    seen, times = list(seen), moments(start, duration)
    top, clear = best(seen, refused)
    if looked < len(times) and not clear:
        t = times[looked]
        got, looked = look(t), looked + 1
        seen += [got | {"t": t}] if got else []
        top, clear = best(seen, refused)
    return {
        "looked": looked,
        "of": len(times),
        "seen": seen,
        "best": top,
        "done": clear or looked >= len(times),
        "more": looked < len(times) or len(seen) > len(refused) + 1,  # something else could be proposed
    }


def search(look: Callable[[float], dict | None], duration: float) -> dict | None:
    """What the page proposes for a video when it opens, or None."""
    start = min(START_S, duration / 2)
    now = step(look, duration, start)
    while not now["done"]:
        now = step(look, duration, start, now["looked"], now["seen"])
    return None if now["best"] is None else now["seen"][now["best"]]
