"""How right an analysis is, and how long it takes: its match.json compared with a sheet filled in by eye.

What is common to every sport is here: the figures of several videos added up, kept and compared, the verdict, the
tables, the floors, the time and the command line. A sport says the rest in a `Sport`: what it counts, how its sheet is
read, and how an analysis is compared with it. `sports/table_tennis/evaluate.py` is the first one:

    python -m nitomatch.sports.table_tennis.evaluate SHEET.yaml [SHEET.yaml ...]
        --data DIR        where the analyses are (by default the app's own)
        --reread          read them again with the code as it is, from the detections kept beside the analysis: no
                          video, no model, no graphics card. Nothing is written in the analysis
        --save FILE       keep the figures (JSON)
        --against FILE    say only what changed since the ones kept, the verdict first
        --mistakes [N]    list them (20 unless told), with their time in the video; with --against, only the new ones
        --table           a Markdown table for each video, for a pull request
        --json            one line of JSON
        --floor NAME=PCT  fail when a rate is lower, e.g. --floor winner=80

Exit code: 0 nothing worse, 1 something worse (or under its floor), 2 the comparison could not be made.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import NamedTuple

import numpy as np
import yaml

WORKERS = 4
TIMES = 8  # measures made with --reread, each on detections moved by a little
# a change counts from this many times what its average may be off by: for 8 measures, 19 changes out of 20 are real
CHANCE = 2.4
SLOWER = 1.25  # a time counts as changed from this ratio
GAUGE_S = 0.0075  # what `gauge` takes on the computer whose seconds are told
SHORT_S = 2.0  # ... and from this many seconds
DOTS = {"better": "🟢", "same": "⚪", "unsure": "⚪", "**worse**": "🔴", "": ""}
BUSY = 2.0  # cores used by the other programs, from which the time of a detection says nothing


class Rate(NamedTuple):
    """Something a sport counts: `count` out of `total`, two names of what its `compare` counted."""

    name: str
    label: str
    count: str
    total: str
    more: bool = True  # whether more is better


def _nothing(*_) -> str:
    return ""


def _no_more(*_) -> dict:
    return {}


@dataclass(frozen=True)
class Sport:
    """What a sport says of itself to be measured."""

    folder: str  # of its analyses, in the app's data
    rates: tuple[Rate, ...]
    load: Callable[[Path], dict]  # a sheet, checked: at least "analysis", the folder it speaks of
    # (sheet, match.json) -> (what there is to count, the mistakes one by one in time order)
    compare: Callable[[dict, dict], tuple[Counter, list[str]]]
    # for --reread: match.json made again from the detections kept in a folder, as they are for 0, and for any other
    # number moved by about what they may be wrong by, always the same way for the same number
    reread: Callable[[Path, int], dict] | None = None
    # why the detections kept are not those the code would make (or an empty text), and a mark of the code that makes them
    outdated: Callable[[Path], str] = _nothing
    detection_code: Callable[[], str] = _nothing
    # what an analysis keeps in its folder and does not say in match.json, to be compared too
    beside: Callable[[Path], dict] = _no_more
    # (folder, sheet) -> what the code of today finds in the video itself, to be compared too: not with --reread, which
    # needs neither the video nor a model
    from_video: Callable[[Path, dict], dict] = _no_more

    def __post_init__(self) -> None:
        names = [r.name for r in self.rates]
        if len({*names, "time"}) <= len(names):
            raise ValueError("two rates have the same name, or one is called time")


def pair(n: int, m: int, worth) -> list[tuple[int, int]]:
    """The pairs (i, j) in order on both sides, with the most worth in all. `worth(i, j)`: 0 or less, not a pair."""
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            w = worth(i, j)
            best[i][j] = max(best[i + 1][j], best[i][j + 1], w + best[i + 1][j + 1] if w > 0 else 0.0)
    out, i, j = [], 0, 0
    while i < n and j < m:
        if best[i][j] == best[i + 1][j]:
            i += 1
        elif best[i][j] == best[i][j + 1]:
            j += 1
        else:
            out.append((i, j))
            i, j = i + 1, j + 1
    return out


def rates(sport: Sport, n: Counter) -> dict[str, list[int]]:
    """{name: [how many, out of how many]}, without those the sheets say nothing about."""
    return {r.name: [n[r.count], n[r.total]] for r in sport.rates if n[r.total]}


# --------------------------------------------------------------- the videos
def gauge() -> float:
    """The seconds a small work, always the same, takes the processor now. A computer that has much to do, or that puts
    a program in the background, runs it up to four times slower, and the reading of the rallies as much."""
    t, some, x = time.process_time(), np.arange(50.0), 0.0
    for i in range(30_000):
        x += {"i": i % 7}["i"]
        if i % 3 == 0:
            x += float((some * i).sum())
    return time.process_time() - t


def measure(sport: Sport, sheet_path: Path, data: Path, again: bool, k: int = 0) -> dict:
    """One measure of a video: with `again`, the `k`-th reading of its detections."""
    sheet = sport.load(sheet_path)
    folder = data / str(sheet["analysis"])
    spent: dict = {}
    if again:
        speed, t = gauge(), time.process_time()
        match = sport.reread(folder, k)
        took = time.process_time() - t
        spent = {"read_s": round(took * 2 * GAUGE_S / (speed + gauge()), 1)}
        old = sport.outdated(folder) if k == 0 else ""
    else:
        match, old = json.loads((folder / "match.json").read_text(encoding="utf-8")), ""
        timings, video = match.get("timings") or {}, match.get("video") or {}
        if "detect_s" in timings and video.get("duration_s"):
            spent = {k: timings[k] for k in ("detect_s", "device", "busy") if k in timings}
            spent["video_s"] = video["duration_s"]
        match |= sport.from_video(folder, sheet)
    n, wrong = sport.compare(sheet, match | sport.beside(folder))
    name = str(sheet.get("name") or sheet_path.stem)
    return {"name": name, "n": n, "wrong": wrong, "time": spent, "outdated": old}


def average(runs: list[dict[str, list[int]]]) -> dict[str, list[float]]:
    """The rates of one video measured several times: a rate one measure says nothing about counts for the others."""
    names = dict.fromkeys(name for run in runs for name in run)
    return {name: [sum(run.get(name, [0, 0])[i] for run in runs) / len(runs) for i in (0, 1)] for name in names}


def lasting(wrong: list[list[str]]) -> list[str]:
    """The mistakes that more than half of the measures make, in time order: each starts with its time."""
    seen: Counter = Counter()
    for one in wrong:
        seen.update((line, i) for line, n in Counter(one).items() for i in range(n))
    return sorted(line for (line, _), n in seen.items() if 2 * n > len(wrong))


def total(times: list[dict]) -> dict:
    """The time of several videos: nothing when one does not say it, or was analysed on another computer."""
    if not times or any(t.keys() != times[0].keys() or t.get("device") != times[0].get("device") for t in times):
        return {}
    out = {k: v if k == "device" else round(sum(t[k] for t in times), 1) for k, v in times[0].items()}
    return out | ({"busy": max(t["busy"] for t in times)} if "busy" in out else {})


def result(sport: Sport, got: list[list[dict]], again: bool) -> dict:
    """What is kept (--save) and told (--json). `got`: the measures of each video."""
    runs = {g[0]["name"]: [rates(sport, one["n"]) for one in g] for g in got}
    if len(runs) < len(got):
        raise ValueError("two sheets have the same name")
    times = {
        g[0]["name"]: g[0]["time"] | ({"read_s": round(mean(one["time"]["read_s"] for one in g), 1)} if again else {})
        for g in got
    }
    if len(got) > 1:
        runs["All"] = [rates(sport, sum((one["n"] for one in same), Counter())) for same in zip(*got)]
        times["All"] = total(list(times.values()))
    return {
        "reread": again,
        "detection": sport.detection_code(),
        "rates": {video: average(those) for video, those in runs.items()},
        "runs": runs,
        "time": times,
        "mistakes": {g[0]["name"]: lasting([one["wrong"] for one in g]) for g in got},
        "outdated": {g[0]["name"]: g[0]["outdated"] for g in got if g[0]["outdated"]},
    }


def kept(path: Path) -> dict:
    before = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(before, dict) or not {"reread", "rates", "time", "mistakes"} <= before.keys():
        raise ValueError(f"{path}: not figures kept with --save")
    return before


# --------------------------------------------------------------- the report
def _of(rate: list[float]) -> str:
    """The numbers of a rate: with a decimal when they are the average of several measures."""
    count, out_of = (f"{x:.1f}".removesuffix(".0") for x in rate)
    return f"{count} of {out_of}"


def _cell(rate: list[float] | None) -> str:
    return f"{100 * rate[0] / rate[1]:.0f} % ({_of(rate)})" if rate else "-"


def _gain(a: list[float] | None, b: list[float]) -> str:
    """How far a rate moved, in percentage points of the rates as they are shown."""
    if not a:
        return ""
    moved = round(100 * b[0] / b[1]) - round(100 * a[0] / a[1])
    return f"{moved:+d} pp" if moved else "less than 1 pp" if a[0] * b[1] != b[0] * a[1] else "same"


def by_chance(now: dict, before: dict, video: str, name: str) -> bool:
    """Whether a rate moved by less than it does when the detections move by a little. The measures are compared two by
    two, each with the one made on the same detections."""
    b, a = (figures.get("runs", {}).get(video, []) for figures in (now, before))
    moved = [y[name][0] / y[name][1] - x[name][0] / x[name][1] for x, y in zip(a, b) if name in x and name in y]
    return len(moved) > 1 and abs(mean(moved)) <= CHANCE * stdev(moved) / len(moved) ** 0.5


def _word(a: list[float] | None, b: list[float], more: bool, chance: bool = False) -> str:
    if not a:
        return ""
    change = b[0] * a[1] - a[0] * b[1]
    if not more:
        # as many false points among fewer points is no worse, nor is one more among many more points
        change = -change if change * (b[0] - a[0]) > 0 else 0
    if change and chance:
        return "unsure"
    return "better" if change > 0 else "**worse**" if change < 0 else "same"


def _speed(spent: dict) -> tuple[str, float] | None:
    """What a time is, and its number: seconds for a minute of video, or seconds of processor to read the rallies."""
    if "read_s" in spent:
        return "s of processor to read the rallies", spent["read_s"]
    if "detect_s" in spent:
        return "s of detection for a minute of video", 60 * spent["detect_s"] / spent["video_s"]
    return None


def pace(now: dict, before: dict | None) -> tuple[str, str]:
    """(the time told, how it changed). Times of two computers are not compared, nor those of a busy one."""
    b, a = _speed(now), _speed(before or {})
    if b is None:
        return "", ""
    on = f", {now['device']}" if "device" in now else ""
    if a is None or a[0] != b[0]:
        return f"{b[1]:.0f} {b[0]}{on}", ""
    if before.get("device") != now.get("device"):
        return f"{b[1]:.0f} {b[0]}{on} (before: {a[1]:.0f} on {before.get('device')}, not compared)", ""
    busy = max(now.get("busy", 0.0), before.get("busy", 0.0))
    if busy >= BUSY:
        why = f"other programs used up to {busy:.0f} cores, not compared"
        return f"{a[1]:.0f} -> {b[1]:.0f} {b[0]}{on} ({why})", ""
    far = max(a[1], b[1]) > SLOWER * min(a[1], b[1]) and abs(a[1] - b[1]) > SHORT_S
    word = "same" if not far else "better" if b[1] < a[1] else "**worse**"
    return f"{a[1]:.0f} -> {b[1]:.0f} {b[0]}{on}", word


def table(sport: Sport, now: dict, before: dict | None) -> str:
    """A Markdown table for each video, then all of them: it can be pasted in a pull request."""
    lines = []
    for video, figures in now["rates"].items():
        old = (before or {}).get("rates", {}).get(video)
        lines += [
            f"### {video}",
            "",
            "| | Before | After | | Numbers |" if before else "| | |",
            "|---|:---:|:---:|---|---|" if before else "|---|---|",
        ]
        for name, label, _, _, more in sport.rates:
            if name not in figures:
                continue
            a, b = (old or {}).get(name), figures[name]
            if not before:
                lines.append(f"| {label} | {_cell(b)} |")
                continue
            was, dot = (
                f"{100 * a[0] / a[1]:.0f} %" if a else "-",
                DOTS[_word(a, b, more, by_chance(now, before, video, name))],
            )
            gain = f"{dot} **{_gain(a, b)}**" if a else ""
            numbers = f"{f'{_of(a)} -> ' if a else ''}{_of(b)}"
            lines.append(f"| {label} | {was} | **{100 * b[0] / b[1]:.0f} %** | {gain} | {numbers} |")
        said, word = pace(now["time"][video], (before or {}).get("time", {}).get(video))
        lines += ["", f"{DOTS[word]} Time: {said}".strip()] if said else []
        lines.append("")
    return "\n".join([*lines, "🟢 better, ⚪ same or by chance, 🔴 worse; pp: percentage points"] if before else lines)


def changes(sport: Sport, now: dict, before: dict) -> dict[str, list[str]]:
    """The names of what is better, worse, the same, moved by no more than chance, and not in the figures kept, over all
    the videos of both runs."""
    if now["rates"].keys() != before["rates"].keys():
        raise ValueError("the figures kept are not of the same sheets")
    if now["reread"] != before["reread"]:
        raise ValueError("one was read again from the detections kept (--reread) and the other was not")
    every = list(now["rates"])[-1]
    if len(now.get("runs", {}).get(every, "1")) != len(before.get("runs", {}).get(every, "1")):
        raise ValueError("the figures kept are not of as many measures (--times)")
    out: dict[str, list[str]] = {"better": [], "worse": [], "same": [], "unsure": [], "new": []}
    for name, _, _, _, more in sport.rates:
        if name in now["rates"][every]:
            word = _word(
                before["rates"][every].get(name), now["rates"][every][name], more, by_chance(now, before, every, name)
            )
            out[word.strip("*") or "new"].append(name)
    word = pace(now["time"][every], before["time"][every])[1]
    if word:
        out[word.strip("*")].append("time")
    return out


def brief(sport: Sport, now: dict, before: dict | None) -> str:
    """The least to read: the verdict, then a line for what changed, with the videos it changed in."""
    *videos, every = now["rates"]
    wide = max(8, *(len(r.name) for r in sport.rates)) + 1
    if before is None:
        lines = [f"{name:{wide}}{_cell(rate)}" for name, rate in now["rates"][every].items()]
        said = pace(now["time"][every], None)[0]
        return "\n".join([f"{every}:", *lines, *([f"{'time':{wide}}{said}"] if said else [])])
    found = changes(sport, now, before)
    lines = ["WORSE" if found["worse"] else "BETTER" if found["better"] else "SAME"]
    for word in ("worse", "better"):
        for name in found[word]:
            if name == "time":
                lines.append(f"{word:7}{'time':{wide}}{pace(now['time'][every], before['time'][every])[0]}")
                continue
            a, b = before["rates"][every].get(name), now["rates"][every][name]
            where = [
                f"{v} {_of(before['rates'][v][name]).split()[0]} -> {_of(now['rates'][v][name]).split()[0]}"
                for v in videos
                if name in now["rates"][v] and before["rates"][v].get(name) not in (None, now["rates"][v][name])
            ]
            lines.append(
                f"{word:7}{name:{wide}}{_gain(a, b)}, {_cell(a)} -> {_cell(b)}"
                + (f"; {', '.join(where)}" if where else "")
            )
    if found["same"]:
        lines.append(f"same   {', '.join(found['same'])}")
    for name in found["unsure"]:
        a, b = before["rates"][every][name], now["rates"][every][name]
        lines.append(f"chance {name:{wide}}{_gain(a, b)}, {_cell(a)} -> {_cell(b)}")
    lines += [f"new    {name:{wide}}{_cell(now['rates'][every][name])}" for name in found["new"]]
    said, word = pace(now["time"][every], before["time"][every])
    if said and not word:
        lines.append(f"?      {'time':{wide}}{said}")
    return "\n".join(lines)


def cautions(now: dict, before: dict | None) -> list[str]:
    """What these figures cannot say."""
    out = [
        f"{', '.join(v for v, w in now['outdated'].items() if w == why)}: {why}"
        for why in dict.fromkeys(now["outdated"].values())
    ]
    if now["reread"] and before and before.get("detection") != now["detection"]:
        out.append("the code that finds the ball or the players is not that of the figures kept")
    if out:
        out.append("analyse the videos again in the app, then measure without --reread: here the change does not show")
    return out


def listed(now: dict, before: dict | None, most: int) -> list[str]:
    """The mistakes, only the new ones beside figures kept, no more than `most`."""
    out, gone = [], 0
    for video, wrong in now["mistakes"].items():
        old = Counter((before or {}).get("mistakes", {}).get(video, []))
        new = list((Counter(wrong) - old).elements())
        gone += (old - Counter(wrong)).total()
        out += [f"{video} {line.strip()}" for line in wrong if line in new]
    head = f"{len(out)} new mistakes, {gone} gone" if before else f"{len(out)} mistakes"
    return [head, *out[:most], *([f"... {len(out) - most} more"] if len(out) > most else [])]


def floor(sport: Sport, text: str) -> tuple[str, float]:
    """NAME=PCT as argparse reads it: a typing error is told before the work."""
    name, _, value = text.partition("=")
    names = [r.name for r in sport.rates]
    if name not in names or not value.replace(".", "", 1).isdigit():
        raise argparse.ArgumentTypeError(f"{text}: one of {', '.join(names)}, then = and a percentage")
    return name, float(value)


def too_low(sport: Sport, figures: dict, floors: list[tuple[str, float]]) -> list[str]:
    """What is under its floor (over it, for what should be rare)."""
    more = {r.name: r.more for r in sport.rates}
    out = []
    for name, value in floors:
        if name not in figures:
            out.append(f"{name}: nothing in the sheets to measure it")
            continue
        got = 100 * figures[name][0] / figures[name][1]
        if got < value if more[name] else got > value:
            out.append(f"{name}: {got:.1f} %, {'at least' if more[name] else 'at most'} {value:g} % wanted")
    return out


def main(sport: Sport, argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="evaluate",
        description="An analysis compared with a sheet filled in by eye.",
        epilog="exit code: 0 nothing worse, 1 something worse or under its floor, 2 not measured",
    )
    ap.add_argument("sheets", nargs="+", type=Path)
    ap.add_argument("--data", type=Path, help="where the analyses are")
    ap.add_argument("--reread", action="store_true", help="read the analysis again from the detections kept (fast)")
    ap.add_argument("--save", type=Path, help="keep the figures")
    ap.add_argument("--against", type=Path, help="say what changed since the figures kept")
    ap.add_argument("--floor", action="append", type=lambda text: floor(sport, text), default=[], metavar="NAME=PCT")
    ap.add_argument(
        "--mistakes", nargs="?", type=int, const=20, metavar="N", help="list them; the new ones if --against"
    )
    ap.add_argument(
        "--times",
        type=int,
        default=TIMES,
        metavar="N",
        help=f"measures made with --reread ({TIMES}): their average is told",
    )
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--table", action="store_true", help="Markdown, for a pull request")
    how.add_argument("--json", action="store_true", help="one line of JSON")
    a = ap.parse_args(argv)
    if a.reread and sport.reread is None:
        ap.error("--reread: this sport cannot read an analysis again")
    if a.times < 1:
        ap.error("--times: at least 1")
    if a.data is None:
        from nitobad.config import DATA_DIR

        a.data = DATA_DIR / sport.folder
    try:
        before = kept(a.against) if a.against else None
        times = a.times if a.reread else 1
        jobs = [(sport, s, a.data, a.reread, k) for s in a.sheets for k in range(times)]
        if a.reread and len(jobs) > 1:
            with ProcessPoolExecutor(min(WORKERS, len(jobs))) as pool:
                got = list(pool.map(measure, *zip(*jobs)))
        else:
            got = [measure(*j) for j in jobs]
        now = result(sport, [got[i : i + times] for i in range(0, len(got), times)], a.reread)
        found = changes(sport, now, before) if before else {}
        low = too_low(sport, list(now["rates"].values())[-1], a.floor)
    except (OSError, ValueError, yaml.YAMLError) as e:
        print(e, file=sys.stderr)
        return 2
    beware = cautions(now, before)
    if times == 1 and {*found.get("better", []), *found.get("worse", [])} - {"time"}:
        beware.append("measured once: a few more or a few less may be chance")
    mistakes = listed(now, before, a.mistakes) if a.mistakes is not None else []
    if a.json:
        told = {**found, "rates": now["rates"], "time": now["time"], "caution": beware, "too_low": low}
        print(json.dumps(told | ({"mistakes": mistakes} if mistakes else {}), ensure_ascii=False))
    else:
        for line in beware:
            print(f"CAUTION {line}")
        if a.table and hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")  # Windows writes a file in an encoding without the dots
        print(table(sport, now, before) if a.table else brief(sport, now, before))
        print(*mistakes, sep="\n", end="\n" if mistakes else "")
        for line in low:
            print(f"Too low: {line}", file=sys.stderr)
    if a.save:
        a.save.write_text(json.dumps(now, ensure_ascii=False), encoding="utf-8")
    return 1 if low or found.get("worse") else 0
