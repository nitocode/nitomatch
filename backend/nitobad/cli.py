"""Analyse a video from the command line, without the web interface.

    python -m nitobad.cli                    asks for everything
    python -m nitobad.cli match.mp4          asks for the rest
    python -m nitobad.cli match.mp4 --mode doubles --corners "x,y;x,y;x,y;x,y" --yes

From the repository root, `analyse.ps1` (Windows) and `analyse.sh` (Linux, macOS) run it
with the Python of the install.

What it writes in the results folder (next to the video by default): `output.mp4` (the
video with the HUD), `stats.json` (players, rallies, shots, score, coaching) and
`court_check.jpg` (the court as it was understood). With `--library` the analysis is also
added to the web app's list, where rallies can be corrected by hand.

The web interface remains the complete tool (HUD designer, 3D replay, corrections); this
is the quick way, with the default HUD.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from nitomatch.images import write_image

from .court import COURT_WIDTH, NET_Y, Court, court_lines

STAGES = {"detect": "Players", "shuttle": "Shuttle", "track": "Rallies and score", "render": "HUD video"}
CORNERS_HELP = (
    "the 4 corners of the court (outer lines), in pixels: the two corners of one baseline, then the two "
    'of the other, as "x,y;x,y;x,y;x,y". The first baseline is side A.'
)


class Stop(Exception):
    """The analysis cannot go on; the message says why and what to do."""


# ------------------------------------------------------------------ parsing
def parse_corners(text: str) -> list[list[float]]:
    try:
        points = [[float(v) for v in point.split(",")] for point in text.replace(" ", "").strip(";").split(";")]
    except ValueError:
        points = []
    if len(points) != 4 or any(len(point) != 2 for point in points):
        raise ValueError('4 corners expected, written "x,y;x,y;x,y;x,y"')
    return points


def parse_score(text: str) -> list[int]:
    parts = text.replace(" ", "").replace(":", "-").split("-")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError('a score is written "21-15" (side A first)')
    return [int(parts[0]), int(parts[1])]


def parse_names(text: str) -> list[str]:
    return [name.strip() for name in text.split(",") if name.strip()]


# ------------------------------------------------------------------ questions
class Console:
    """Asks the questions the command line did not answer. With `interactive` off (the
    `--yes` option, or no terminal) nothing is asked: defaults are taken, and a missing
    answer that has no default stops the run with the option to give."""

    def __init__(self, interactive: bool, read=input, write=print):
        self.interactive, self.read, self.write = interactive, read, write

    def ask(self, question: str, default: str | None = None, convert=str, option: str = ""):
        while True:
            if not self.interactive:
                if default is None:
                    raise Stop(f"{question}: give it with {option}")
                return convert(default)
            hint = f" [{default}]" if default not in (None, "") else ""
            answer = self.read(f"{question}{hint}: ").strip().strip('"') or (default or "")
            if not answer and default is None:
                continue
            try:
                return convert(answer)
            except ValueError as exc:
                self.write(f"  {exc}")

    def choose(self, question: str, choices: list[str], default: str) -> str:
        def one_of(answer: str) -> str:
            found = [c for c in choices if c.startswith(answer.lower())]
            if len(found) != 1:
                raise ValueError("choose one of: " + ", ".join(choices))
            return found[0]

        return self.ask(f"{question} ({'/'.join(choices)})", default, one_of)

    def confirm(self, question: str, default: bool = True) -> bool:
        return self.choose(question, ["yes", "no"], "yes" if default else "no") == "yes"


# ------------------------------------------------------------------ court
def draw_court(frame: np.ndarray, court: Court) -> np.ndarray:
    """The frame with the court model drawn on it: lines in red, net in yellow, corners
    numbered in the order they were given."""
    img = frame.copy()
    for p0, p1 in court_lines():
        a, b = court.to_image(np.array([p0, p1]))
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (0, 0, 255), 2, cv2.LINE_AA)
    a, b = court.to_image(np.array([[0, NET_Y], [COURT_WIDTH, NET_Y]]))
    cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (0, 255, 255), 2, cv2.LINE_AA)
    for k, c in enumerate(court.image_corners):
        cv2.circle(img, tuple(c.astype(int)), 6, (255, 0, 255), -1)
        cv2.putText(img, str(k + 1), tuple((c + 8).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
    return img


def snapped(frame: np.ndarray, corners: list[list[float]]) -> list[list[float]]:
    """The corners moved onto the painted lines, when that fits the lines better."""
    from .court_detect import snap_corners

    result = snap_corners(frame, corners)
    return result["corners"] if result["score"] > result["score_before"] else corners


def corner_window(frame: np.ndarray) -> list[list[float]] | None:
    """A window showing the frame: click the 4 corners, look at the court drawn on the
    lines, accept or start again. Returns None when no window can be opened (a server, a
    Python without Tk) or when it is closed: the corners are then typed."""
    try:
        import tkinter as tk

        from PIL import Image, ImageTk

        root = tk.Tk()
    except Exception:
        return None

    height, width = frame.shape[:2]
    scale = min(1.0, root.winfo_screenwidth() * 0.9 / width, root.winfo_screenheight() * 0.8 / height)
    shown = (max(1, int(width * scale)), max(1, int(height * scale)))
    state: dict = {"points": [], "corners": None, "result": None}

    root.title("NitoMatch: court corners")
    info = tk.Label(root, font=("Segoe UI", 11), pady=6)
    info.pack()
    canvas = tk.Canvas(root, width=shown[0], height=shown[1], highlightthickness=0, cursor="crosshair")
    canvas.pack()
    buttons = tk.Frame(root, pady=6)
    buttons.pack()

    def show(image: np.ndarray) -> None:
        picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).resize(shown)
        canvas.image = ImageTk.PhotoImage(picture)  # kept on the widget: Tk does not hold it
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=canvas.image)

    def restart(_event=None) -> None:
        state.update(points=[], corners=None)
        show(frame)
        info.config(text="Click the 4 corners of the court: the two of one baseline, then the two of the other.")

    def click(event) -> None:
        if state["corners"] is not None:
            return
        state["points"].append([event.x / scale, event.y / scale])
        canvas.create_oval(event.x - 5, event.y - 5, event.x + 5, event.y + 5, fill="#ff00ff", outline="white")
        canvas.create_text(
            event.x + 12, event.y - 12, text=str(len(state["points"])), fill="#ff00ff", font=("Segoe UI", 13, "bold")
        )
        if len(state["points"]) == 4:
            try:
                state["corners"] = snapped(frame, state["points"])
                show(draw_court(frame, Court(np.array(state["corners"]))))
                info.config(
                    text="Red lines on the court lines, yellow line on the net tape? Enter = OK, R = start again."
                )
            except Exception:
                restart()
                info.config(text="These 4 points do not make a court. Click the corners again.")

    def accept(_event=None) -> None:
        if state["corners"] is not None:
            state["result"] = state["corners"]
            root.destroy()

    tk.Button(buttons, text="OK (Enter)", width=14, command=accept).pack(side="left", padx=6)
    tk.Button(buttons, text="Start again (R)", width=14, command=restart).pack(side="left", padx=6)
    canvas.bind("<Button-1>", click)
    root.bind("<Return>", accept)
    root.bind("r", restart)
    root.bind("<Escape>", lambda _event: root.destroy())
    restart()
    root.lift()
    root.attributes("-topmost", True)
    root.after(300, lambda: root.attributes("-topmost", False))
    root.mainloop()
    return state["result"]


def _save_picture(path: Path, image: np.ndarray) -> None:
    if not write_image(path, image):
        raise Stop(f"cannot save image / impossible d'enregistrer l'image ({path.name})")


def ask_corners(console: Console, frame: np.ndarray, out: Path, window: bool) -> list[list[float]]:
    """The court corners, clicked in a window when there is a screen, typed otherwise.
    Either way the court is drawn in `court_check.jpg` and confirmed."""
    check = out / "court_check.jpg"
    if console.interactive and window:
        console.write("A window opens: click the 4 corners of the court.")
        corners = corner_window(frame)
        if corners is not None:
            _save_picture(check, draw_court(frame, Court(np.array(corners))))
            return corners
        console.write("No window could be opened (or it was closed): type the corners instead.")
    picture = out / "court_frame.jpg"
    _save_picture(picture, frame)
    console.write(f"Open {picture} in an image viewer that shows pixel positions, and read {CORNERS_HELP}")
    while True:
        corners = snapped(frame, console.ask("Corners", None, parse_corners, "--corners"))
        try:
            preview = draw_court(frame, Court(np.array(corners)))
        except Exception:
            console.write("  these 4 points do not make a court")
            continue
        _save_picture(check, preview)
        if console.confirm(f"Court drawn in {check}: red lines on the court lines"):
            return corners


# ------------------------------------------------------------------ progress
class Progress:
    """One line per stage, updated in place on a terminal, every 10 % otherwise."""

    def __init__(self, stream=sys.stdout):
        self.stream, self.live = stream, stream.isatty()
        self.t0, self.stage, self.shown = time.time(), None, -1

    def __call__(self, stage: str, fraction: float) -> None:
        percent = max(0, min(100, int(fraction * 100)))
        if stage != self.stage:
            self.close()
            self.stage, self.shown = stage, -1
        if percent == self.shown or (not self.live and 0 <= self.shown and percent < self.shown + 10 and percent < 100):
            return
        self.shown = percent
        bar = "#" * (percent // 5)
        line = f"  {STAGES.get(stage, stage):18s} [{bar:20s}] {percent:3d} %  {time.time() - self.t0:5.0f} s"
        self.stream.write(("\r" + line) if self.live else (line + "\n"))
        self.stream.flush()

    def close(self) -> None:
        if self.live and self.stage is not None:
            self.stream.write("\n")
            self.stream.flush()
        self.stage = None


# ------------------------------------------------------------------ main
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="analyse",
        description="NitoMatch: analyse a badminton video from the command line.",
        epilog="Anything not given is asked, unless --yes is set. " + CORNERS_HELP.capitalize(),
    )
    ap.add_argument("video", nargs="?", type=Path, help="the video file (MP4, MOV, MKV, WEBM)")
    ap.add_argument("--mode", choices=["singles", "doubles"])
    ap.add_argument("--corners", type=parse_corners, help="court corners; asked (in a window) when missing")
    ap.add_argument("--names", type=parse_names, help="player names, comma separated: side A then side B")
    ap.add_argument("--teams", type=parse_names, help="the two team names, comma separated")
    ap.add_argument("--lang", choices=["en", "fr"], help="language of the HUD and of the coaching")
    ap.add_argument("--init-time", type=float, help="a moment (s) when every player is on court and visible")
    ap.add_argument("--start", type=float, help="analyse from this time (s)")
    ap.add_argument("--end", type=float, help="analyse up to this time (s)")
    ap.add_argument("--score-start", type=parse_score, help='score when the video starts, e.g. "0-0"')
    ap.add_argument(
        "--final-score", type=parse_score, help="final score if you know it: it makes the points more reliable"
    )
    ap.add_argument("--no-shuttle", action="store_true", help="players only: no shuttle, rallies or score")
    ap.add_argument("--skeleton", action="store_true", help="draw the players' skeletons on the HUD video")
    ap.add_argument("--out", type=Path, help="results folder (default: <video name>-nitomatch next to the video)")
    ap.add_argument("--library", action="store_true", help="add the analysis to the web app's list (copies the video)")
    ap.add_argument("--no-window", action="store_true", help="never open the corner window: type the corners")
    ap.add_argument("--check-court", action="store_true", help="stop after writing court_check.jpg")
    ap.add_argument("-y", "--yes", action="store_true", help="ask nothing: take the defaults")
    return ap


def collect(args: argparse.Namespace, console: Console) -> tuple[Path, Path, dict, list[list[float]]]:
    """Everything the analysis needs, from the options and the answers. Returns the video,
    the results folder, the job settings as a dict, and the corners."""
    from .video import probe, read_frame

    def existing(answer: str) -> Path:
        path = Path(answer).expanduser()
        if not path.is_file():
            raise ValueError(f"no such file: {path}")
        return path

    video = existing(str(args.video)) if args.video else console.ask("Video file", None, existing, "the video argument")
    try:
        meta = probe(video)
    except ValueError as exc:
        raise Stop(f"{exc}. Is it a video, and is ffmpeg installed?") from exc
    console.write(f"{video.name}: {meta['width']}x{meta['height']}, {meta['fps']:.0f} fps, {meta['duration_s']:.0f} s")

    mode = args.mode or console.choose("Singles or doubles", ["singles", "doubles"], "doubles")
    init_time = (
        args.init_time
        if args.init_time is not None
        else console.ask("A moment (seconds) when every player is on court and visible", str(args.start or 0), float)
    )

    out = args.out or video.with_name(f"{video.stem}-nitomatch")
    out.mkdir(parents=True, exist_ok=True)
    frame = read_frame(video, init_time)
    if args.corners:
        corners = args.corners
        try:
            preview = draw_court(frame, Court(np.array(corners)))
        except Exception as exc:
            raise Stop("--corners: these 4 points do not make a court") from exc
        _save_picture(out / "court_check.jpg", preview)
    else:
        corners = ask_corners(console, frame, out, window=not args.no_window)

    players = 2 if mode == "singles" else 4
    names = (
        args.names
        if args.names is not None
        else console.ask(
            f"Names of the {players} players, side A then side B, comma separated (Enter to skip)", "", parse_names
        )
    )
    lang = args.lang or console.choose("Language of the HUD and of the coaching", ["en", "fr"], "en")

    trim = None
    if args.start is not None or args.end is not None:
        trim = [max(0.0, args.start or 0.0), min(meta["duration_s"], args.end or meta["duration_s"])]
        if trim[1] - trim[0] < 1:
            raise Stop("--start / --end: less than one second of video left")
    settings = {
        "corners": corners,
        "mode": mode,
        "init_time": init_time,
        "player_names": names[:players],
        "team_names": (args.teams or ["", ""])[:2],
        "hud": {"lang": lang, "show_skeleton": args.skeleton},
        "shuttle": not args.no_shuttle,
        "score_start": args.score_start or [0, 0],
        "score_final": args.final_score,
        "trim": trim,
    }
    return video, out, settings, corners


def summary(stats: dict, lang: str, write) -> None:
    for player in stats.get("players", []):
        write(
            f"  {player['name']:12s} {player.get('distance_m', 0):6.0f} m   max {player.get('max_speed_kmh', 0):4.1f} km/h"
        )
    events = stats.get("events")
    if events:
        start, end = events.get("score_start") or [0, 0], events.get("score_end") or [0, 0]
        write(
            f"  {events.get('rally_count', 0)} rallies, {events.get('shots_total', 0)} shots. "
            f"Score read from the video: {start[0]}-{start[1]} -> {end[0]}-{end[1]}"
        )
    for team in (stats.get("coach") or {}).get("teams", []):
        priorities = team.get("priorities") or []
        if priorities:
            write(f"\n  {team['name']}:")
        for item in priorities:
            write(f"    - {item['text'][lang]}")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    console = Console(interactive=not args.yes and sys.stdin.isatty())
    try:
        video, out, settings, _ = collect(args, console)
        console.write(f"Court check image: {out / 'court_check.jpg'}")
        if args.check_court:
            return 0
        return analyse(video, out, settings, args.library, console)
    except Stop as exc:
        print(f"analyse: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130


def analyse(video: Path, out: Path, settings: dict, library: bool, console: Console) -> int:
    # imported here: they load PyTorch, which takes seconds the questions should not wait for
    from . import device
    from .config import JOBS_DIR
    from .jobs import new_job, write_job
    from .memory import is_out_of_memory
    from .pipeline import JobSettings, run
    from .shuttle import ShuttleTracker

    job_settings = JobSettings.from_dict(settings)
    try:
        chosen = device.current()
    except ValueError as exc:  # NITOMATCH_DEVICE asks for a card this PyTorch cannot use
        raise Stop(str(exc)) from exc
    console.write(
        f"Analysis on: {chosen.name if chosen.accelerated else 'the CPU (several times slower than a graphics card)'}"
    )
    if job_settings.shuttle and not ShuttleTracker.available():
        console.write(
            "Shuttle weights not found (python scripts/download_models.py): players only, no rallies or score."
        )

    job = None
    if library:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        with open(video, "rb") as stream:
            job = new_job(JOBS_DIR, video.name, stream)
        out = JOBS_DIR / job["id"]
        video = out / job["video"]
        job.update(settings=asdict(job_settings), status="processing", started_at=time.time())
        write_job(JOBS_DIR, job)

    progress = Progress()
    t0 = time.time()
    try:
        stats = run(video, out, job_settings, progress)
    except BaseException as exc:
        progress.close()
        if job is not None:
            job.update(status="error", error=str(exc) or type(exc).__name__, updated_at=time.time())
            write_job(JOBS_DIR, job)
        if isinstance(exc, KeyboardInterrupt):
            raise
        if is_out_of_memory(exc):
            raise Stop(
                "out of memory. Close other programs that use the graphics card, or analyse a shorter "
                "part (--start / --end), or lower NITOMATCH_BATCH_SIZE."
            ) from exc
        raise
    progress.close()
    if job is not None:
        now = time.time()
        job.update(
            status="done",
            stage="done",
            progress=1.0,
            has_output=True,
            finished_at=now,
            updated_at=now,
            video_settings=job["settings"],
            video_stale=False,
            video_at=now,
        )
        write_job(JOBS_DIR, job)

    console.write(f"\nDone in {time.time() - t0:.0f} s.")
    summary(stats, job_settings.hud.get("lang", "en"), console.write)
    console.write(f"\nHUD video:  {out / 'output.mp4'}")
    console.write(f"Statistics: {out / 'stats.json'}")
    if job is not None:
        console.write(f"In the web app: http://localhost:5173/badminton/jobs/{job['id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
