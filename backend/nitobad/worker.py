"""Analyse videos for a server that hands out work: the hosted NitoMatch service, or any
server that speaks the same few HTTP calls.

    python -m nitobad.worker --server https://app.nitomatch.com --token nmw_...

or with NITOMATCH_WORKER_SERVER and NITOMATCH_WORKER_TOKEN set (a token given on the
command line can be read by the other users of the machine).

The worker asks the server for an analysis, downloads its video, runs the same pipeline
as the command line and the web app, uploads the results and asks again. It only ever
makes outgoing calls: nothing has to be opened on the machine it runs on, so a laptop
behind a home router works as well as a rented graphics card.

The protocol. Every call is a POST with a JSON body under `<server>/api/worker/`, with
the header `Authorization: Bearer <token>`:

    claim/                {"sports": ["badminton", "football", "goalkeeper", "padel", "table_tennis",
                                      "tennis", "volleyball"],
                           "kinds": ["analysis", "motion"], "version": "..."}
                          -> {"job": null}, or {"job": {...}} now this worker's
    jobs/<id>/progress/   {"stage": "detect", "progress": 0.4}; also the sign of life
    jobs/<id>/outputs/    {"name": "output.mp4", "content_type": "video/mp4"}
                          -> {"url", "method", "headers"}: where to send that file
    jobs/<id>/done/       {"outputs": [{"name", "content_type"}], "summary": {...}}
    jobs/<id>/failed/     {"error": "...", "retry": true or false}

A job is `{"id", "sport", "attempt", "settings", "video": {"url", "name", "size"},
"silence_seconds"}`, where `settings` are the pipeline's `JobSettings`. A worker that
says nothing for `silence_seconds` loses its job to another one. From then on, and when
the job was deleted, every call about it answers 409: the worker drops it at once.
A football job also has `videos` (every camera) and `setup` (the match's bundle): see
nitomatch/sports/football/worker.py. A goalkeeper job (one video of a goalkeeper in their
goal, a part of football) has the session's `settings`: see
nitomatch/sports/football/goalkeeper/worker.py.
A volleyball job (one video of a match) has the match's `settings`, with the court marked on
its first picture when the owner did it before sending: see nitomatch/sports/volleyball/worker.py.
A tennis job (one video of a match) has the app's own `settings`, with the court's corners: see
nitomatch/sports/tennis/worker.py. A table tennis job is the same with the table's corners: see
nitomatch/sports/table_tennis/worker.py.

A worker that takes football also says it can do `motion` jobs (`kinds`; a server that is
not told hands out analyses only): `{"id", "sport": "football", "kind": "motion", "camera",
"video", "silence_seconds"}`, the movement of a camera that follows play, measured before its
marks are clicked; it sends back `drift.json` (nitomatch/sports/football/worker.py).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlsplit

from .cancel import Cancelled, CancelToken, cancellable

SPORTS = ("badminton", "football", "goalkeeper", "padel", "table_tennis", "tennis", "volleyball")
CHUNK = 1024 * 1024
# what a run leaves in its folder that the server gets, with the type to announce
OUTPUTS = {
    "output.mp4": "video/mp4",
    "stats.json": "application/json",
    "tracks.npz": "application/octet-stream",
    "scene.npz": "application/octet-stream",
}
# files made to be watched on a page (sports/football/watch.py): one that does not get through is
# left out, the hours of analysis beside it are not lost for it
SPARE = "watch-"
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
# seconds between two reports: a tenth of the silence the server tolerates, within these
REPORT_MIN_S, REPORT_MAX_S = 2.0, 10.0


class Gone(Exception):
    """The server says the job is not this worker's any more."""


class Stop(Exception):
    """The worker cannot start or go on; the message says why."""


def log(text: str) -> None:
    print(f"[worker] {text}", flush=True)


class Server:
    """The few calls of the protocol, and the transfers to and from the links it gives."""

    def __init__(self, base: str, token: str, timeout: float = 30):
        parts = urlsplit(base)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise Stop(f"not a server address: {base!r} (expected https://...)")
        # the token is all a stranger needs to take work: it never travels in clear
        if parts.scheme == "http" and parts.hostname not in LOCAL_HOSTS:
            raise Stop("the server must be reached over https (http is only accepted for this machine)")
        if not token:
            raise Stop("no token: give --token, or set NITOMATCH_WORKER_TOKEN")
        self.base, self.token, self.timeout = base.rstrip("/") + "/", token, timeout

    def post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(
            urljoin(self.base, f"api/worker/{path}"),
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 409:
                raise Gone() from exc
            raise

    def link(self, url: str) -> str:
        """A link may be relative to the server (its own storage) or whole (a bucket)."""
        return urljoin(self.base, url)

    def download(self, url: str, target: Path, size: int | None = None) -> None:
        with urllib.request.urlopen(self.link(url), timeout=self.timeout) as response, open(target, "wb") as out:
            shutil.copyfileobj(response, out, CHUNK)
        got = target.stat().st_size
        if size is not None and got != size:
            raise OSError(f"video: {got} bytes received, {size} announced")

    def upload(self, job_id: str, name: str, path: Path, content_type: str) -> None:
        where = self.post(f"jobs/{job_id}/outputs/", {"name": name, "content_type": content_type})
        headers = {**where.get("headers", {}), "Content-Length": str(path.stat().st_size)}
        with open(path, "rb") as body:
            request = urllib.request.Request(
                self.link(where["url"]), data=body, headers=headers, method=where.get("method", "PUT")
            )
            # a long video on a home line: the transfer has no time limit, only a stalled one does
            urllib.request.urlopen(request, timeout=self.timeout * 4).close()


class Reporter:
    """Tells the server where the run stands, from a thread of its own: the pipeline only
    notes its progress here (thousands of times per run), the thread sends the latest
    every few seconds. That is also the sign of life the server waits for, kept up while
    the pipeline says nothing for a while (loading the models, uploading a long video).
    When the server answers that the job is gone, the run is cancelled."""

    def __init__(self, server: Server, job_id: str, token: CancelToken, every: float):
        self.server, self.job_id, self.token, self.every = server, job_id, token, every
        self.stage, self.progress = "", 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="worker-reporter", daemon=True)

    def __call__(self, stage: str, progress: float) -> None:
        self.stage, self.progress = stage, float(progress)

    def send(self) -> None:
        try:
            self.server.post(f"jobs/{self.job_id}/progress/", {"stage": self.stage, "progress": self.progress})
        except Gone:
            log("the server took this analysis back: stopping it")
            self.token.cancel()
            self._stop.set()
        except OSError as exc:
            # a network cut is not the end of the run: the next report may get through
            log(f"progress not sent ({exc})")

    def _run(self) -> None:
        while not self._stop.wait(self.every):
            self.send()

    def __enter__(self) -> "Reporter":
        self.send()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=self.server.timeout + 1)


def summary(stats: dict, seconds: float, device: str) -> dict:
    """The few figures the server shows next to the video; the rest is in stats.json."""
    events = stats.get("events") or {}
    return {
        "players": [
            {
                "name": p.get("name", ""),
                "distance_m": round(p.get("distance_m") or 0, 1),
                "max_speed_kmh": round(p.get("max_speed_kmh") or 0, 1),
            }
            for p in stats.get("players", [])
        ],
        "rally_count": events.get("rally_count"),
        "shots_total": events.get("shots_total"),
        "score_start": events.get("score_start"),
        "score_end": events.get("score_end"),
        # what the run cost: the server's owner compares it with what it charged
        "processing_s": round(seconds, 1),
        "device": device,
    }


def analyse(video: Path, out: Path, settings: dict, progress: Callable[[str, float], None]) -> dict:
    """The pipeline itself. Imported here: it loads PyTorch, which a worker waiting for
    work (and the tests of this file) can do without."""
    from .pipeline import JobSettings, run

    return run(video, out, JobSettings.from_dict(settings), progress)


def analyse_football(job: dict, folder: Path, fetch, progress: Callable[[str, float], None]):
    """A football match: its videos and bundle fetched, analysed, ((name, path, type) to send,
    match.json). See nitomatch/sports/football/worker.py."""
    from nitomatch.sports.football.worker import analyse as football

    return football(job, folder, fetch, progress)


def football_summary(match: dict, seconds: float, device: str) -> dict:
    from nitomatch.sports.football.worker import summary as football

    return {**football(match), "processing_s": round(seconds, 1), "device": device}


def analyse_goalkeeper(job: dict, folder: Path, fetch, progress: Callable[[str, float], None]):
    """A goalkeeper session: its video fetched, analysed, ((name, path, type) to send, match.json).
    See nitomatch/sports/football/goalkeeper/worker.py."""
    from nitomatch.sports.football.goalkeeper.worker import analyse as goalkeeper

    return goalkeeper(job, folder, fetch, progress)


def goalkeeper_summary(match: dict, seconds: float, device: str) -> dict:
    from nitomatch.sports.football.goalkeeper.worker import summary as goalkeeper

    return {**goalkeeper(match), "processing_s": round(seconds, 1), "device": device}


def analyse_padel(job: dict, folder: Path, fetch, progress: Callable[[str, float], None]):
    """A padel match: as tennis, with padel's court and rules. See nitomatch/sports/padel/__init__.py."""
    from nitomatch.sports.padel.worker import analyse

    return analyse(job, folder, fetch, progress)


def analyse_tennis(job: dict, folder: Path, fetch, progress: Callable[[str, float], None]):
    """A tennis match: its video fetched, analysed, ((name, path, type) to send, match.json).
    See nitomatch/sports/tennis/worker.py."""
    from nitomatch.sports.tennis.worker import analyse as tennis

    return tennis(job, folder, fetch, progress)


def tennis_summary(match: dict, seconds: float, device: str) -> dict:
    from nitomatch.sports.tennis.worker import summary as tennis

    return {**tennis(match), "processing_s": round(seconds, 1), "device": device}


def analyse_table_tennis(job: dict, folder: Path, fetch, progress: Callable[[str, float], None]):
    """A table tennis match: its video fetched, analysed, ((name, path, type) to send, match.json).
    See nitomatch/sports/table_tennis/worker.py."""
    from nitomatch.sports.table_tennis.worker import analyse as table_tennis

    return table_tennis(job, folder, fetch, progress)


def table_tennis_summary(match: dict, seconds: float, device: str) -> dict:
    from nitomatch.sports.table_tennis.worker import summary as table_tennis

    return {**table_tennis(match), "processing_s": round(seconds, 1), "device": device}


def analyse_volleyball(job: dict, folder: Path, fetch, progress: Callable[[str, float], None]):
    """A volleyball match: its video fetched, analysed, ((name, path, type) to send, match.json).
    See nitomatch/sports/volleyball/worker.py."""
    from nitomatch.sports.volleyball.worker import analyse as volleyball

    return volleyball(job, folder, fetch, progress)


def volleyball_summary(match: dict, seconds: float, device: str) -> dict:
    from nitomatch.sports.volleyball.worker import summary as volleyball

    return {**volleyball(match), "processing_s": round(seconds, 1), "device": device}


def measure_football(job: dict, folder: Path, fetch, progress: Callable[[str, float], None]):
    """A motion job: the movement of a camera that follows play, ((name, path, type) to send, figures).
    See nitomatch/sports/football/worker.py."""
    from nitomatch.sports.football.worker import measure

    return measure(job, folder, fetch, progress)


def motion_summary(found: dict, seconds: float, device: str) -> dict:
    return {**found, "processing_s": round(seconds, 1), "device": device}


# the sports that fetch their own files and say what to send: (the whole job, its summary)
OWN = {
    "football": (analyse_football, football_summary),
    "goalkeeper": (analyse_goalkeeper, goalkeeper_summary),
    "padel": (analyse_padel, tennis_summary),
    "table_tennis": (analyse_table_tennis, table_tennis_summary),
    "tennis": (analyse_tennis, tennis_summary),
    "volleyball": (analyse_volleyball, volleyball_summary),
}
# jobs that are not analyses, by kind then sport: the same (the whole job, its summary)
OTHER = {"motion": {"football": (measure_football, motion_summary)}}


def kinds_of(sports: list[str]) -> list[str]:
    """The kinds of jobs a worker taking these sports can do: analyses, and for football the movement of a
    camera that follows play."""
    return ["analysis", *(kind for kind, by_sport in OTHER.items() if set(by_sport) & set(sports))]


def is_own_trouble(exc: BaseException) -> bool:
    """Would another attempt, here or on another machine, have a chance? Yes when this
    machine was the problem (memory, disk, network), no when the video or its settings
    were: the same analysis would fail the same way."""
    from .memory import is_out_of_memory

    return isinstance(exc, OSError) or is_out_of_memory(exc)


def work(server: Server, job: dict, workdir: Path, device: str = "", run=None) -> str:
    """One job, from its video to its results. Returns "done", "failed" or "dropped" (the
    server took the job back). The job's folder is removed whatever happens: the video of
    a member does not stay on a worker. `run` stands for `analyse` (`analyse_football` for
    a football job, `analyse_goalkeeper` for a goalkeeper one, `analyse_volleyball` for a volleyball one) in
    the tests."""
    kind = str(job.get("kind") or "analysis")
    football = job.get("sport") == "football" and kind == "analysis"
    own = OWN.get(job.get("sport")) if kind == "analysis" else (OTHER.get(kind) or {}).get(job.get("sport"))
    job_id, video = job["id"], job["video"]
    if own is None and kind != "analysis":
        # the server sent a kind of job this worker never said it could do
        server.post(f"jobs/{job_id}/failed/", {"error": f"no {kind} job for {job.get('sport')}", "retry": True})
        return "failed"
    run = run or (own[0] if own else analyse)
    what = "analysis" if kind == "analysis" else kind
    log(
        f"{what} {job_id}: {video.get('duration_s') or 0:.0f} s of {job['sport']}"
        + (f" ({len(job.get('videos') or [video])} cameras)" if football else "")
        + f", attempt {job.get('attempt', 1)}"
    )
    folder = Path(tempfile.mkdtemp(prefix=f"{job_id[:8]}-", dir=workdir))
    token = CancelToken()
    every = max(REPORT_MIN_S, min(REPORT_MAX_S, float(job.get("silence_seconds") or 300) / 10))
    started = time.time()
    try:
        with Reporter(server, job_id, token, every) as report, cancellable(token):
            if own:
                results, found = run(job, folder, server.download, report)
            else:
                # the name comes from the server: only its last part is used, inside the folder
                name = Path(str(video.get("name") or "")).name
                source = folder / (name if name.strip(".") else "video.mp4")
                server.download(video["url"], source, video.get("size"))
                found = run(source, folder / "out", job["settings"], report)
                results = [
                    (name, folder / "out" / name, content_type)
                    for name, content_type in OUTPUTS.items()
                    if (folder / "out" / name).is_file()
                ]
            seconds = time.time() - started
            sent = []
            report("upload", 0.0)
            for index, (name, path, content_type) in enumerate(results):
                try:
                    server.upload(job_id, name, path, content_type)
                except OSError as exc:
                    if not name.startswith(SPARE):
                        raise
                    log(f"{what} {job_id}: {name} not sent, left out ({exc})")
                    continue
                sent.append({"name": name, "content_type": content_type})
                report("upload", (index + 1) / len(results))
        told = (own[1] if own else summary)(found, seconds, device)
        server.post(f"jobs/{job_id}/done/", {"outputs": sent, "summary": told})
        log(f"{what} {job_id}: done in {seconds:.0f} s")
        return "done"
    except (Gone, Cancelled):
        log(f"{what} {job_id}: dropped")
        return "dropped"
    except BaseException as exc:
        stopped = isinstance(exc, KeyboardInterrupt)
        text = "the worker was stopped" if stopped else f"{type(exc).__name__}: {exc}"
        log(f"{what} {job_id}: failed ({text})")
        # what the stopped analysis measured that is worth keeping (the movement of a camera that follows play
        # whose marks were not found): sent first, the server keeps it when it is told
        for name, path, content_type in [] if stopped else getattr(exc, "kept", None) or []:
            try:
                server.upload(job_id, name, path, content_type)
            except Exception as kept_error:  # the failure is still told
                log(f"{what} {job_id}: {name} not sent ({kept_error})")
        try:
            # a worker stopped by its owner gives the job back at once, rather than
            # leaving the server to notice its silence
            server.post(f"jobs/{job_id}/failed/", {"error": text[:2000], "retry": stopped or is_own_trouble(exc)})
        except (Gone, OSError):
            pass
        if stopped:
            raise
        return "failed"
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def ready(sports: list[str]) -> str:
    """Checks that this machine can analyse `sports`, and names what it will analyse on. A
    worker that silently did less than what was paid for would be worse than one that
    refuses."""
    from . import device

    try:
        chosen = device.current()
    except ValueError as exc:  # NITOMATCH_DEVICE asks for a card this PyTorch cannot use
        raise Stop(str(exc)) from exc
    if "badminton" in sports:
        from .shuttle import ShuttleTracker

        if not ShuttleTracker.available():
            raise Stop(
                "shuttle weights not found: run python scripts/download_models.py first"
                " (or leave badminton out: --sports football)"
            )
    if "football" in sports:
        try:
            import nitomatch.sports.football.worker  # noqa: F401
        except ImportError as exc:
            raise Stop(f"football cannot be analysed here ({exc}): leave it out with --sports badminton") from exc
    if "goalkeeper" in sports:
        try:
            import nitomatch.sports.football.goalkeeper.worker  # noqa: F401
        except ImportError as exc:
            raise Stop(f"goalkeeper cannot be analysed here ({exc}): leave it out with --sports") from exc
    if "tennis" in sports or "padel" in sports:
        try:
            import nitomatch.sports.tennis.worker  # noqa: F401
        except ImportError as exc:
            raise Stop(f"tennis cannot be analysed here ({exc}): leave it out with --sports") from exc
        from nitomatch.sports.tennis.detect import WASB_WEIGHTS

        if not WASB_WEIGHTS.is_file():
            raise Stop(
                "tennis ball weights not found: run python scripts/download_models.py first"
                " (or leave tennis out with --sports)"
            )
    if "table_tennis" in sports:
        try:
            import nitomatch.sports.table_tennis.worker  # noqa: F401
        except ImportError as exc:
            raise Stop(f"table tennis cannot be analysed here ({exc}): leave it out with --sports") from exc
        from nitomatch.sports.table_tennis.ball import WEIGHTS

        if not WEIGHTS.is_file():
            raise Stop(
                "table tennis ball weights not found: run python scripts/download_models.py first"
                " (or leave table_tennis out with --sports)"
            )
    if "volleyball" in sports:
        try:
            import nitomatch.sports.volleyball.worker  # noqa: F401
        except ImportError as exc:
            raise Stop(f"volleyball cannot be analysed here ({exc}): leave it out with --sports") from exc
    return chosen.name if chosen.accelerated else "CPU"


def sports_of(text: str) -> list[str]:
    chosen = [s.strip() for s in text.split(",") if s.strip()]
    unknown = [s for s in chosen if s not in SPORTS]
    if unknown or not chosen:
        raise Stop(f"--sports: {', '.join(unknown) or 'none given'}? (expected some of {', '.join(SPORTS)})")
    return list(dict.fromkeys(chosen))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="worker", description="NitoMatch: analyse the videos a server hands out.")
    ap.add_argument(
        "--server",
        default=os.environ.get("NITOMATCH_WORKER_SERVER", ""),
        help="address of the server, e.g. https://app.nitomatch.com (or NITOMATCH_WORKER_SERVER)",
    )
    ap.add_argument(
        "--token",
        default=os.environ.get("NITOMATCH_WORKER_TOKEN", ""),
        help="this worker's token (better given as NITOMATCH_WORKER_TOKEN)",
    )
    ap.add_argument(
        "--workdir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "nitomatch-worker",
        help="where videos are kept while they are analysed (removed after each one)",
    )
    ap.add_argument("--poll", type=float, default=10, help="seconds between two questions when there is no work")
    ap.add_argument("--once", action="store_true", help="stop after one analysis, or at once when there is none")
    ap.add_argument(
        "--sports",
        default=os.environ.get("NITOMATCH_WORKER_SPORTS", ",".join(SPORTS)),
        help=f"the sports to take, separated by commas (default: {','.join(SPORTS)}, or NITOMATCH_WORKER_SPORTS)",
    )
    return ap


def _interrupt(*_signal) -> None:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        server = Server(args.server, args.token)
        sports = sports_of(args.sports)
        device = ready(sports)
    except Stop as exc:
        print(f"worker: {exc}", file=sys.stderr)
        return 2
    args.workdir.mkdir(parents=True, exist_ok=True)
    try:
        # a rented machine is stopped with SIGTERM, not Ctrl+C: same way out
        signal.signal(signal.SIGTERM, _interrupt)
    except ValueError:  # not the main thread (a program that embeds the worker)
        pass
    log(f"analysing {' and '.join(sports)} on {device}; asking {server.base} for work (Ctrl+C to stop)")
    try:
        while True:
            job = None
            try:
                job = server.post(
                    "claim/", {"sports": sports, "kinds": kinds_of(sports), "version": f"nitomatch worker, {device}"}
                )["job"]
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    print("worker: the server refuses this token", file=sys.stderr)
                    return 2
                log(f"the server answered {exc.code}; asking again in {args.poll:.0f} s")
            except (Gone, OSError) as exc:
                log(f"server unreachable ({exc}); asking again in {args.poll:.0f} s")
            if job:
                work(server, job, args.workdir, device)
            if args.once:
                return 0
            if not job:
                time.sleep(args.poll)
    except KeyboardInterrupt:
        log("stopped")
        return 130


if __name__ == "__main__":
    sys.exit(main())
