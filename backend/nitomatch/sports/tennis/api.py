"""The tennis routes (/api/tennis/...): the videos sent, their preparation (the part to analyse, the court's
corners), the analysis queue, the results (match.json), the HUD video, the corrections."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Annotated, Literal

import cv2
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from nitobad import service
from nitobad.video import read_frame, read_frames

from . import bundle as bundles
from .jobs import TennisStore
from .court import SPORT, PADEL

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
Side = Literal["A", "B"]
Pair = Annotated[list[Annotated[str, Field(max_length=80)]], Field(max_length=2)]
Players = Annotated[list[Pair], Field(max_length=2)]
TwoHands = Annotated[list[Literal["", "left", "right"]], Field(max_length=2)]
PlayerHands = Annotated[list[TwoHands], Field(max_length=2)]


class Corners(BaseModel):
    corners: list[list[float]] = Field(min_length=4, max_length=4)
    t: float = 0.0


class LentCorners(Corners):
    url: str = Field(min_length=10, max_length=4096)  # the video, lent through a link


class PlayerSearch(BaseModel):
    """Who plays from which end at the start of the part to analyse: looked for around the court confirmed."""

    corners: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    corners_t: float = Field(0.0, ge=0)  # the picture they were placed on
    mode: Literal["singles", "doubles"] = "doubles" if PADEL else "singles"
    start: float = Field(0.0, ge=0)
    end: float | None = Field(None, gt=0)  # the end of the video when not given
    refused: list[Annotated[float, Field(ge=0)]] = Field([], max_length=60)  # the pictures (their time) refused
    # the picture they were found in: their faces are then looked for in the next ones
    found_t: float | None = Field(None, ge=0)


class LentPlayerSearch(PlayerSearch):
    url: str = Field(min_length=10, max_length=4096)
    duration: float = Field(gt=0)


class LocalBundle(BaseModel):
    bundle: str = Field(min_length=1, max_length=4096)  # in the data folder or a folder given with NITOMATCH_VIDEOS
    video: str = Field(min_length=1, max_length=4096)  # the match's video, there too
    name: str = Field(pattern=r"^[0-9a-f]{8,64}$")  # the id the job takes here
    replace: bool = False


class ScoreStart(BaseModel):
    sets: list[int] = Field(default=[0, 0], min_length=2, max_length=2)
    games: list[int] = Field(default=[0, 0], min_length=2, max_length=2)
    points: list[int] = Field(default=[0, 0], min_length=2, max_length=2)
    server: Side | None = None


class Hud(BaseModel):
    lang: Literal["fr", "en"] = "fr"
    accent: str = Field(default="#c8f03c", pattern=r"^#[0-9a-fA-F]{6}$")
    scoreboard: bool = True
    corner: Literal["TL", "TR", "BL", "BR"] = "TR"
    trail: bool = True
    bounces: bool = True
    shots: bool = True


if PADEL:
    from .setup import Hud  # noqa: F811


class Override(BaseModel):
    shots: (
        dict[
            str,
            Literal[
                "forehand",
                "backhand",
                "groundstroke",
                "volley",
                "smash",
                "lob",
                "drop",
                "bandeja",
                "double_glass",
                "bajada",
                "glass",
                "vibora",
                "return",
                "serve",
            ],
        ]
        | None
    ) = None
    winner: Side | None = None
    ignore: bool = False


class StartRequest(BaseModel):
    corners: list[list[float]] = Field(min_length=4, max_length=4)
    corners_t: float | None = Field(default=None, ge=0)  # the picture they were placed on, seconds of the whole video
    mode: Literal["singles", "doubles"] = "singles"
    names: list[str] = Field(default=["", ""], max_length=2)
    players: Players = []  # padel: the four names
    players_t: float | None = Field(default=None, ge=0)  # the picture they were named on: left, then right
    player_hands: PlayerHands = []  # padel: the racket hand of each of the four
    near_at_start: Literal["", "A", "B"] = ""
    format: int = Field(default=1, ge=1, le=7)
    score_start: ScoreStart = ScoreStart()
    level: Literal["beginner", "club", "competitive", "pro"] = "club"
    hands: dict[Side, Literal["left", "right"]] = {}  # a player left out: read from the video
    trim: list[float] | None = Field(default=None, max_length=2)
    init_time: float = 0.0
    focal: float | None = Field(default=None, gt=100, lt=20000)
    point_overrides: dict[str, Override] = {}
    hud: Hud = Hud()


class CorrectRequest(BaseModel):
    names: list[str] | None = Field(default=None, max_length=2)
    players: Players | None = None
    player_hands: PlayerHands | None = None
    near_at_start: Literal["", "A", "B"] | None = None
    format: int | None = Field(default=None, ge=1, le=7)
    score_start: ScoreStart | None = None
    level: Literal["beginner", "club", "competitive", "pro"] | None = None
    hands: dict[Side, Literal["left", "right"]] | None = None
    point_overrides: dict[str, Override] | None = None
    hud: Hud | None = None


def _jpeg(frame, quality: int = 88) -> Response:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(500, "encoding failed")
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


def _snapped(img, corners: list[list[float]]) -> dict:
    """The corners placed by hand, put exactly on the painted lines (the lines' crossings, calibrate.py)."""
    if PADEL:
        return {"corners": corners, "how": "manual", "score": 0.0}
    from .calibrate import fit_lines, snap_corners

    try:
        got = fit_lines(img, corners)
        if got.get("crossings", 0) >= 4 and got.get("error_px", 99) < 6:
            return {"corners": got["corners"], "how": "lines", "error_px": got["error_px"]}
    except Exception:
        pass
    got = snap_corners(img, corners)
    return {"corners": got["corners"], "how": "snap", "score": got["score"]}


def _players(picture, pictures, duration: float, req: PlayerSearch) -> dict:
    """The players at the start, to be named (portraits.py). `picture(t)`: that of the video at `t`; `pictures(times)`:
    several of them."""
    import numpy as np

    from nitobad.detect import PoseDetector

    from .court import Court
    from .portraits import faces, search

    end = min(req.end or duration, duration)
    if req.start >= end:
        raise HTTPException(422, "start: after the end of the part to analyse")
    corners = np.asarray(req.corners, dtype=np.float64)
    if PADEL:
        from .anchors import outer

        corners = outer(corners)

    def find(pictures, size):
        detector = PoseDetector.shared()
        return detector.detect(pictures, imgsz=size) if size else detector.detect(pictures)

    court, count = Court(corners), 2 if req.mode == "doubles" else 1
    if req.found_t is not None:
        seen = faces(picture, pictures, find, court, req.start, end, req.found_t, req.refused, count)
    else:
        seen = search(picture, find, court, req.corners_t, req.start, end, req.refused, count)
    return {"found": seen}


def _lent_frame(url: str, t: float):
    """A picture of a video that stays on the server that lends it: for the app run as a service (nitobad/service.py)."""
    if not service.token():
        raise HTTPException(404, "not found")
    if not service.link_ok(url):
        raise HTTPException(400, "not a web link")
    try:
        return read_frame(url, t)
    except Exception as exc:
        raise HTTPException(409, f"the picture could not be read: {exc}")


def build_router(store: TennisStore) -> APIRouter:
    r = APIRouter(prefix="/api/" + SPORT)

    def job_of(job_id: str) -> dict:
        try:
            return store.get(job_id)
        except KeyError:
            raise HTTPException(404, "job not found")

    def match_of(job_id: str) -> dict:
        job_of(job_id)
        path = store.dir(job_id) / "match.json"
        if not path.exists():
            raise HTTPException(404, "no results yet")
        return json.loads(path.read_text(encoding="utf-8"))

    @r.get("/jobs")
    def list_jobs() -> list[dict]:
        return [store.with_left(job) for job in store.list()]

    @r.put("/jobs", status_code=201)
    async def receive_job(request: Request, name: str = "video.mp4") -> dict:
        """A video sent as the raw body of the request, written once and straight in its place (the form of POST is
        first written whole in the temporary folder: twice its size on the disk)."""
        name = Path(name).name
        if Path(name).suffix.lower() not in VIDEO_EXT:
            raise HTTPException(400, "unsupported file type")
        try:
            return await store.receive(name, request.stream(), int(request.headers.get("content-length") or 0))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @r.post("/jobs")
    def create_job(file: UploadFile = File(...)) -> dict:
        name = Path(file.filename or "video.mp4").name
        if Path(name).suffix.lower() not in VIDEO_EXT:
            raise HTTPException(400, "unsupported file type")
        try:
            return store.create(name, file.file)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @r.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        return store.with_left(job_of(job_id))

    @r.delete("/jobs/{job_id}")
    def delete_job(job_id: str) -> dict:
        job_of(job_id)
        try:
            deleted = store.delete(job_id)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return {"ok": True, "pending": not deleted}

    @r.get("/jobs/{job_id}/thumbnail")
    def thumbnail(job_id: str):
        job_of(job_id)
        return FileResponse(store.dir(job_id) / "thumb.jpg", media_type="image/jpeg")

    @r.get("/jobs/{job_id}/frame")
    def frame(job_id: str, t: float = 0.0):
        job_of(job_id)
        return _jpeg(read_frame(store.video_path(job_id), t))

    @r.post("/jobs/{job_id}/court/snap")
    def court_snap(job_id: str, req: Corners) -> dict:
        job_of(job_id)
        return _snapped(read_frame(store.video_path(job_id), req.t), req.corners)

    @r.post("/court/snap/lent")
    def lent_court_snap(req: LentCorners) -> dict:
        """The same on a video that stays on the server that lends it."""
        return _snapped(_lent_frame(req.url, req.t), req.corners)

    @r.post("/jobs/{job_id}/players/find")
    def players_find(job_id: str, req: PlayerSearch) -> dict:
        duration, video = job_of(job_id)["meta"]["duration_s"], store.video_path(job_id)
        return _players(lambda t: read_frame(video, t), lambda times: read_frames(video, times), duration, req)

    @r.post("/players/find/lent")
    def lent_players_find(req: LentPlayerSearch) -> dict:
        def pictures(times):
            return (_lent_frame(req.url, t) for t in times)

        return _players(lambda t: _lent_frame(req.url, t), pictures, req.duration, req)

    @r.post("/jobs/{job_id}/start")
    def start(job_id: str, req: StartRequest) -> dict:
        job_of(job_id)
        try:
            return store.enqueue(job_id, req.model_dump())
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(409 if isinstance(exc, RuntimeError) else 400, str(exc))

    @r.post("/jobs/{job_id}/correct")
    def correct(job_id: str, req: CorrectRequest) -> dict:
        job_of(job_id)
        changes = {k: v for k, v in req.model_dump(exclude_unset=True).items() if v is not None}
        try:
            return store.correct(job_id, changes)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(409 if isinstance(exc, RuntimeError) else 400, str(exc))

    @r.post("/jobs/{job_id}/render")
    def render(job_id: str) -> dict:
        job_of(job_id)
        try:
            return store.redraw(job_id)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    @r.post("/jobs/{job_id}/cancel")
    def cancel(job_id: str) -> dict:
        job_of(job_id)
        try:
            return store.cancel(job_id)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    @r.get("/jobs/{job_id}/video")
    def output_video(job_id: str, download: bool = False):
        job = job_of(job_id)
        path = store.dir(job_id) / "output.mp4"
        if not path.exists():
            raise HTTPException(404, "no output yet")
        name = f"{Path(job['filename']).stem}-hud.mp4" if download else None
        return FileResponse(path, media_type="video/mp4", filename=name)

    @r.get("/jobs/{job_id}/source")
    def source_video(job_id: str):
        job = job_of(job_id)
        if job.get("video_url"):
            raise HTTPException(409, "the video of this job is not here")
        return FileResponse(store.video_path(job_id))

    @r.get("/jobs/{job_id}/analysed")
    def analysed_video(job_id: str):
        """The part of the video analysed, without the HUD: the times of match.json are its own."""
        job_of(job_id)
        cut = sorted(store.dir(job_id).glob("trim_*.mp4"))
        if cut:
            return FileResponse(cut[0], media_type="video/mp4")
        return FileResponse(store.video_path(job_id))

    @r.get("/jobs/{job_id}/match.json")
    def match_file(job_id: str, download: bool = False):
        """The analysis in NitoMatch's public format (schema/tennis.match.schema.json)."""
        doc = match_of(job_id)
        job = job_of(job_id)
        doc = {**doc, "file": job.get("filename")}
        headers = (
            {"Content-Disposition": f'attachment; filename="nitomatch-{SPORT}-{job_id}.json"'} if download else None
        )
        return JSONResponse(doc, headers=headers)

    @r.get("/jobs/{job_id}/tracks")
    def tracks(job_id: str, t0: float = 0.0, t1: float = 1e9, every: int = 1):
        """The players' places on the court (metres) and the ball in the picture, between t0 and t1, for the
        replay: one row per kept sample."""
        import numpy as np

        job_of(job_id)
        path = store.dir(job_id) / "tracks.npz"
        if not path.exists():
            raise HTTPException(404, "no tracks yet")
        with np.load(path) as z:
            sps = float(z["sps"])
            a, b = max(0, int(t0 * sps)), min(len(z["ball_seen"]), int(t1 * sps) + 1)
            every = max(1, int(every))
            pos = z["pos"][:, a:b:every].astype(np.float64)
            side = z["side"].tolist()
        pos = np.where(np.isfinite(pos), np.round(pos, 2), None)
        return {"sps": sps / every, "t0": a / sps, "side": side, "pos": pos.tolist()}

    @r.get("/jobs/{job_id}/replay/{point}")
    def replay(job_id: str, point: int) -> dict:
        """The 3D scene of a point, by its place in match.json: the players' bodies and the ball (replay.py)."""
        from . import replay as scene

        if PADEL:
            raise HTTPException(404, "the 3D replay is drawn for tennis only")
        job_of(job_id)
        folder = store.dir(job_id)
        if not (folder / "match.json").exists() or not (folder / "tracks.npz").exists():
            raise HTTPException(404, "no results yet")
        match = json.loads((folder / "match.json").read_text(encoding="utf-8"))
        if not 0 <= point < len(match["points"]):
            raise HTTPException(404, "no such point")
        return scene.build(folder, match, point)

    @r.get("/jobs/{job_id}/bundle")
    def bundle(job_id: str):
        """The analysis as a file to open on another computer (bundle.py): everything but its videos."""
        job = job_of(job_id)
        target = store.root / f"export-{job_id}-{uuid.uuid4().hex[:8]}.zip"
        try:
            path = bundles.export(
                store.dir(job_id), job.get("settings") or {}, job.get("meta") or {}, job["filename"], job_id, target
            )
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        return FileResponse(
            path,
            media_type="application/zip",
            filename=f"nitomatch-{SPORT}-{job_id}.zip",
            background=BackgroundTask(path.unlink, missing_ok=True),
        )

    @r.post("/import/local", status_code=201)
    def import_local(req: LocalBundle) -> dict:
        """A bundle already on this computer made a job, its video read where it is (409 when the name is taken,
        unless `replace`)."""
        try:
            found = store.here(req.bundle, {".zip"})
            return bundles.import_into(store, found, store.here(req.video, VIDEO_EXT), req.name, req.replace)
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except (FileExistsError, RuntimeError) as exc:
            raise HTTPException(409, str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(400, str(exc))

    @r.post("/jobs/{job_id}/hud/preview")
    def hud_preview(job_id: str, req: Hud, t: float = 0.0):
        from .hud import preview

        job_of(job_id)
        doc = match_of(job_id)
        d = store.dir(job_id)
        cut = sorted(d.glob("trim_*.mp4"))
        video = cut[0] if cut else store.video_path(job_id)
        return Response(preview(Path(video), d, doc, req.model_dump(), t), media_type="image/jpeg")

    if PADEL:
        from .setup import add

        add(r, store, job_of)

    return r
