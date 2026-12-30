"""The table tennis routes (/api/table-tennis/...): the videos sent, their preparation (the part to analyse, the
table's corners), the analysis queue, the results (match.json), the drawn video, the corrections."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Annotated, Literal

import cv2
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.background import BackgroundTask

from nitobad import service
from nitobad.video import read_frame, read_frames

from . import bundle as bundles
from .jobs import TableTennisStore
from .looks import Looks

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
Side = Literal["A", "B"]


class Corners(BaseModel):
    corners: list[list[float]] = Field(min_length=4, max_length=4)
    t: float = 0.0


class LentCorners(Corners):
    url: str = Field(min_length=10, max_length=4096)  # the video, lent through a link


class SeenTable(BaseModel):
    model_config = ConfigDict(extra="allow")  # the rest of what was answered comes back as it is

    corners: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    edges: float
    t: float


class TableSearch(BaseModel):
    """How far the search is: what the last answer said, and what the user refused, by its place in `seen`."""

    start: float = 0.0
    looked: int = Field(0, ge=0)
    seen: list[SeenTable] = Field([], max_length=20)
    refused: list[Annotated[int, Field(ge=0)]] = Field([], max_length=20)


class LentTableSearch(TableSearch):
    url: str = Field(min_length=10, max_length=4096)
    duration: float = Field(gt=0)


class PlayerSearch(BaseModel):
    """Who stands at which end at the start of the part to analyse: looked for around the table confirmed."""

    corners: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    corners_t: float = Field(0.0, ge=0)  # the picture they were placed on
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
    games: list[int] = Field(default=[0, 0], min_length=2, max_length=2)
    points: list[int] = Field(default=[0, 0], min_length=2, max_length=2)
    server: Side | None = None


Colour = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]
Corner = Literal["TL", "TR", "BL", "BR"]


class Hud(BaseModel):
    """What is drawn on the video, and how: hud.DEFAULTS says what each one is."""

    lang: Literal["fr", "en"] = "fr"
    theme: Literal["broadcast", "esport", "minimal"] = "broadcast"
    accent: Colour = "#4fd8ff"
    panel: Colour = "#0e1822"
    text: Colour = "#f5f5f5"
    opacity: float = Field(default=0.8, ge=0.2, le=1.0)
    scale: float = Field(default=1.0, ge=0.6, le=1.6)
    colors: list[Colour] | None = Field(default=None, min_length=2, max_length=2)
    ball_color: Colour | Literal[""] = ""
    scoreboard: bool = True
    games: bool = True
    server: bool = True
    corner: Corner = "TL"
    strip: bool = True
    rally_no: bool = True
    strokes: bool = True
    seconds: bool = True
    fastest: bool = True
    strip_pos: Literal["top", "bottom"] = "top"
    trail: bool = True
    bounces: bool = True
    shots: bool = True
    speed: bool = True
    spin: bool = True
    kind: bool = False
    landings: bool = True
    landings_pos: Corner = "BR"
    ending: bool = True
    how: bool = True
    length: bool = True
    club_name: str = Field(default="", max_length=40)
    logo: str = Field(default="", pattern=r"^[0-9a-f]{0,32}$")
    logo_pos: Corner = "TR"

    @model_validator(mode="before")
    @classmethod
    def _older(cls, given):
        """`summary`: one switch for three panels, before each had its own."""
        if isinstance(given, dict) and given.get("summary") is False:
            return {"strip": False, "landings": False, "ending": False, **given}
        return given


class SampleRequest(Corners):
    """The overlay on a picture of a video not analysed yet: the one at `t`, its table's corners placed there."""

    hud: Hud = Hud()
    names: list[Annotated[str, Field(max_length=80)]] = Field(default=["", ""], max_length=2)
    games_to_win: int = Field(default=3, ge=1, le=4)
    points: Literal[11, 21] = 11
    scene: Literal["rally", "point"] = "rally"


class LentSample(SampleRequest):
    url: str = Field(min_length=10, max_length=4096)  # the video, lent through a link


class RenderRequest(BaseModel):
    hud: Hud | None = None  # the one kept with the match when none is given


class Look(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    hud: Hud


class Override(BaseModel):
    winner: Side | None = None
    ignore: bool = False


Level = Literal["beginner", "club", "regional", "national"]
Hand = Literal["left", "right"]


class StartRequest(BaseModel):
    corners: list[list[float]] = Field(min_length=4, max_length=4)
    corners_t: float | None = Field(default=None, ge=0)  # the picture they were placed on, seconds of the whole video
    names: list[str] = Field(default=["", ""], max_length=2)
    end_at_start: Literal["", "A", "B"] = ""
    games_to_win: int = Field(default=3, ge=1, le=4)
    points: Literal[11, 21] = 11
    score_start: ScoreStart = ScoreStart()
    level: Level = "club"
    hands: dict[Side, Hand] = {}  # a player left out: read from the video
    trim: list[float] | None = Field(default=None, max_length=2)
    init_time: float = 0.0
    focal: float | None = Field(default=None, gt=100, lt=20000)
    point_overrides: dict[str, Override] = {}
    hud: Hud = Hud()


class CorrectRequest(BaseModel):
    names: list[str] | None = Field(default=None, max_length=2)
    end_at_start: Literal["", "A", "B"] | None = None
    games_to_win: int | None = Field(default=None, ge=1, le=4)
    points: Literal[11, 21] | None = None
    score_start: ScoreStart | None = None
    level: Level | None = None
    hands: dict[Side, Hand] | None = None
    game_scores: list[tuple[int, int]] | None = Field(default=None, max_length=7)  # how the first games ended
    point_overrides: dict[str, Override] | None = None
    hud: Hud | None = None


def _jpeg(frame, quality: int = 88) -> Response:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(500, "encoding failed")
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


def _snapped(img, corners: list[list[float]]) -> dict:
    """The corners placed by hand, put exactly on the table's corners (snap.py)."""
    from .snap import snap

    return snap(img, corners)


def _searched(picture, duration: float, req: TableSearch) -> dict:
    """The table looked for by itself in one more picture of the video (table_search.py), to be confirmed.
    `picture(t)`: that of the video at `t`."""
    from .find_table import propose
    from .table_search import step

    seen = [s.model_dump() for s in req.seen]
    if any(i >= len(seen) for i in req.refused):
        raise HTTPException(422, "refused: not one of those seen")
    try:
        return step(lambda t: propose(picture(t)), duration, req.start, req.looked, seen, req.refused)
    except FileNotFoundError as exc:  # its weights are optional: the corners are then placed by hand
        raise HTTPException(503, str(exc))


def _players(picture, pictures, duration: float, req: PlayerSearch) -> dict:
    """The two players at the start, to be named (portraits.py). `picture(t)`: that of the video at `t`;
    `pictures(times)`: several of them."""
    from nitobad.detect import PoseDetector

    from .detect import PEOPLE_IMGSZ
    from .portraits import faces, search

    end = min(req.end or duration, duration)
    if req.start >= end:
        raise HTTPException(422, "start: after the end of the part to analyse")

    def find(img):
        return PoseDetector.shared().detect([img], imgsz=PEOPLE_IMGSZ)[0]

    at = req.corners, req.corners_t, req.start, end
    try:
        if req.found_t is not None:
            return {"found": faces(picture, pictures, find, *at, req.found_t, req.refused)}
        return {"found": search(picture, find, *at, req.refused)}
    except ValueError as exc:  # corners that make no table
        raise HTTPException(400, str(exc))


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


def _sampled(video, req: SampleRequest) -> Response:
    from .hud_sample import sample

    given = req.hud.model_dump()
    picture = sample(video, req.corners, req.t, given, req.names, req.scene, req.games_to_win, req.points)
    return Response(picture, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def build_router(store: TableTennisStore) -> APIRouter:
    r = APIRouter(prefix="/api/table-tennis")
    looks = Looks(store.root / "hud_templates.json")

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

    @r.post("/jobs/{job_id}/table/snap")
    def table_snap(job_id: str, req: Corners) -> dict:
        job_of(job_id)
        return _snapped(read_frame(store.video_path(job_id), req.t), req.corners)

    @r.post("/table/snap/lent")
    def lent_table_snap(req: LentCorners) -> dict:
        return _snapped(_lent_frame(req.url, req.t), req.corners)

    @r.post("/jobs/{job_id}/table/find")
    def table_find(job_id: str, req: TableSearch) -> dict:
        duration, video = job_of(job_id)["meta"]["duration_s"], store.video_path(job_id)
        return _searched(lambda t: read_frame(video, t), duration, req)

    @r.post("/table/find/lent")
    def lent_table_find(req: LentTableSearch) -> dict:
        return _searched(lambda t: _lent_frame(req.url, t), req.duration, req)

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
    def render(job_id: str, req: RenderRequest | None = None) -> dict:
        job_of(job_id)
        try:
            return store.redraw(job_id, req.hud.model_dump() if req and req.hud else None)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    @r.post("/jobs/{job_id}/condensed")
    def make_condensed(job_id: str) -> dict:
        """The condensed match (condensed.py), made from the results as they stand."""
        job_of(job_id)
        try:
            return store.draw_condensed(job_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    @r.get("/jobs/{job_id}/condensed")
    def condensed(job_id: str, download: bool = False):
        job = job_of(job_id)
        path = store.dir(job_id) / "condensed.mp4"
        if not path.exists():
            raise HTTPException(404, "no condensed match yet")
        name = f"{Path(job['filename']).stem}-condensed.mp4" if download else None
        return FileResponse(path, media_type="video/mp4", filename=name)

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
        """The part of the video analysed, without the drawings: the times of match.json are its own."""
        job_of(job_id)
        cut = sorted(store.dir(job_id).glob("trim_*.mp4"))
        if cut:
            return FileResponse(cut[0], media_type="video/mp4")
        return FileResponse(store.video_path(job_id))

    @r.get("/jobs/{job_id}/match.json")
    def match_file(job_id: str, download: bool = False):
        """The analysis in NitoMatch's public format (schema/table_tennis.match.schema.json)."""
        doc = match_of(job_id)
        job = job_of(job_id)
        doc = {**doc, "file": job.get("filename")}
        headers = (
            {"Content-Disposition": f'attachment; filename="nitomatch-table-tennis-{job_id}.json"'}
            if download
            else None
        )
        return JSONResponse(doc, headers=headers)

    @r.get("/jobs/{job_id}/tracks")
    def tracks(job_id: str, t0: float = 0.0, t1: float = 1e9, every: int = 1):
        """The players' places (table metres) and the ball in the picture (fractions of it), between t0 and t1: one
        row per kept frame."""
        import numpy as np

        job_of(job_id)
        path = store.dir(job_id) / "tracks.npz"
        if not path.exists():
            raise HTTPException(404, "no tracks yet")
        with np.load(path) as z:
            fps = float(z["fps"])
            a, b = max(0, int(t0 * fps)), min(len(z["ball_seen"]), int(t1 * fps) + 1)
            every = max(1, int(every))
            pos = z["pos"][:, a:b:every].astype(np.float64)
            ball = np.where(z["ball_seen"][a:b:every, None], z["ball_xy"][a:b:every] / z["size"], np.nan)
            side = z["side"].tolist()

        def rows(x, digits):
            return np.where(np.isfinite(x), np.round(x.astype(np.float64), digits), None).tolist()

        return {"fps": fps / every, "t0": a / fps, "side": side, "pos": rows(pos, 2), "ball": rows(ball, 4)}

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
            filename=f"nitomatch-table-tennis-{job_id}.zip",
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

    @r.post("/jobs/{job_id}/hud/sample")
    def hud_sample(job_id: str, req: SampleRequest):
        """The overlay as the video will have it, before the analysis: a made-up rally on a picture of the video."""
        job_of(job_id)
        try:
            return _sampled(store.video_path(job_id), req)
        except ValueError as exc:  # corners that make no table
            raise HTTPException(400, str(exc))

    @r.post("/hud/sample/lent")
    def lent_hud_sample(req: LentSample):
        """The same on a video lent through a link (as `/table/snap/lent`): for the app run as a service."""
        if not service.token():
            raise HTTPException(404, "not found")
        if not service.link_ok(req.url):
            raise HTTPException(400, "not a web link")
        try:
            return _sampled(req.url, req)
        except Exception as exc:
            raise HTTPException(409, f"the picture could not be drawn: {exc}")

    @r.get("/hud/templates")
    def templates() -> list[dict]:
        return looks.all()

    @r.post("/hud/templates")
    def save_template(req: Look) -> list[dict]:
        """An overlay saved by name (a club's colours and logo), to use on other videos."""
        if not req.name.strip():
            raise HTTPException(400, "empty name")
        return looks.save(req.name.strip(), req.hud.model_dump())

    @r.delete("/hud/templates/{name}")
    def delete_template(name: str) -> list[dict]:
        return looks.delete(name)

    @r.post("/jobs/{job_id}/hud/preview")
    def hud_preview(job_id: str, req: Hud, t: float = 0.0):
        from .hud import preview

        job_of(job_id)
        doc = match_of(job_id)
        d = store.dir(job_id)
        cut = sorted(d.glob("trim_*.mp4"))
        video = cut[0] if cut else store.video_path(job_id)
        return Response(preview(Path(video), d, doc, req.model_dump(), t), media_type="image/jpeg")

    return r
