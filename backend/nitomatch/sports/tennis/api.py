"""The tennis routes (/api/tennis/...): the videos sent, their preparation (the part to analyse, the court's
corners), the analysis queue, the results (match.json), the HUD video, the corrections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import cv2
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from nitobad.video import read_frame

from .jobs import TennisStore

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
Side = Literal["A", "B"]


class Corners(BaseModel):
    corners: list[list[float]] = Field(min_length=4, max_length=4)
    t: float = 0.0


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


class Override(BaseModel):
    winner: Side | None = None
    ignore: bool = False


class StartRequest(BaseModel):
    corners: list[list[float]] = Field(min_length=4, max_length=4)
    mode: Literal["singles", "doubles"] = "singles"
    names: list[str] = Field(default=["", ""], max_length=2)
    near_at_start: Literal["", "A", "B"] = ""
    format: int = Field(default=1, ge=1, le=7)
    score_start: ScoreStart = ScoreStart()
    level: Literal["beginner", "club", "competitive", "pro"] = "club"
    hands: dict[Side, Literal["left", "right"]] = {}
    trim: list[float] | None = Field(default=None, max_length=2)
    init_time: float = 0.0
    focal: float | None = Field(default=None, gt=100, lt=20000)
    point_overrides: dict[str, Override] = {}
    hud: Hud = Hud()


class CorrectRequest(BaseModel):
    names: list[str] | None = Field(default=None, max_length=2)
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


def build_router(store: TennisStore) -> APIRouter:
    r = APIRouter(prefix="/api/tennis")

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
        return store.list()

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
        return job_of(job_id)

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
        """The corners placed by hand, put exactly on the painted lines (the lines' crossings, calibrate.py)."""
        from .calibrate import fit_lines, snap_corners

        job_of(job_id)
        img = read_frame(store.video_path(job_id), req.t)
        try:
            got = fit_lines(img, req.corners)
            if got.get("crossings", 0) >= 4 and got.get("error_px", 99) < 6:
                return {"corners": got["corners"], "how": "lines", "error_px": got["error_px"]}
        except Exception:
            pass
        got = snap_corners(img, req.corners)
        return {"corners": got["corners"], "how": "snap", "score": got["score"]}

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
            {"Content-Disposition": f'attachment; filename="nitomatch-tennis-{job_id}.json"'} if download else None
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
