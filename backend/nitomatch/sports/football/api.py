"""HTTP routes of the football application (FastAPI), served by the NitoMatch app under /api/football.

Thin on purpose: every route calls one method of `App` (app.py), which holds the logic and is tested without a
server. What the application refuses becomes an HTTP error here: 404 for what does not exist (`LookupError`),
400 for what cannot be done (`ValueError`, `RuntimeError`), with the reason in `detail`, in the language of the
interface (`Accept-Language`).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.routing import APIRoute
from starlette.background import BackgroundTask

from . import exchange
from .app import API, App
from .i18n import parse, set_lang, tr, video_lang

Json = dict[str, Any]


def missing(error: LookupError) -> str:
    """What was not found, as a sentence (a `KeyError` only carries the missing key)."""
    if isinstance(error, KeyError):
        return f"missing: {error.args[0]}" if error.args else "not found"
    return str(error) or "not found"


class FootballRoute(APIRoute):
    """Sets the language of the request, and turns the application's refusals into HTTP errors."""

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def handler(request: Request):
            # set in the task of the request: the thread that runs the route gets a copy of it
            set_lang(parse(request.headers.get("accept-language")))
            try:
                return await handle(request)
            except HTTPException:
                raise
            except FileExistsError as error:  # an import that would take the place of a match: the page asks
                raise HTTPException(409, str(error)) from None
            except LookupError as error:
                raise HTTPException(404, missing(error)) from None
            except (ValueError, RuntimeError) as error:
                raise HTTPException(400, str(error)) from None

        return handler


def build_router(app: App) -> APIRouter:
    """The routes of one football application (one data folder)."""
    router = APIRouter(prefix=API, route_class=FootballRoute, tags=["football"])

    def jpeg(data: bytes) -> Response:
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # ---- the computer, the matches ------------------------------------------------------------------------
    @router.get("/state")
    def state() -> Json:
        return app.state()

    @router.get("/formats")
    def formats() -> Json:
        """The games NitoMatch analyses: how many players a team can have on the pitch (`min` to `max`), and the
        kind and usual size of the pitch of each."""
        from .formats import table

        return table()

    @router.get("/matches")
    def matches() -> list[Json]:
        return app.matches()

    @router.post("/matches", status_code=201)
    def create(data: Json = Body(default_factory=dict)) -> Json:
        return {"id": app.create_match(data)}

    @router.get("/matches/{match}")
    def match_info(match: str) -> Json:
        return app.match_info(match)

    @router.delete("/matches/{match}")
    def delete_match(match: str) -> Json:
        """Removes a match from NitoMatch: its match file, its calibrations and what the analysis wrote. The videos
        stay where they are."""
        app.delete_match(match)
        return {"ok": True}

    @router.post("/matches/{match}/known")
    def known(match: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.save_known(match, data)

    @router.post("/matches/{match}/offset")
    def offset(match: str, data: Json = Body(default_factory=dict)) -> Json:
        """A camera lined up by hand on the first one ({camera, at_s, first_at_s}: one moment, in each video), or
        its offset forgotten (no times): see App.set_offset."""
        return app.set_offset(match, str(data.get("camera") or ""), data.get("at_s"), data.get("first_at_s"))

    @router.post("/matches/{match}/composition")
    def composition(match: str, data: Json = Body(default_factory=dict)) -> Json:
        """The teams and players of the match ({teams: [...], players: [...]}), and its game when given
        ({game: {players_per_side, referee, referee_colour}}), written in the match file."""
        return app.save_composition(match, data)

    # ---- videos -------------------------------------------------------------------------------------------
    @router.get("/videos")
    def videos() -> list[Json]:
        return app.videos()

    @router.get("/videos/check")
    def check_video(path: str = "") -> Json:
        return app.check_video(path)

    @router.get("/disk")
    def disk() -> Json:
        return app.disk()

    @router.put("/upload", status_code=201)
    async def upload(request: Request, name: str = "video.mp4") -> Json:
        """A video sent from the browser, as the raw body of the request (no form: a match is several gigabytes).
        Written under a temporary name, renamed when complete: an interrupted copy leaves nothing behind."""
        left = int(request.headers.get("content-length") or 0)
        target, part = app.upload_target(name, left)
        try:
            with part.open("wb") as out:
                async for chunk in request.stream():
                    await run_in_threadpool(out.write, chunk)
                    left -= len(chunk)
            if left > 0:
                raise ValueError(
                    tr(
                        "the upload stopped before the end: nothing was kept",
                        "envoi interrompu avant la fin : rien n'a été gardé",
                    )
                )
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)
        return app.uploaded(target)

    @router.post("/matches/{match}/video")
    def replace_video(match: str, data: Json = Body(default_factory=dict)) -> Json:
        """Another video for a camera ({camera, path}), or a new camera (camera empty). With `locate`, the
        camera's own video found on this computer: only its place changes, the results stay (a match brought
        from another computer)."""
        if data.get("locate"):
            return {"camera": exchange.relink_video(app, match, str(data.get("camera") or ""), data.get("path") or "")}
        return {"camera": app.replace_video(match, data.get("camera"), data.get("path") or "")}

    @router.post("/matches/{match}/cut", status_code=202)
    def cut(match: str, data: Json = Body(default_factory=dict)) -> Json:
        steps, clip = app.cut(match, data.get("camera"), data.get("start"), data.get("end"))
        return app.start(match, steps, "cut", clean=(clip.parent,)).to_json()

    @router.get("/matches/{match}/video/{camera}")
    def video(match: str, camera: str):
        return FileResponse(app.camera_video(match, camera))

    @router.get("/matches/{match}/source/{camera}")
    def source(match: str, camera: str):
        """A camera's original video (before any cut), to choose what to keep."""
        return FileResponse(app.camera_video(match, camera, original=True))

    @router.get("/matches/{match}/frame/{camera}")
    def frame(match: str, camera: str, t: float = 5.0):
        return jpeg(app.frame(match, camera, t))

    # ---- calibration --------------------------------------------------------------------------------------
    @router.get("/matches/{match}/calibration/{camera}")
    def calibration(match: str, camera: str) -> Json:
        return app.calibration_state(match, camera)

    @router.post("/matches/{match}/calibration/{camera}/fit")
    def calibration_fit(match: str, camera: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.calibration_preview(match, camera, data)

    @router.post("/matches/{match}/calibration/{camera}", status_code=202)
    def calibration_save(match: str, camera: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.save_calibration(match, camera, data).to_json()

    @router.post("/matches/{match}/calibration/{camera}/follows")
    def calibration_follows(match: str, camera: str, data: Json = Body(default_factory=dict)) -> Json:
        """Whether the camera follows play, turning and zooming from one place ({follows: true or false; null: the
        video tells}), written in the match file. Answers the calibration page's state."""
        return app.set_follows(match, camera, data.get("follows"))

    @router.post("/matches/{match}/calibration/{camera}/motion", status_code=202)
    def calibration_motion(match: str, camera: str, data: Json = Body(default_factory=dict)) -> Json:
        """A camera that follows play, before its marks are clicked: its players detected, its movement measured
        ({detect: false}: its movement alone, for a server without a graphics card)."""
        return app.measure_motion(match, camera, detect=data.get("detect", True) is not False).to_json()

    @router.post("/matches/{match}/calibration/{camera}/motion/local")
    def calibration_motion_local(match: str, camera: str, data: Json = Body(default_factory=dict)) -> Json:
        """The movement of a camera that follows play, measured on another machine and left on this one ({path}:
        in the data folder or a folder given with NITOMATCH_VIDEOS), taken as its own. Answers the calibration
        page's state."""
        return app.take_motion(match, camera, str(data.get("path") or ""))

    @router.post("/matches/{match}/calibration/{camera}/auto", status_code=202)
    def calibration_auto(match: str, camera: str) -> Json:
        """A camera that follows play, its movement measured: its marks and lines found on the video instead of
        clicked, then fitted (a job). The page's state has them once it is done."""
        return app.find_marks(match, camera).to_json()

    @router.get("/matches/{match}/calibration/{camera}/picture/{name}")
    def calibration_picture(match: str, camera: str, name: str):
        """A picture the calibration drew to check it (their names are in the calibration page's state)."""
        return FileResponse(app.calibration_picture(match, camera, name), headers={"Cache-Control": "no-store"})

    # ---- analysis -----------------------------------------------------------------------------------------
    @router.get("/matches/{match}/stages")
    def stages(match: str, redo: str = "", minimap: int = 0) -> list[Json]:
        return app.stages_view(match, {k for k in redo.split(",") if k}, minimap == 1)

    @router.post("/matches/{match}/analyse", status_code=202)
    def analyse(match: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.analyse(
            match, data.get("redo") or [], bool(data.get("minimap")), video_lang(data.get("video_lang"))
        ).to_json()

    @router.post("/matches/{match}/recompute", status_code=202)
    def recompute(match: str) -> Json:
        return app.start(match, app.recompute(match), "answers").to_json()

    @router.get("/matches/{match}/actions")
    def read_actions(match: str) -> Json:
        """The actions computed last, alone (the video screen reads them again after a correction)."""
        return {"events": app.actions(match)}

    @router.get("/matches/{match}/corrections")
    def corrections(match: str) -> Json:
        """The owner's corrections of the actions, with what became of each in the actions computed last."""
        return app.corrections(match)

    @router.put("/matches/{match}/corrections")
    def save_corrections(match: str, data: Json = Body(default_factory=dict)) -> Json:
        """Saves the corrections ({corrections: [{t, kind, player, ...}]}) in the match file. Nothing is computed:
        see /actions."""
        return app.save_corrections(match, data.get("corrections") or [])

    @router.post("/matches/{match}/actions", status_code=202)
    def actions(match: str) -> Json:
        """The actions and the statistics again, with the corrections and the known facts as they are now
        (seconds: the videos are not read)."""
        return app.start(match, app.actions_steps(match), "actions").to_json()

    @router.get("/matches/{match}/timings")
    def timings(match: str) -> Json:
        return app.timings(match)

    @router.get("/jobs/{job_id}")
    def job(job_id: str) -> Json:
        return app.job(job_id).to_json()

    @router.post("/jobs/{job_id}/cancel")
    def cancel(job_id: str) -> Json:
        return app.cancel(job_id).to_json()

    # ---- players: names, teams, questions -----------------------------------------------------------------
    @router.get("/matches/{match}/players")
    def players(match: str, views: int = 4) -> list[Json]:
        return app.players(match, views)

    @router.get("/matches/{match}/players/{player}/views")
    def player_views(match: str, player: str, limit: int = 24) -> list[Json]:
        """One view per piece of track of a player found: to say which ones are not him."""
        return app.player_views(match, player, limit)

    @router.post("/matches/{match}/names", status_code=202)
    def names(match: str, response: Response, data: Json = Body(default_factory=dict)) -> Json:
        """First names for the players found ({names: {id: name}}), then the results computed again (a job); with
        {recompute: false} they are only saved ({saved, pending}): computed when the owner asks (`recompute`)."""
        if data.get("recompute") is False:
            response.status_code = 200
            return app.save_names(match, data.get("names") or {}, recompute=False)
        return app.save_names(match, data.get("names") or {}).to_json()

    @router.get("/matches/{match}/people/{camera}")
    def people(match: str, camera: str, request: Request) -> Json:
        """The boxes of a camera between two moments (?from=&to=, seconds of its video) and who they are."""
        start = float(request.query_params.get("from", 0))
        return app.people(match, camera, start, float(request.query_params.get("to", start + 10)))

    @router.post("/matches/{match}/tag")
    def tag(match: str, data: Json = Body(default_factory=dict)) -> Json:
        """Who a box is ({camera, track, at, who}), saved in names.yaml; recomputed when the owner asks."""
        return app.tag_and_pending(
            match, str(data.get("camera") or ""), int(data["track"]), float(data["at"]), data.get("who")
        )

    @router.get("/matches/{match}/crop")
    def crop(match: str, camera: str, track: int, frame: int, height: int = 200):
        return jpeg(app.crop(match, camera, track, frame, height))

    @router.get("/matches/{match}/colours")
    def colours(match: str) -> list[Json]:
        return app.colour_groups(match)

    @router.post("/matches/{match}/colours")
    def save_colours(match: str, response: Response, data: Json = Body(default_factory=dict)) -> Json:
        """Which team each colour group of a camera is ({camera, groups: {group: team}}); recomputed now (202)
        unless {"recompute": false}."""
        info = app.save_colours(match, str(data.get("camera") or ""), data.get("groups") or {})
        if data.get("recompute", True) is False:
            return info
        response.status_code = 202
        return app.start(match, app.recompute(match), "answers").to_json()

    @router.get("/matches/{match}/questions")
    def questions(match: str) -> Json:
        return app.questions(match)

    @router.post("/matches/{match}/answers")
    def answers(match: str, response: Response, data: Json = Body(default_factory=dict)) -> Json:
        """Answers saved in names.yaml; recomputed now (202) unless {"recompute": false} (one question at a
        time: the owner recomputes when they stop)."""
        saved = app.answer(match, data.get("answers") or [])
        if data.get("recompute", True) is False:
            return {"saved": saved}
        response.status_code = 202
        return app.start(match, app.recompute(match), "answers").to_json()

    @router.post("/matches/{match}/answers/undo")
    def undo(match: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.undo_answer(match, data["question"], data["choice"])

    @router.post("/matches/{match}/questions/skip")
    def skip(match: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.skip_question(match, data["id"], back=bool(data.get("back")))

    # ---- results ------------------------------------------------------------------------------------------
    @router.get("/matches/{match}/positions")
    def positions(match: str) -> Json:
        return app.positions(match)

    @router.get("/matches/{match}/results")
    def results(match: str) -> Json:
        return app.results(match)

    @router.post("/matches/{match}/minimap", status_code=202)
    def minimap(match: str, data: Json = Body(default_factory=dict)) -> Json:
        duration = data.get("duration")
        return app.minimap(
            match,
            data.get("camera"),
            float(data.get("start") or 0),
            float(duration) if duration else None,
            video_lang(data.get("video_lang")),
        ).to_json()

    @router.get("/matches/{match}/files/{relative:path}")
    def file(match: str, relative: str, download: int = 0):
        path = app.file(match, relative)
        return FileResponse(path, filename=path.name if download else None)

    # ---- a match as one file, from a computer to another ---------------------------------------------------
    @router.get("/matches/{match}/bundle")
    def bundle(match: str, kind: str = "setup"):
        """The match as a bundle to download (nitomatch/exchange.py): `setup` (before the analysis), `results`
        or `analysis` (everything it wrote). Never the videos."""
        exchange.clean_exports(app)
        path = exchange.export_match(app, match, kind)
        return FileResponse(
            path,
            filename=f"nitomatch-football-{match}-{kind}.zip",
            media_type="application/zip",
            background=BackgroundTask(path.unlink, missing_ok=True),
        )

    @router.put("/import")
    async def import_bundle(request: Request, mode: str = "new") -> Json:
        """A bundle sent as the raw body of the request. `mode`: "inspect" only says what it holds (and whether
        the match is already here); "new" imports it, refused with 409 when it would take the place of a match;
        "replace" and "copy" say what to do then."""
        folder = app.root / "exports"
        folder.mkdir(parents=True, exist_ok=True)
        received = folder / f"import-{id(request)}.zip.part"
        try:
            with received.open("wb") as out:
                async for chunk in request.stream():
                    await run_in_threadpool(out.write, chunk)
            if mode == "inspect":
                return await run_in_threadpool(exchange.inspect, app, received)
            return await run_in_threadpool(exchange.import_match, app, received, mode)
        finally:
            received.unlink(missing_ok=True)

    @router.post("/import/local", status_code=202)
    def import_local(data: Json = Body(default_factory=dict)) -> Json:
        """A bundle already on this computer, imported in the background (a job): {bundle, mode, videos, match}.
        `bundle`: its path, in the data folder or a folder given with NITOMATCH_VIDEOS; `mode`: "new" (409 when
        the match is here) or "replace"; `videos` ({camera: path}, optional): each camera's video, instead of
        looked for by name in the video folders; `match` (optional): its name here, instead of the bundle's."""
        return exchange.import_in_background(
            app,
            str(data.get("bundle") or ""),
            str(data.get("mode") or "new"),
            data.get("videos"),
            str(data.get("match") or "") or None,
        ).to_json()

    # ---- report templates, the same for every match -------------------------------------------------------
    @router.get("/templates")
    def templates() -> list[Json]:
        return app.templates()

    @router.post("/templates")
    def save_template(data: Json = Body(default_factory=dict)) -> list[Json]:
        return app.save_template(data)

    @router.post("/templates/delete")
    def delete_template(data: Json = Body(default_factory=dict)) -> list[Json]:
        return app.delete_template(str(data.get("name") or ""))

    return router
