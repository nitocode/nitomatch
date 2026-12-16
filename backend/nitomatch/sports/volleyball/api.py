"""HTTP routes of the volleyball application (FastAPI), served by the NitoMatch app under /api/volleyball.

Thin on purpose: every route calls one method of `App` (app.py), which holds the logic and is tested without a
server. What the application refuses becomes an HTTP error here, with the reason in `detail`, in the language
of the interface (`Accept-Language`): 404 for what does not exist (`LookupError`), 400 for what cannot be done
as asked (`ValueError`), 409 for what cannot be done now (`RuntimeError`: something else is running, the match
is not analysed yet; `FileExistsError`: an import that would take the place of a match).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.routing import APIRoute

from .app import API, App
from .bundle import clean_exports, export_match, import_match
from .i18n import parse, set_lang, tr

Json = dict[str, Any]


def missing(error: LookupError) -> str:
    """What was not found, as a sentence (a `KeyError` only carries the missing key)."""
    if isinstance(error, KeyError):
        return f"missing: {error.args[0]}" if error.args else "not found"
    return str(error) or "not found"


class VolleyballRoute(APIRoute):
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
            except LookupError as error:
                raise HTTPException(404, missing(error)) from None
            except ValueError as error:
                raise HTTPException(400, str(error)) from None
            except (RuntimeError, FileExistsError) as error:
                raise HTTPException(409, str(error)) from None

        return handler


def build_router(app: App) -> APIRouter:
    """The routes of one volleyball application (one data folder)."""
    router = APIRouter(prefix=API, route_class=VolleyballRoute, tags=["volleyball"])

    def jpeg(data: bytes) -> Response:
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # ---- the computer, the videos -------------------------------------------------------------------------------
    @router.get("/state")
    def state() -> Json:
        return app.state()

    @router.get("/videos")
    def videos() -> list[Json]:
        return app.library.videos()

    @router.get("/disk")
    def disk() -> Json:
        return app.library.disk()

    @router.put("/upload", status_code=201)
    async def upload(request: Request, name: str = "video.mp4") -> Json:
        """A video sent from the browser, as the raw body of the request (no form: a match is several gigabytes).
        Written under a temporary name, renamed when complete: an interrupted copy leaves nothing behind."""
        left = int(request.headers.get("content-length") or 0)
        target, part = app.library.upload_target(name, left)
        try:
            with part.open("wb") as out:
                async for chunk in request.stream():
                    await run_in_threadpool(out.write, chunk)
                    left -= len(chunk)
            if left > 0:
                raise ValueError(tr("upload_stopped"))
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)
        return app.library.uploaded(target)

    # ---- the matches ----------------------------------------------------------------------------------------------
    @router.get("/matches")
    def matches() -> list[Json]:
        return app.matches()

    @router.post("/matches", status_code=201)
    def create(data: Json = Body(default_factory=dict)) -> Json:
        """A new match: {name, video (path), date, level, court: {kind, net}, teams: {A: {name, color}, B}}."""
        return {"id": app.create(data)}

    @router.get("/matches/{match}")
    def match_info(match: str) -> Json:
        return app.info(match)

    @router.patch("/matches/{match}")
    def update(match: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.update(match, data)

    @router.delete("/matches/{match}", status_code=204)
    def delete(match: str):
        """Removes a match from NitoMatch; its video stays where it is."""
        app.delete(match)

    @router.get("/matches/{match}/video")
    def video(match: str):
        return FileResponse(app.video(match))  # answers `Range` requests: the player seeks in it

    @router.get("/matches/{match}/frame")
    def frame(match: str, t: float = 0.0):
        return jpeg(app.frame(match, t))

    # ---- the match's HUD, the HUDs saved by name ------------------------------------------------------------------------------------
    @router.get("/matches/{match}/hud")
    def hud(match: str) -> Json:
        return app.hud(match)

    @router.put("/matches/{match}/hud")
    def save_hud(match: str, data: Json = Body(...)) -> Json:
        return app.save_hud(match, data)

    @router.get("/hud/templates")
    def templates() -> list:
        return app.templates()

    @router.post("/hud/templates")
    def save_template(data: Json = Body(...)) -> list:
        return app.save_template(data)

    @router.delete("/hud/templates/{name}")
    def delete_template(name: str) -> list:
        return app.delete_template(name)

    # ---- the line-up (optional) -----------------------------------------------------------------------------------
    @router.get("/matches/{match}/lineup")
    def lineup(match: str, t: float = 0.0) -> Json:
        return app.lineup(match, t)

    @router.put("/matches/{match}/lineup")
    def save_lineup(match: str, data: Json = Body(...)) -> Json:
        return app.save_lineup(match, data)

    @router.delete("/matches/{match}/lineup")
    def clear_lineup(match: str) -> Json:
        return app.clear_lineup(match)

    # ---- analysis -------------------------------------------------------------------------------------------------
    @router.post("/matches/{match}/analyse", status_code=202)
    def analyse(match: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.analyse(match, bool(data.get("redo"))).to_json()

    @router.get("/jobs/{job}")
    def job(job: str) -> Json:
        return app.job(job).to_json()

    @router.post("/jobs/{job}/cancel")
    def cancel(job: str) -> Json:
        return app.cancel(job).to_json()

    @router.get("/matches/{match}/results")
    def results(match: str) -> Json:
        return app.results(match)

    @router.put("/matches/{match}/review")
    def review(match: str, data: Json = Body(default_factory=dict)) -> Json:
        """The owner's corrections ({corrections: [...]}, the whole list); gives the match and its results again."""
        return app.save_review(match, data)

    @router.get("/matches/{match}/tracks")
    def tracks(match: str, start: float = 0.0, end: float = 30.0) -> Json:
        return app.tracks(match, start, end)

    @router.get("/matches/{match}/replay")
    def replay(match: str, rally: int) -> Json:
        return app.replay(match, rally)

    # ---- the court, marked on a view --------------------------------------------------------------------------------
    @router.get("/matches/{match}/views/{view}")
    def view_state(match: str, view: int) -> Json:
        return app.view_state(match, view)

    @router.get("/matches/{match}/views/{view}/picture")
    def picture(match: str, view: int, enhanced: bool = False):
        return jpeg(app.picture(match, view, enhanced))

    @router.post("/matches/{match}/views/{view}/fit")
    def fit(match: str, view: int, data: Json = Body(default_factory=dict)) -> Json:
        return app.preview_view(match, view, data)

    @router.put("/matches/{match}/views/{view}")
    def save_view(match: str, view: int, data: Json = Body(default_factory=dict)) -> Json:
        return app.save_view(match, view, data)

    @router.delete("/matches/{match}/views/{view}")
    def clear_view(match: str, view: int) -> Json:
        return app.clear_view(match, view)

    # ---- the videos made of a match, its files ------------------------------------------------------------------------
    @router.post("/matches/{match}/render", status_code=202)
    def render(match: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.render(match, data).to_json()

    @router.post("/matches/{match}/render/preview")
    def preview_render(match: str, data: Json = Body(default_factory=dict)):
        """A picture of the video with what a video made with these options draws on it (JPEG)."""
        return jpeg(app.preview_render(match, data))

    @router.get("/matches/{match}/renders")
    def renders(match: str) -> list[Json]:
        return app.renders(match)

    @router.delete("/matches/{match}/renders/{name}", status_code=204)
    def delete_render(match: str, name: str):
        app.delete_render(match, name)

    @router.get("/matches/{match}/files/{name}")
    def file(match: str, name: str, download: bool = False):
        path = app.file(match, name)
        keep = path.suffix.lower() == ".json" or download  # the results are downloaded; a video is played
        return FileResponse(path, filename=f"{match}-{path.name}" if keep else None)

    # ---- from one computer to another -----------------------------------------------------------------------------------
    @router.get("/matches/{match}/bundle")
    def bundle(match: str):
        """The match as a bundle to download (bundle.py): everything but its video."""
        clean_exports(app)
        path = export_match(app, match)
        return FileResponse(path, media_type="application/zip", filename=path.name)

    @router.post("/import/local", status_code=201)
    def import_local(data: Json = Body(default_factory=dict)) -> Json:
        """A bundle already on this computer made a match: {bundle, video, name, replace}. `bundle`: its path,
        in the data folder or a folder given with NITOMATCH_VIDEOS; `video` (optional): where the match's video
        is here, else looked for by name; `name` (optional): the id it takes here (409 when it is taken, unless
        `replace`)."""
        found = import_match(
            app,
            app.library.safe_bundle(str(data.get("bundle") or "")),
            str(data["video"]) if data.get("video") else None,
            str(data["name"]) if data.get("name") else None,
            bool(data.get("replace")),
        )
        return {"id": found}

    return router
