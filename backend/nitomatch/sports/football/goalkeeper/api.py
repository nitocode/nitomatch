"""HTTP routes of the goalkeeper application (FastAPI), served by the NitoMatch app under /api/goalkeeper.

Thin, as football's: every route calls one method of `App` (app.py). What the application refuses becomes an
HTTP error through football's route class: 404 for what does not exist, 400 for what cannot be done, with the
reason in `detail`, in the language of the interface.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body
from fastapi.responses import FileResponse, Response

from ..api import FootballRoute
from ..exchange import clean_exports, safe_bundle
from .app import API, App
from .exchange import export_session, import_session
from .goal import GOALS

Json = dict[str, Any]


def build_router(app: App) -> APIRouter:
    """The routes of one goalkeeper application (one data folder)."""
    router = APIRouter(prefix=API, route_class=FootballRoute, tags=["goalkeeper"])

    def jpeg(data: bytes, keep: bool = False) -> Response:
        return Response(
            data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600" if keep else "no-store"}
        )

    # ---- the computer, the sessions -------------------------------------------------------------------------
    @router.get("/state")
    def state() -> Json:
        return app.state()

    @router.get("/goals")
    def goals() -> list[Json]:
        """The goals NitoMatch knows: their size, what is painted in front of them."""
        return [goal.to_json() for goal in GOALS.values()]

    @router.get("/sessions")
    def sessions() -> list[Json]:
        return app.sessions()

    @router.post("/sessions", status_code=201)
    def create(data: Json = Body(default_factory=dict)) -> Json:
        """A new session: {name, video, date, goalkeeper: {name, height_m}, goal: {format}}."""
        return {"id": app.create(data)}

    @router.get("/sessions/{session}")
    def session_info(session: str) -> Json:
        return app.info(session)

    @router.patch("/sessions/{session}")
    def update(session: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.update(session, data)

    @router.delete("/sessions/{session}", status_code=204)
    def delete(session: str):
        app.delete(session)

    # ---- the video (the videos themselves are football's: listed and received by its routes) ---------------
    @router.get("/sessions/{session}/video")
    def video(session: str):
        return FileResponse(app.video(session))

    @router.get("/sessions/{session}/frame")
    def frame(session: str, t: float = 0.0):
        return jpeg(app.frame(session, t))

    # ---- analysis -----------------------------------------------------------------------------------------
    @router.post("/sessions/{session}/analyse", status_code=202)
    def analyse(session: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.analyse(session, bool(data.get("redo"))).to_json()

    @router.get("/jobs/{job}")
    def job(job: str) -> Json:
        return app.job(job).to_json()

    @router.post("/jobs/{job}/cancel")
    def cancel(job: str) -> Json:
        return app.cancel(job).to_json()

    @router.get("/sessions/{session}/results")
    def results(session: str) -> Json:
        return app.results(session)

    @router.get("/sessions/{session}/tracks")
    def tracks(session: str, start: float = 0.0, end: float = 30.0) -> Json:
        return app.tracks(session, start, end)

    @router.put("/sessions/{session}/review")
    def review(session: str, data: Json = Body(default_factory=dict)) -> Json:
        """The owner's corrections and clicks on the goalkeeper ({corrections, pins}); gives the results again."""
        return app.save_review(session, data)

    @router.get("/sessions/{session}/files/{name}")
    def file(session: str, name: str):
        return FileResponse(app.file(session, name), filename=f"{session}-{name}")

    # ---- the goal, marked on a view -----------------------------------------------------------------------
    # ---- from one computer to another -----------------------------------------------------------------------
    @router.get("/sessions/{session}/bundle")
    def bundle(session: str):
        """The analysed session as a bundle to download (exchange.py): everything but its video."""
        clean_exports(app)
        path = export_session(app, session)
        return FileResponse(path, media_type="application/zip", filename=path.name)

    @router.post("/import/local", status_code=201)
    def import_local(data: Json = Body(default_factory=dict)) -> Json:
        """A bundle already on this computer made a session: {bundle, video, name, replace}. `bundle`: its
        path, in the data folder or a folder given with NITOMATCH_VIDEOS; `video` (optional): where the
        session's video is here, else looked for by name; `name` (optional): the id it takes here (409 when
        it is taken, unless `replace`)."""
        found = import_session(
            app,
            safe_bundle(app.videos, str(data.get("bundle") or "")),
            str(data["video"]) if data.get("video") else None,
            str(data["name"]) if data.get("name") else None,
            bool(data.get("replace")),
        )
        return {"id": found}

    @router.get("/sessions/{session}/replay")
    def replay(session: str, t0: float, t1: float) -> Json:
        """A moment of the video in 3D, in metres in front of the goal (replay.py): its view must be marked."""
        return app.replay(session, t0, t1)

    @router.get("/sessions/{session}/views/{view}")
    def view_state(session: str, view: int) -> Json:
        return app.view_state(session, view)

    @router.get("/sessions/{session}/views/{view}/picture")
    def picture(session: str, view: int):
        return jpeg(app.picture(session, view), keep=True)

    @router.post("/sessions/{session}/views/{view}/fit")
    def fit(session: str, view: int, data: Json = Body(default_factory=dict)) -> Json:
        return app.preview_view(session, view, data)

    @router.put("/sessions/{session}/views/{view}")
    def save_view(session: str, view: int, data: Json = Body(default_factory=dict)) -> Json:
        return app.save_view(session, view, data)

    @router.delete("/sessions/{session}/views/{view}")
    def clear_view(session: str, view: int) -> Json:
        return app.clear_view(session, view)

    return router
