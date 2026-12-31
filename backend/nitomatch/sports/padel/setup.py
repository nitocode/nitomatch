"""The routes that prepare a padel analysis: the court found by itself, the overlay seen before the analysis, the
overlays saved by name. As table tennis's, with a court for a table."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from nitobad import service
from nitobad.video import read_frame

from ..table_tennis import api as shared
from ..table_tennis.looks import Looks
from ..table_tennis.table_search import step

Name = Annotated[str, Field(max_length=80)]
Players = Annotated[list[Annotated[list[Name], Field(max_length=2)]], Field(max_length=2)]  # [[a1, a2], [b1, b2]]


class Hud(shared.Hud):
    """What is drawn on the video, and how: hud.DEFAULTS says what each one is."""

    accent: shared.Colour = "#c8f03c"
    corner: shared.Corner = "TR"
    logo_pos: shared.Corner = "TL"
    kind: bool = True
    spin: bool = False
    halo: bool = True
    tags: bool = True
    energy: bool = True
    tags_pos: Literal["below", "above"] = "below"


class SampleRequest(BaseModel):
    """The overlay on the picture at `t` of a video not analysed yet, the ends of its service lines placed there."""

    corners: list[Annotated[list[float], Field(min_length=2, max_length=2)]] = Field(min_length=4, max_length=4)
    t: float = Field(0.0, ge=0)
    hud: Hud = Hud()
    names: list[Name] = Field(default=["", ""], max_length=2)
    players: Players = []
    near_at_start: Literal["", "A", "B"] = ""  # the pair on the camera's side
    scene: Literal["rally", "point"] = "rally"


class LentSample(SampleRequest):
    url: str = Field(min_length=10, max_length=4096)  # the video, lent through a link


class Look(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    hud: Hud


def _found(picture, duration: float, req: shared.TableSearch) -> dict:
    """The court looked for in one more picture of the video, to be confirmed. `picture(t)`: that of the video at `t`."""
    from .find_court import propose

    seen = [s.model_dump() for s in req.seen]
    if any(i >= len(seen) for i in req.refused):
        raise HTTPException(422, "refused: not one of those seen")
    return step(lambda t: propose(picture(t)), duration, req.start, req.looked, seen, req.refused)


def _sampled(video, req: SampleRequest) -> Response:
    from .hud_sample import sample

    picture = sample(
        video, req.corners, req.t, req.hud.model_dump(), req.names, req.players, req.scene, req.near_at_start
    )
    return Response(picture, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def add(r: APIRouter, store, job_of) -> None:
    looks = Looks(store.root / "hud_templates.json") if store else None

    @r.post("/jobs/{job_id}/court/find")
    def court_find(job_id: str, req: shared.TableSearch) -> dict:
        duration, video = job_of(job_id)["meta"]["duration_s"], store.video_path(job_id)
        return _found(lambda t: read_frame(video, t), duration, req)

    @r.post("/court/find/lent")
    def lent_court_find(req: shared.LentTableSearch) -> dict:
        return _found(lambda t: shared._lent_frame(req.url, t), req.duration, req)

    @r.post("/jobs/{job_id}/hud/sample")
    def hud_sample(job_id: str, req: SampleRequest):
        """The overlay as the video will have it, before the analysis: a made-up rally on a picture of the video."""
        job_of(job_id)
        try:
            return _sampled(store.video_path(job_id), req)
        except ValueError as exc:  # corners that make no court
            raise HTTPException(400, str(exc))

    @r.post("/hud/sample/lent")
    def lent_hud_sample(req: LentSample):
        """The same on a video lent through a link: for the app run as a service."""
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
        if not req.name.strip():
            raise HTTPException(400, "empty name")
        return looks.save(req.name.strip(), req.hud.model_dump())

    @r.delete("/hud/templates/{name}")
    def delete_template(name: str) -> list[dict]:
        return looks.delete(name)
