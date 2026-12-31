"""Preparing a padel match: the court found by itself, the four names, the overlay seen before the analysis."""

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nitomatch.sports.padel import api, find_court, hud, hud_sample
from nitomatch.sports.padel.analyse import TennisSettings
from nitomatch.sports.padel.jobs import TennisStore
from nitomatch.sports.padel.names import pair_names
from nitomatch.sports.tennis import api as tennis_api

URL = "/api/padel"
FLOOR, WHITE = (170, 80, 30), (240, 240, 240)
NOTHING = {k: False for k in ("scoreboard", "strip", "landings", "ending", "trail", "bounces", "shots")}
# x, y, z, pan, tilt, roll, zoom, bend: behind the glass; far behind it with a zoom; close with a wide lens, askew
CAMERAS = {
    "glass": (5, -3, 2.4, 0, 0.2, 0, np.log(0.65), 0.1),
    "far": (5, -15, 6.4, 0, 0.24, 0, np.log(1.5), 0.0),
    "wide": (5, -0.3, 4.5, 0.12, 0.5, 0.06, np.log(0.6), 1.5),
}


def court(camera, size=(1280, 720)):
    """A padel court drawn as this camera sees it, and where the ends of its service lines are."""
    w, h = size
    cam = np.array([camera], float)
    img = np.full((h, w, 3), (40, 45, 40), np.uint8)
    rng = np.random.default_rng(3)
    img = np.clip(img + rng.integers(-12, 12, img.shape), 0, 255).astype(np.uint8)

    def at(points):
        return find_court.project(cam, np.asarray(points, float), w, h)[0]

    def side(a, b):
        return np.linspace(a, b, 40)

    ring = np.r_[side((0, 1, 0), (0, 20, 0)), side((0, 20, 0), (10, 20, 0)), side((10, 20, 0), (10, 1, 0))]
    ring = at(ring)
    cv2.fillPoly(img, [ring[np.isfinite(ring).all(1)].round().astype(np.int32)], FLOOR)
    for a, b in (((0, 3.05, 0), (10, 3.05, 0)), ((0, 16.95, 0), (10, 16.95, 0)), ((5, 3.05, 0), (5, 16.95, 0))):
        cv2.polylines(img, [at(side(a, b)).round().astype(np.int32)], False, WHITE, 4, cv2.LINE_AA)
    cv2.polylines(img, [at(side((0, 10, 0.92), (10, 10, 0.92))).round().astype(np.int32)], False, WHITE, 5, cv2.LINE_AA)
    return img, at(find_court.MARKS)


@pytest.mark.parametrize("name", CAMERAS)
def test_the_court_is_found_wherever_the_camera_stands(name):
    img, marks = court(CAMERAS[name])
    got = find_court.propose(img)
    assert got, "no court proposed"
    marks = np.clip(marks, 0, [img.shape[1] - 1, img.shape[0] - 1])  # one out of the picture is proposed on its edge
    assert np.linalg.norm(np.array(got["corners"]) - marks, axis=1).max() < 0.02 * img.shape[1]
    assert got["confidence"] in ("high", "medium") and 0 < got["edges"] <= 1


def test_nothing_is_proposed_without_a_court():
    assert find_court.propose(np.full((720, 1280, 3), 90, np.uint8)) is None
    floor = np.full((720, 1280, 3), FLOOR, np.uint8)
    cv2.line(floor, (0, 500), (1279, 500), WHITE, 5)
    assert find_court.propose(floor) is None


def test_a_pair_is_named_after_its_players():
    assert pair_names(["", ""], [["Ana", "Bea"], ["Cléo", ""]]) == ["Ana / Bea", "Cléo"]
    assert pair_names(["Ana / Bea", ""], []) == ["Ana / Bea", "B"]  # a match prepared before the four could be given
    given = {"corners": [[0, 0]] * 4, "players": [["Ana", "Bea"], ["", ""]]}
    assert TennisSettings.from_dict(given).players[0] == ["Ana", "Bea"]


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.delenv("NITOMATCH_SERVICE_TOKEN", raising=False)
    store = TennisStore(tmp_path / "jobs")
    app = FastAPI()
    app.include_router(api.build_router(store))
    app.store = store
    return TestClient(app)


@pytest.fixture
def filmed(tmp_path):
    img, marks = court(CAMERAS["glass"])
    path = tmp_path / "match.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for _ in range(12):
        out.write(img)
    out.release()
    return path, marks.tolist()


def test_each_element_is_drawn_only_when_asked(filmed):
    video, marks = filmed

    def draw(scene="rally", **options):
        data = hud_sample.sample(video, marks, 0.1, options, ["", ""], [["Ana", "Bea"], ["Cléo", "Dina"]], scene)
        return cv2.imdecode(np.frombuffer(data, np.uint8), 1).astype(int)

    for name in NOTHING:
        scene = "point" if name == "ending" else "rally"
        shown = np.abs(draw(scene, **{**NOTHING, name: True}) - draw(scene, **NOTHING)).max(2) > 40
        assert shown.sum() > 30, name


def test_older_overlay_options_still_draw():
    old = {"lang": "en", "accent": "#ff0000", "scoreboard": True, "corner": "BL", "trail": False}
    got = hud.options(old)
    assert got["corner"] == "BL" and got["accent"] == "#ff0000" and got["trail"] is False and got["strip"] is True


def test_the_routes_that_prepare_a_match(web, filmed):
    video, marks = filmed
    job = web.put(f"{URL}/jobs?name=m.mp4", content=video.read_bytes()).json()
    found = web.post(f"{URL}/jobs/{job['id']}/court/find", json={"start": 0.1}).json()
    assert found["looked"] == 1 and found["best"] == 0
    assert np.linalg.norm(np.array(found["seen"][0]["corners"]) - marks, axis=1).max() < 26
    asked = {"corners": marks, "t": 0.1, "players": [["Ana", "Bea"], ["", ""]], "hud": {"theme": "esport"}}
    got = web.post(f"{URL}/jobs/{job['id']}/hud/sample", json=asked)
    assert got.status_code == 200 and got.headers["content-type"] == "image/jpeg"
    assert web.post(f"{URL}/jobs/{job['id']}/hud/sample", json={**asked, "hud": {"accent": "red"}}).status_code == 422
    assert web.post(f"{URL}/jobs/{job['id']}/hud/sample", json={**asked, "corners": [[5, 5]] * 4}).status_code == 400
    assert web.post(f"{URL}/hud/sample/lent", json={**asked, "url": "https://a.test/v.mp4"}).status_code == 404
    lent = {"url": "https://a.test/v.mp4", "duration": 9}
    assert web.post(f"{URL}/court/find/lent", json=lent).status_code == 404
    saved = web.post(f"{URL}/hud/templates", json={"name": "Club", "hud": {"accent": "#112233"}}).json()
    assert [s["name"] for s in saved] == ["Club"] == [s["name"] for s in web.get(f"{URL}/hud/templates").json()]
    assert web.delete(f"{URL}/hud/templates/Club").json() == []


def test_tennis_keeps_its_own_routes_and_overlay():
    paths = {r.path for r in tennis_api.build_router(None).routes}
    assert not any("court/find" in p or "sample" in p for p in paths)
    assert "theme" not in tennis_api.Hud.model_fields and "theme" in api.Hud.model_fields
