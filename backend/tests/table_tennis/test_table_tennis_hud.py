"""The overlay of the video: what each option changes, where the panels stand, the preview before the analysis and the
looks saved by name."""

import itertools

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from table_tennis_rally import BEHIND

import nitobad.hud
from nitomatch.images import write_image
from nitomatch.sports.table_tennis import api, hud, hud_sample
from nitomatch.sports.table_tennis.jobs import TableTennisStore
from nitomatch.sports.table_tennis.table import Table

NOTHING = {"scoreboard": False, "strip": False, "landings": False, "ending": False, "trail": False, "bounces": False,
           "shots": False}  # fmt: skip
URL = "/api/table-tennis"


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "match.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for _ in range(10):
        out.write(np.full((720, 1280, 3), 90, np.uint8))
    out.release()
    return path


@pytest.fixture
def draw(video):
    """The picture these options give, as an array."""

    def go(scene="rally", names=("Ana", "Bo"), **options):
        data = hud_sample.sample(video, BEHIND, 0.1, options, names, scene)
        return cv2.imdecode(np.frombuffer(data, np.uint8), 1).astype(int)

    return go


def differ(a, b):
    return (np.abs(a - b).max(2) > 40).sum()


def panels(size=(1280, 720), names=("Ana", "Bo"), **options):
    """Where the panels stand: the drawer laid out on the made-up rally."""
    w, h = size
    corners = np.array(BEHIND) * [w / 1280, h / 720]
    match = hud_sample._match(Table(corners), [w, h], names, 3, 11)
    none = np.zeros((1, 2)), np.zeros(1, bool), np.zeros((0, 3, 3)), np.array([w, h])
    tracks = dict(zip(("ball_xy", "ball_seen", "to_cur", "size"), none))
    return hud.Hud(match, tracks, options, w, h, 100.0)


def test_each_element_is_drawn_only_when_asked(draw):
    bare = draw(**NOTHING)
    for name in NOTHING:
        scene = "point" if name == "ending" else "rally"
        assert differ(draw(scene, **{**NOTHING, name: True}), draw(scene, **NOTHING)) > 150, name
    assert differ(bare, draw("point", **NOTHING)) == 0


@pytest.mark.parametrize("option", ["rally_no", "strokes", "seconds", "fastest", "games", "server", "speed", "spin"])
def test_each_detail_can_be_left_out(draw, option):
    assert differ(draw(), draw(**{option: False})) > 20


def test_the_end_of_the_point_says_what_is_asked(draw):
    full = draw("point")
    assert differ(full, draw("point", how=False)) > 100 and differ(full, draw("point", length=False)) > 100
    assert differ(full, draw("point", how=False, length=False)) > 100


def test_a_look_changes_the_picture(draw):
    base = draw()
    looks = [{"theme": "esport"}, {"theme": "minimal"}, {"panel": "#ffffff", "text": "#101820"}, {"opacity": 0.3},
             {"scale": 1.4}, {"accent": "#ff0000"}, {"colors": ["#ff0000", "#00ff00"]}, {"ball_color": "#ffffff"},
             {"lang": "en"}, {"club_name": "TT Club"}]  # fmt: skip
    for look in looks:
        assert differ(base, draw(**look)) > 60, look


def test_no_two_panels_cover_each_other():
    """Whatever the corners, the size and the shape of the picture."""
    long = ("Marie-Christine", "Jean-Baptiste")
    for size, scale in itertools.product([(1280, 720), (1280, 960), (720, 1280)], [0.6, 1.0, 1.6]):
        for a, b, c, edge in itertools.product(hud.CORNERS, hud.CORNERS, hud.CORNERS, ["top", "bottom"]):
            h = panels(
                size, long, corner=a, landings_pos=b, logo_pos=c, strip_pos=edge, scale=scale, club_name="TT Club"
            )
            assert len(h.taken) == 4
            for (x, y, w, d), (x2, y2, w2, d2) in itertools.combinations(h.taken, 2):
                apart = x + w <= x2 or x2 + w2 <= x or y + d <= y2 or y2 + d2 <= y
                assert apart, (size, scale, a, b, c, edge)


def test_a_long_end_of_point_stays_in_the_picture(draw):
    names = ("A" * 60, "Bo")
    lone = {**NOTHING, "ending": True, "scale": 1.6}
    changed = np.abs(draw("point", names, **lone) - draw("point", names, **NOTHING)).max(2) > 40
    assert changed.any() and not changed[:, :10].any() and not changed[:, -10:].any()


def test_the_names_can_be_read_on_a_light_panel():
    h = panels(panel="#ffffff", text="#101820", colors=["#ffff66", "#0b2a66"])
    from nitobad.hud import contrast

    assert contrast(h.colors[0], h.bg) < 3 <= contrast(h.words[0], h.bg)
    assert h.words[1] == h.colors[1]


def test_the_name_of_the_stroke_does_not_say_the_spin_twice():
    lob = {"kind": "topspin", "speed_kmh": 61.7, "spin": "topspin"}
    assert panels(lang="en")._label(lob) == "62 km/h · topspin"
    assert panels(lang="en", kind=True)._label(lob).lower() == "topspin · 62 km/h"
    assert panels(lang="en", speed=False, spin=False)._label(lob) == ""


def test_settings_saved_before_are_still_read():
    old = hud.options({"lang": "en", "colors": None, "corner": "BR", "summary": False})
    assert not old["strip"] and not old["landings"] and not old["ending"] and old["corner"] == "BR"
    assert old["colors"] == hud.DEFAULTS["colors"] and "summary" not in old
    assert hud.options({"summary": True}) == hud.options(None) == hud.DEFAULTS
    said = api.Hud(**{"summary": False, "trail": False}).model_dump()
    assert not said["strip"] and not said["ending"] and not said["trail"] and said["scoreboard"]


def test_the_settings_of_the_routes_are_those_of_the_drawer():
    asked = api.Hud().model_dump()
    assert asked.pop("colors") is None
    assert asked == {k: v for k, v in hud.DEFAULTS.items() if k != "colors"}
    assert hud.options(api.Hud().model_dump()) == hud.DEFAULTS


def test_a_logo_is_drawn_and_a_missing_one_is_not(draw, tmp_path, monkeypatch):
    kept = tmp_path / "logo.png"
    red = np.zeros((40, 80, 4), np.uint8)
    red[:, 40:] = (0, 0, 255, 255)
    assert write_image(kept, red)
    monkeypatch.setattr(hud, "logo_path", lambda name: kept if name == "ab12" else None)
    bare = draw(**NOTHING)
    drawn = draw(**NOTHING, logo="ab12", logo_pos="BL")
    where = (drawn[..., 2] > 200) & (drawn[..., 0] < 60)
    assert where.sum() > 300 and np.argwhere(where)[:, 0].min() > 500 and np.argwhere(where)[:, 1].max() < 400
    assert differ(bare, draw(**NOTHING, logo="cd34")) == 0


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.delenv("NITOMATCH_SERVICE_TOKEN", raising=False)
    app = FastAPI()
    app.state.store = TableTennisStore(tmp_path / "data")
    app.include_router(api.build_router(app.state.store))
    return TestClient(app)


def test_the_overlay_is_seen_before_the_analysis(web, video):
    job = web.put(f"{URL}/jobs", params={"name": "match.mp4"}, content=video.read_bytes()).json()
    asked = {"corners": BEHIND, "t": 0.1, "names": ["Ana", "Bo"], "hud": {"theme": "esport"}, "scene": "point"}
    got = web.post(f"{URL}/jobs/{job['id']}/hud/sample", json=asked)
    assert got.status_code == 200 and got.headers["content-type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(got.content, np.uint8), 1).shape == (720, 1280, 3)
    for wrong in ({"theme": "neon"}, {"scale": 9}, {"accent": "red"}, {"logo": "../x"}, {"club_name": "x" * 41}):
        assert web.post(f"{URL}/jobs/{job['id']}/hud/sample", json={**asked, "hud": wrong}).status_code == 422, wrong
    assert web.post(f"{URL}/jobs/abcdef123456/hud/sample", json=asked).status_code == 404
    assert web.post(f"{URL}/hud/sample/lent", json={**asked, "url": "https://a.test/v.mp4"}).status_code == 404


def test_a_lent_video_keeps_its_picture_when_its_link_is_signed_again(web, video, monkeypatch):
    monkeypatch.setenv("NITOMATCH_SERVICE_TOKEN", "x" * 40)
    read = []

    def frame(url, t):
        read.append(url)
        return np.full((720, 1280, 3), 90, np.uint8)

    monkeypatch.setattr("nitobad.video.read_frame", frame)
    asked = {"corners": BEHIND, "t": 0.1, "hud": {}}
    for signature in ("a", "b"):
        url = f"https://videos.test/{video.parent.name}.mp4?signature={signature}"
        assert web.post(f"{URL}/hud/sample/lent", json={**asked, "url": url}).status_code == 200
    assert len(read) == 1
    assert web.post(f"{URL}/hud/sample/lent", json={**asked, "url": "file:///c:/x.mp4"}).status_code == 400


def test_looks_are_saved_by_name(web):
    assert web.get(f"{URL}/hud/templates").json() == []
    web.post(f"{URL}/hud/templates", json={"name": "Club", "hud": {"accent": "#ff0000"}})
    web.post(f"{URL}/hud/templates", json={"name": " Avant ", "hud": {}})
    kept = web.post(f"{URL}/hud/templates", json={"name": "Club", "hud": {"accent": "#00ff00"}}).json()
    assert [look["name"] for look in kept] == ["Avant", "Club"] and kept[1]["hud"]["accent"] == "#00ff00"
    assert web.post(f"{URL}/hud/templates", json={"name": "  ", "hud": {}}).status_code == 400
    assert [look["name"] for look in web.delete(f"{URL}/hud/templates/Club").json()] == ["Avant"]
    assert web.get(f"{URL}/jobs").json() == []  # the file of the looks is not taken for a match


def test_the_video_is_drawn_again_with_another_hud(web, video, monkeypatch):
    store = web.app.state.store
    job = web.put(f"{URL}/jobs", params={"name": "match.mp4"}, content=video.read_bytes()).json()["id"]
    assert web.post(f"{URL}/jobs/{job}/render", json={"hud": {"theme": "esport"}}).status_code == 409  # not analysed
    asked = []
    monkeypatch.setattr(store, "enqueue", lambda name, settings, **how: asked.append((settings, how)) or {"id": name})
    store.update(job, status="done", settings={"names": ["Ana", "Bo"], "hud": {"lang": "en"}})
    assert web.post(f"{URL}/jobs/{job}/render", json={"hud": {"theme": "esport"}}).status_code == 200
    assert web.post(f"{URL}/jobs/{job}/render").status_code == 200
    (chosen, how), (kept, _) = asked
    assert chosen["hud"]["theme"] == "esport" and chosen["names"] == ["Ana", "Bo"] and how == {"redraw": True}
    assert kept["hud"] == {"lang": "en"}


def test_the_logo_is_looked_for_where_the_app_keeps_it():
    assert hud.logo_path is nitobad.hud.logo_path


def test_a_place_worked_out_is_drawn_as_dots_and_not_as_the_ball():
    def trail(seen):
        x = np.linspace(300, 900, 31)
        drawer = panels()
        drawer.ball, drawer.seen, drawer.guessed = np.c_[x, 0 * x + 300], np.full(31, seen), np.full(31, not seen)
        img = np.zeros((720, 1280, 3), np.uint8)
        drawer._trail(img, 30, (255, 255, 255))
        return (img.max(axis=2) > 40).any(axis=0)[500:900].mean()  # of the way, how much is drawn

    assert trail(seen=True) > 0.95
    assert 0.05 < trail(seen=False) < 0.6
