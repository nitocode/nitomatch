"""Who plays from which end at the start, among people drawn on a known court: no network."""

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nitobad import portraits as shared
from nitobad import service
from nitobad.detect import Detection, PoseDetector
from nitobad.portraits import SHOWN, framed
from nitomatch.sports.tennis import api, portraits
from nitomatch.sports.tennis.court import LENGTH, NET_Y, WIDTH, Court
from nitomatch.sports.tennis.jobs import TennisStore

SIZE = (1920, 1080)
CORNERS = [[393.1, 796.7], [1505.0, 808.4], [1229.6, 280.4], [671.7, 276.1]]
COURT = Court(CORNERS)
NEAR, FAR = (4.0, -1.5), (6.0, LENGTH + 1.0)
UMPIRE = (-1.6, NET_Y - 0.5)
BALL_KID = (-3.5, LENGTH - 2.0)
BLANK = np.full((SIZE[1], SIZE[0], 3), 90, np.uint8)
RED, BLUE = (40, 40, 200), (200, 60, 40)
URL = "/api/tennis"


def somebody(x, y, conf=0.9, tall_m=1.8, colour=None, faces=False):
    """A person standing there on the court."""
    foot = COURT.to_image(np.array([x, y], float))
    tall = tall_m * portraits.across(COURT, x, y)
    half = 0.2 * tall
    kpts = np.zeros((17, 3), np.float32)
    kpts[:, :2], kpts[:, 2] = foot, 0.9
    kpts[:5, :2] = foot - [0, 0.93 * tall]
    kpts[[5, 6], :2], kpts[[11, 12], :2] = foot - [0, 0.8 * tall], foot - [0, 0.5 * tall]
    side = 0.02 * tall if faces else -0.02 * tall  # who faces us has the left eye on the right of the picture
    kpts[1, 0] += side
    kpts[2, 0] -= side
    app = None
    if colour is not None:
        app = np.zeros(8, np.float32)
        app[colour] = 1.0
    d = Detection(np.array([foot[0] - half, foot[1] - tall, foot[0] + half, foot[1]]), np.float32(conf), kpts, foot)
    d.app = app
    return d


def finder(people_of_picture):
    """The network's place: the people of the whole picture, and in a zoom those that are whole in it."""

    def find(pictures, size):
        return [people_of_picture() if img.shape == BLANK.shape else [] for img in pictures]

    return find


def looked(people_at, start=0.0, end=600.0, refused=(), count=1):
    """`people_at(t)`: who is in the picture at `t`. -> (what is found, the times looked at)"""
    times = []

    def picture(t):
        times.append(t)
        return BLANK

    find = finder(lambda: people_at(times[-1]))
    got = portraits.search(picture, find, COURT, 0.0, start, end, refused, count)
    return got, times[1:]  # the first picture is the one of the corners


def shows(shown, d):
    x, y, w, h = shown["box"]
    head = d.kpts[0, :2]
    return x < head[0] < x + w and y < head[1] < y + h


def test_each_player_is_found_at_their_end_whoever_else_is_there():
    near, far = somebody(*NEAR), somebody(*FAR)
    got, times = looked(lambda t: [somebody(*UMPIRE), far, somebody(*BALL_KID, tall_m=1.4), near])
    assert times == [2.0] and got["clear"]
    assert [p["end"] for p in got["players"]] == [0, 1]
    assert shows(got["players"][0], near) and shows(got["players"][1], far)


@pytest.mark.parametrize("people", [[], [NEAR], [FAR, UMPIRE], [NEAR, (4.0, LENGTH + 16.0)]])
def test_nothing_is_said_without_the_players(people):
    assert looked(lambda t: [somebody(*p) for p in people])[0] is None


def test_somebody_of_a_size_nobody_has_there_is_no_player():
    spectator = somebody(6.0, LENGTH + 1.0, tall_m=4.0)  # nearer than the floor under their feet says
    assert looked(lambda t: [somebody(*NEAR), spectator])[0] is None


def test_a_picture_that_leaves_a_doubt_is_kept_for_want_of_better():
    two = [somebody(*NEAR), somebody(*FAR), somebody(3.0, LENGTH + 1.0)]
    got, times = looked(lambda t: two if t < 10 else [somebody(*NEAR), somebody(*FAR)])
    assert got["t"] == 14.0 and got["clear"]
    got, times = looked(lambda t: two)
    assert not got["clear"] and len(times) == len(shared.AT_S)


def test_a_refused_picture_is_not_shown_again():
    got, times = looked(lambda t: [somebody(*NEAR), somebody(*FAR)], start=100.0, refused=[102.0])
    assert got["t"] == 108.0 and times == [108.0]


def test_doubles_have_two_players_an_end_from_left_to_right():
    near, far = [somebody(8.0, 1.0), somebody(2.0, 4.0)], [somebody(7.0, 18.0), somebody(3.0, LENGTH)]
    got, _ = looked(lambda t: [near[0], far[0], somebody(*UMPIRE), near[1], far[1]], count=2)
    assert got["clear"] and [p["end"] for p in got["players"]] == [0, 0, 1, 1]
    for shown, d in zip(got["players"], [near[1], near[0], far[1], far[0]]):
        assert shows(shown, d)
    assert looked(lambda t: [near[0], *far], count=2)[0] is None


def test_the_same_person_seen_twice_is_one_player():
    far = somebody(*FAR)
    legs = somebody(*FAR, conf=0.5)
    legs.bbox = legs.bbox + np.array([0, 20, 0, 0])
    got, _ = looked(lambda t: [somebody(*NEAR), far, legs])
    assert got["clear"]
    assert looked(lambda t: [somebody(4.0, 1.0), somebody(7.0, 1.0), far, legs], count=2)[0] is None


def test_a_far_player_only_a_zoom_shows_is_found():
    near, far = somebody(*NEAR), somebody(*FAR)
    zooms = []

    def find(pictures, size):
        if pictures[0].shape == BLANK.shape:
            return [[near]]
        zooms.append(len(pictures))
        return [[_moved(far, box)] if _inside(far, box) else [] for box in boxes]

    # the zooms are cut from the picture: where each comes from is written in it
    ground = np.dstack(
        [np.tile(np.arange(SIZE[0]) // 8, (SIZE[1], 1)), np.tile(np.arange(SIZE[1])[:, None] // 8, (1, SIZE[0]))]
        + [np.zeros((SIZE[1], SIZE[0]), int)]
    ).astype(np.uint8)
    boxes = []

    def seen(pictures, size):
        boxes[:] = [(8 * int(p[0, 0, 0]), 8 * int(p[0, 0, 1]), p.shape[1], p.shape[0]) for p in pictures]
        return find(pictures, size)

    got = portraits.search(lambda t: ground, seen, COURT, 0.0, 0.0, 60.0)
    assert zooms and got and shows(got["players"][1], far)


def _inside(d, box):
    x, y, w, h = box
    return x + 12 < d.bbox[0] and d.bbox[2] < x + w - 12 and y + 12 < d.bbox[1] and d.bbox[3] < y + h - 12


def _moved(d, box):
    at = np.array(box[:2], float)
    kpts = d.kpts.copy()
    kpts[:, :2] -= at.astype(np.float32)
    return Detection(d.bbox - np.tile(at, 2), d.conf, kpts, d.foot_img - at)


def test_a_face_is_taken_from_a_later_picture_when_the_outfit_is_the_same():
    """After a change of ends the other one stands there: their face is not this player's."""

    def people(t):
        if t < 6:
            return [somebody(*NEAR, colour=0), somebody(*FAR, colour=1, faces=True)]
        near = 1 if t < 12 else 0  # from 6 to 12 s, they have changed ends
        return [somebody(*NEAR, colour=near, faces=True), somebody(*FAR, colour=1 - near, faces=True)]

    now = [0.0]

    def picture(t):
        now[0] = t
        return BLANK

    def pictures(times):
        for t in times:
            yield picture(t)

    got = portraits.faces(picture, pictures, finder(lambda: people(now[0])), COURT, 0.0, 60.0, 2.0)
    assert got["t"] == 2.0 and got["players"][0]["t"] == 13.0 and got["players"][1]["t"] == 2.0


def test_the_routes(tmp_path, monkeypatch):
    def detect(self, frames, imgsz=None):
        return [[somebody(*NEAR), somebody(*FAR)] if f.shape == BLANK.shape else [] for f in frames]

    monkeypatch.setattr(PoseDetector, "shared", classmethod(lambda cls: object.__new__(cls)))
    monkeypatch.setattr(PoseDetector, "detect", detect)
    video = tmp_path / "match.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, SIZE)
    for _ in range(40):
        out.write(BLANK)
    out.release()
    app = FastAPI()
    app.include_router(api.build_router(TennisStore(tmp_path / "data")))
    web = TestClient(app)
    job = web.put(f"{URL}/jobs", params={"name": "match.mp4"}, content=video.read_bytes()).json()["id"]
    asked = {"corners": CORNERS, "corners_t": 0.5}
    got = web.post(f"{URL}/jobs/{job}/players/find", json=asked)
    assert got.status_code == 200 and [p["end"] for p in got.json()["found"]["players"]] == [0, 1]
    assert web.post(f"{URL}/jobs/{job}/players/find", json={**asked, "refused": [2.0]}).json() == {"found": None}
    assert web.post(f"{URL}/jobs/{job}/players/find", json={**asked, "mode": "doubles"}).json() == {"found": None}
    seen = web.post(f"{URL}/jobs/{job}/players/find", json={**asked, "found_t": 2.0}).json()["found"]
    assert [p["t"] for p in seen["players"]] == [2.0, 2.0]
    assert web.post(f"{URL}/jobs/{job}/players/find", json={**asked, "start": 9.0}).status_code == 422
    assert web.post(f"{URL}/jobs/{job}/players/find", json={"corners": CORNERS[:3]}).status_code == 422
    assert web.post(f"{URL}/jobs/{'0' * 12}/players/find", json=asked).status_code == 404

    lent = {**asked, "url": "https://a.test/v.mp4", "duration": 4.0}
    assert web.post(f"{URL}/players/find/lent", json=lent).status_code == 404  # only for the app run as a service
    monkeypatch.setattr(service, "token", lambda: "x")
    monkeypatch.setattr(service, "link_ok", lambda url: url.startswith("https://"))
    monkeypatch.setattr(api, "read_frame", lambda url, t: BLANK)
    assert len(web.post(f"{URL}/players/find/lent", json=lent).json()["found"]["players"]) == 2
    assert web.post(f"{URL}/players/find/lent", json={**lent, "url": "file:///etc/x"}).status_code == 400


def test_somebody_beside_the_court_counts_less_the_further_they_are():
    on_line = portraits.worth(_on(WIDTH, 2.0), 0, COURT)
    outside = [portraits.worth(_on(WIDTH + m, 2.0), 0, COURT) for m in (1.0, 2.5, 9.0)]
    assert on_line == 1.0 and on_line > outside[0] > outside[1] > outside[2] == 0.0


def _on(x, y):
    d = somebody(x, y)
    d.court = np.array([x, y])
    return d


def test_in_padel_the_public_behind_the_glass_is_no_player():
    from nitomatch.sports.padel import portraits as padel
    from nitomatch.sports.padel.court import LENGTH as far_glass
    from nitomatch.sports.padel.court import Court as PadelCourt

    court = PadelCourt([[221.7, 842.3], [1725.2, 842.3], [1422.5, 432.0], [517.7, 432.0]])

    def stands(x, y):
        foot = court.to_image(np.array([x, y]))
        tall = 1.8 * padel.across(court, x, y)
        box = np.array([foot[0] - 0.2 * tall, foot[1] - tall, foot[0] + 0.2 * tall, foot[1]])
        d = Detection(box, np.float32(0.7), np.zeros((17, 3), np.float32), foot)
        d.court = np.array([x, y])
        return d

    assert padel.worth(stands(3.0, far_glass - 0.3), 1, court) == 1.0
    assert padel.worth(stands(3.0, far_glass + 1.0), 1, court) < padel.PLAYER


@pytest.mark.parametrize("shown", [SHOWN, 1.12])
@pytest.mark.parametrize("face_seen", [True, False])
def test_the_head_stays_in_a_square_cut_in_what_is_shown(shown, face_seen):
    kpts = np.zeros((17, 3), np.float32)
    if face_seen:
        kpts[:5] = [100, 114, 0.9]  # the nose, the eyes and the ears of somebody whose head starts at 100
    person = Detection(np.array([60.0, 100.0, 140.0, 300.0]), np.float32(0.9), kpts, np.array([100.0, 300.0]))
    _, y, w, h = framed(person, shown)
    assert y + (h - w) / 2 < 100
