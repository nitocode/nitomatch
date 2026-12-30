"""Who stands at which end at the start, among people drawn with a known camera: no network."""

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from table_tennis_rally import BEHIND, SIZE, camera

from nitobad.detect import Detection, PoseDetector
from nitomatch.sports.table_tennis import api, portraits
from nitomatch.sports.table_tennis.jobs import TableTennisStore
from nitomatch.sports.table_tennis.table import FLOOR_Z, LENGTH, WIDTH

NEAR, FAR = (0.7, -0.9), (0.8, LENGTH + 0.9)
UMPIRE = (WIDTH + 1.4, LENGTH / 2)
BLANK = np.full((SIZE[1], SIZE[0], 3), 90, np.uint8)
URL = "/api/table-tennis"


def somebody(x, y, conf=0.9, k=1.0):
    """A person of 1.75 m standing there, in a picture `k` times the camera's."""
    foot, head = k * camera().project(np.array([[x, y, FLOOR_Z], [x, y, FLOOR_Z + 1.75]]))
    half = 0.2 * (foot[1] - head[1])
    kpts = np.zeros((17, 3), np.float32)
    kpts[:, :2], kpts[:, 2] = foot, 0.9
    kpts[:5, :2] = head
    return Detection(np.array([foot[0] - half, head[1], foot[0] + half, foot[1]]), np.float32(conf), kpts, foot)


def looked(people_at, start=0.0, end=600.0, refused=()):
    """`people_at(t)`: who is in the picture at `t`. -> (what is found, the times looked at)"""
    times = []

    def picture(t):
        times.append(t)
        return BLANK

    got = portraits.search(picture, lambda _: people_at(times[-1]), BEHIND, 0.0, start, end, refused)
    return got, times[1:]  # the first picture is the one of the corners


def shows(shown, d):
    x, y, w, h = shown["box"]
    head = d.kpts[0, :2]
    return x < head[0] < x + w and y < head[1] < y + h


def test_the_two_players_are_found_whoever_else_is_there():
    near, far = somebody(*NEAR), somebody(*FAR)
    got = portraits.pair([somebody(*UMPIRE), far, somebody(5.5, 9.0), near], camera())
    assert got.people[0] is near and got.people[1] is far and got.clear


@pytest.mark.parametrize("people", [[], [NEAR], [FAR, UMPIRE], [NEAR, (0.7, LENGTH + 9.0)]])
def test_nothing_is_said_without_both_players(people):
    assert portraits.pair([somebody(*p) for p in people], camera()) is None


def test_the_first_clear_picture_is_enough():
    pair = [somebody(*NEAR), somebody(*FAR)]
    got, times = looked(lambda t: pair, start=100.0)
    assert got["t"] == 102.0 and got["clear"] and times == [102.0]
    assert all(shows(p, d) and p["t"] == 102.0 for p, d in zip(got["players"], pair))


def test_two_people_at_one_end_another_picture_is_looked_at():
    """A coach beside the player: the picture is kept only when there is no better one."""
    crowd = [somebody(*NEAR), somebody(1.5, -1.0), somebody(*FAR)]
    alone = [somebody(*NEAR), somebody(*FAR)]
    got, times = looked(lambda t: alone if t == 14.0 else crowd)
    assert got["t"] == 14.0 and times == [2.0, 8.0, 14.0]
    got, times = looked(lambda t: crowd)
    assert not got["clear"] and len(times) == len(portraits.AT_S)


def test_a_picture_refused_is_not_proposed_again():
    pair = [somebody(*NEAR), somebody(*FAR)]
    assert looked(lambda t: pair, refused=[2.0])[0]["t"] == 8.0
    assert looked(lambda t: pair, refused=portraits.AT_S) == (None, [])


def test_only_the_part_to_analyse_is_looked_at():
    _, times = looked(lambda t: [], start=50.0, end=65.0)
    assert times == [52.0, 58.0, 64.0]
    assert looked(lambda t: [], start=50.0, end=51.0)[1] == [50.5]


def test_what_is_shown_is_in_the_pixels_of_the_video():
    k = 3.0
    large = cv2.resize(BLANK, None, fx=k, fy=k)
    seen = []

    def find(img):
        seen.append(img.shape[1])
        return [somebody(*NEAR), somebody(*FAR)]

    got = portraits.search(lambda t: large, find, np.array(BEHIND) * k, 0.0, 0.0, 60.0)
    assert seen == [portraits.WIDEST]
    for p, d in zip(got["players"], (somebody(*NEAR, k=k), somebody(*FAR, k=k))):
        assert shows(p, d) and p["box"][2] / p["box"][3] == pytest.approx(portraits.SHAPE, abs=0.01)


RED, BLUE = np.eye(144, dtype=np.float32)[[3, 60]]


def dressed(place, outfit, front=False):
    """Somebody in this outfit, seen from behind or from the front."""
    d = somebody(*place)
    tall = d.bbox[3] - d.bbox[1]
    d.app, d.kpts[:, 2] = outfit, 0.98
    for i, (x, y) in enumerate([(0, 0.08), (0.02, 0.06), (-0.02, 0.06), (0.05, 0.08), (-0.05, 0.08)]):
        d.kpts[i, :2] = d.foot_img[0] + (x if front else -x) * tall, d.bbox[1] + y * tall
    d.kpts[5:7, 1], d.kpts[11:13, 1] = d.bbox[1] + 0.2 * tall, d.bbox[1] + 0.5 * tall
    return d


def faced(people_at, refused=(), found_t=2.0):
    """The faces looked for after the two players were found at `found_t`. -> (the answer, the times looked at)"""
    times = []

    def picture(t):
        times.append(t)
        return BLANK

    got = portraits.faces(
        picture,
        lambda ts: (picture(t) for t in ts),
        lambda _: people_at(times[-1]),
        BEHIND,
        0.0,
        0.0,
        600.0,
        found_t,
        refused,
    )
    return got, times[2:]


def test_a_face_is_told_from_a_back_and_from_somebody_bent_over():
    front, bent = dressed(NEAR, RED, front=True), dressed(NEAR, RED, front=True)
    bent.kpts[11:13, 1] = bent.kpts[5, 1] + 5
    assert portraits.facing(front) > portraits.FACING > portraits.facing(bent)
    assert portraits.facing(dressed(NEAR, RED)) == 0


def test_each_player_is_shown_when_the_face_is_seen():
    def people(t):
        return [dressed(NEAR, RED, front=t == 21.0), dressed(FAR, BLUE, front=t in (7.0, 21.0))]

    got, times = faced(people)
    assert [p["t"] for p in got["players"]] == [21.0, 7.0] and got["t"] == 2.0
    assert times[-1] <= 23.0  # both seen: no other picture is read
    got, _ = faced(people, refused=[21.0])
    assert [p["t"] for p in got["players"]] == [2.0, 7.0]


def test_after_a_change_of_ends_nobody_is_shown_for_the_other():
    def people(t):
        near, far = (RED, BLUE) if t < 10 else (BLUE, RED)
        return [dressed(NEAR, near, front=t > 10), dressed(FAR, far, front=t > 10)]

    got, times = faced(people)
    assert [p["t"] for p in got["players"]] == [2.0, 2.0] and times[-1] < portraits.FACES_S


def test_same_outfits_nothing_is_risked():
    got, _ = faced(lambda t: [dressed(NEAR, RED, front=t > 2), dressed(FAR, RED, front=t > 2)])
    assert [p["t"] for p in got["players"]] == [2.0, 2.0]


def test_another_camera_is_not_looked_at():
    """A broadcast cuts to the coach: whoever is where the table was is nobody to us."""
    noise = np.random.default_rng(0)
    hall, coach = (cv2.resize(noise.integers(0, 255, (18, 32, 3), np.uint8), SIZE) for _ in range(2))
    darker = cv2.convertScaleAbs(hall, alpha=0.7, beta=10)
    assert portraits.alike(hall, darker) > 0.95 and portraits.alike(hall, coach) < portraits.SAME_VIEW
    people = [dressed(NEAR, RED, front=True), dressed(FAR, BLUE, front=True)]
    views = {2.0: coach, 8.0: coach, 14.0: darker}
    got = portraits.search(lambda t: views.get(t, hall), lambda _: people, BEHIND, 0.0, 0.0, 600.0)
    assert got["t"] == 14.0

    behind = [dressed(NEAR, RED), dressed(FAR, BLUE)]
    got = portraits.faces(
        lambda t: hall,
        lambda ts: (hall if t > 30 else coach for t in ts),
        lambda _, seen=iter([behind]): next(seen, people),
        *(BEHIND, 0.0, 0.0, 600.0, 2.0),
    )
    assert [p["t"] for p in got["players"]] == [31.0, 31.0]


def test_somebody_in_a_third_outfit_is_not_the_player():
    other = np.eye(144, dtype=np.float32)[100]
    mixed = 0.98 * other + 0.02 * RED  # a little closer to the first player's than to the second's
    got, _ = faced(lambda t: [dressed(NEAR, mixed if t > 2 else RED, front=t > 2), dressed(FAR, BLUE)])
    assert [p["t"] for p in got["players"]] == [2.0, 2.0]


def test_the_waiting_is_bounded(monkeypatch):
    monkeypatch.setattr(portraits, "FACES_WITHIN_S", -1.0)
    got, _ = faced(lambda t: [dressed(NEAR, RED, front=t > 2), dressed(FAR, BLUE, front=t > 2)])
    assert [p["t"] for p in got["players"]] == [2.0, 2.0]


def test_faces_of_nobody():
    assert faced(lambda t: [])[0] is None


def test_the_route(tmp_path, monkeypatch):
    monkeypatch.delenv("NITOMATCH_SERVICE_TOKEN", raising=False)
    video = tmp_path / "match.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, SIZE)
    for _ in range(40):
        out.write(BLANK)
    out.release()

    class Detector:
        def detect(self, frames, imgsz=None):
            return [[somebody(*NEAR), somebody(*FAR)] for _ in frames]

    monkeypatch.setattr(PoseDetector, "shared", classmethod(lambda cls: Detector()))
    app = FastAPI()
    app.include_router(api.build_router(TableTennisStore(tmp_path / "data")))
    web = TestClient(app)
    job = web.put(f"{URL}/jobs", params={"name": "match.mp4"}, content=video.read_bytes()).json()["id"]
    asked = {"corners": BEHIND, "corners_t": 0.5}
    got = web.post(f"{URL}/jobs/{job}/players/find", json=asked)
    assert got.status_code == 200 and got.json()["found"]["t"] == 2.0 and len(got.json()["found"]["players"]) == 2
    assert web.post(f"{URL}/jobs/{job}/players/find", json={**asked, "refused": [2.0]}).json() == {"found": None}
    seen = web.post(f"{URL}/jobs/{job}/players/find", json={**asked, "found_t": 2.0}).json()["found"]
    assert [p["t"] for p in seen["players"]] == [2.0, 2.0]
    assert web.post(f"{URL}/jobs/{job}/players/find", json={**asked, "start": 9.0}).status_code == 422
    assert web.post(f"{URL}/jobs/{job}/players/find", json={"corners": BEHIND[:3]}).status_code == 422
    assert web.post(f"{URL}/jobs/{'0' * 12}/players/find", json=asked).status_code == 404
    lent = {**asked, "url": "https://a.test/v.mp4", "duration": 4.0}
    assert web.post(f"{URL}/players/find/lent", json=lent).status_code == 404  # only for the app run as a service
