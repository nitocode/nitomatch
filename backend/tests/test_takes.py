"""Edited videos: finding the takes, and the padded timeline the analysis runs on."""

from types import SimpleNamespace

import numpy as np

from nitobad.takes import ON_AIR_SIM, PAD_S, Takes, _structure, find_takes

FPS = 25.0


def person(x, y=400.0, court=(3.0, 3.0)):
    return SimpleNamespace(bbox=np.array([x, y, x + 60.0, y + 150.0]), court=np.array(court))


def players(shift=0.0):
    return [
        person(300 + shift),
        person(500 + shift),
        person(700 + shift, 200.0, (3.0, 10.0)),
        person(900 + shift, 200.0, (4.0, 11.0)),
    ]


def test_a_video_that_was_not_edited_is_one_take():
    n = 200
    takes = find_takes(np.full(n, 0.99), np.full(n, 0.3), [players() for _ in range(n)], FPS)
    assert not takes.edited and takes.cuts == [] and takes.on_air.all()
    assert takes.n_padded == n and (takes.index == np.arange(n)).all()


def test_another_camera_ends_a_take():
    n = 300
    sim = np.full(n, 0.99)
    sim[100:160] = 0.3  # a replay
    sim[200:202] = 0.2  # a flash: two odd frames are still the main camera
    takes = find_takes(sim, np.full(n, 0.3), [players() for _ in range(n)], FPS)
    assert takes.edited and takes.cuts == [160]
    assert not takes.on_air[100:160].any() and takes.on_air[:100].all() and takes.on_air[160:].all()


def _court_view(shift=0):
    """A grey picture with the lines of a court, at the size the scan compares pictures."""
    img = np.full((90, 160), 90.0, np.float32)
    for x in (30, 80, 130):
        img[20:80, x + shift : x + shift + 2] = 230.0
    for y in (20, 50, 78):
        img[y + shift // 2 : y + shift // 2 + 2, 30:132] = 230.0
    return img


def test_somebody_in_front_of_the_camera_is_still_the_same_view():
    ref = _structure(_court_view())
    passer_by = _court_view()
    passer_by[30:90, 5:45] = 25.0  # hides a sixth of the picture, darker than anything in it
    assert float(ref @ _structure(passer_by)) > ON_AIR_SIM + 0.1
    brighter = _court_view() * 1.3 + 20  # the light changes: the lines stay where they are
    assert float(ref @ _structure(brighter)) > 0.95
    other_camera = _court_view(shift=14)  # the same court seen from elsewhere: its lines moved
    assert float(ref @ _structure(other_camera)) < ON_AIR_SIM - 0.1


def test_a_jump_cut_needs_the_picture_and_the_players_to_jump():
    n = 200
    sim, diff = np.full(n, 0.99), np.full(n, 0.3)
    dets = [players() if f < 120 else players(shift=200.0) for f in range(n)]
    diff[120] = 3.0
    assert find_takes(sim, diff, dets, FPS).cuts == [120]
    # the picture changes but everybody stays on his box (a bumped camera): no cut
    assert find_takes(sim, diff, [players() for _ in range(n)], FPS).cuts == []
    # players apart from one frame to the next without the picture changing (a bad detection): no cut
    assert find_takes(sim, np.full(n, 0.3), dets, FPS).cuts == []


def test_padded_timeline_and_back():
    n = 100
    on_air = np.ones(n, bool)
    on_air[40:50] = False
    takes = Takes(on_air=on_air, cuts=[50, 80], fps=FPS)
    pad = int(round(PAD_S * FPS))
    assert takes.n_padded == n + 2 * pad
    assert takes.padded(49) == 49 and takes.padded(50) == 50 + pad and takes.padded(80) == 80 + 2 * pad
    # a frame of a pause belongs to the end of the take before it
    assert takes.frame(50 + pad - 1) == 49 and takes.frame(50 + pad) == 50 and takes.frame(10) == 10
    dets = takes.pad_dets([[f] for f in range(n)])
    assert dets[30] == [30] and dets[45] == [] and dets[60] == [] and dets[50 + pad] == [50]
    raw = np.ones((n, 3))
    shuttle = takes.pad_shuttle(raw)
    assert shuttle.shape == (n + 2 * pad, 3) and shuttle[:40].all() and not shuttle[40 : 50 + pad].any()
    assert takes.pad_frames({45: ["hidden"], 60: ["seen"]}) == {60 + pad: ["seen"]}
    assert takes.to_json() == {"cuts": [2.0, 3.2], "off_air": [[1.6, 2.0]]}


def test_unpad_brings_frames_back_to_the_video():
    n = 60
    takes = Takes(on_air=np.ones(n, bool), cuts=[30], fps=FPS)
    pad = takes.pad
    m = takes.n_padded
    player = SimpleNamespace(
        pos=np.arange(m, dtype=float)[:, None].repeat(2, 1),
        observed=np.ones(m, bool),
        bbox=None,
        kpts=None,
        foot_img=None,
        view=None,
        view_img=None,
        motion=None,
        height_px=None,
        speed=None,
        dist_cum=None,
        energy=None,
    )
    hit = SimpleNamespace(frame=35 + pad)
    rally = SimpleNamespace(start=31 + pad, end=45 + pad, landing_frame=-1, hits=[hit])
    analysis = SimpleNamespace(
        players=[player],
        n_frames=m,
        init_frame=5,
        formations=None,
        shuttle_xy=np.zeros((m, 2)),
        timeline={"score": np.zeros((m, 2)), "hits": [hit]},
        rallies=[rally],
    )
    flight = SimpleNamespace(f0=35 + pad, f1=40 + pad, landing_frame=44.0 + pad)
    ev = SimpleNamespace(
        n=m,
        xy=np.zeros((m, 2)),
        vis=np.zeros(m, bool),
        raw=np.zeros((m, 3)),
        flights={35 + pad: flight},
        _feat={35 + pad: {"dt": 0.4}},
        _opts={},
        _contacts={},
    )
    takes.unpad(analysis, ev)
    assert analysis.n_frames == n and len(player.pos) == n and player.pos[30, 0] == 30 + pad
    assert (rally.start, rally.end, hit.frame) == (31, 45, 35)
    assert analysis.timeline["score"].shape == (n, 2) and analysis.shuttle_xy.shape == (n, 2)
    assert ev.n == n and list(ev.flights) == [35] and (flight.f0, flight.f1, flight.landing_frame) == (35, 40, 44.0)
    assert ev._feat == {35: {"dt": 0.4}}


def test_a_view_suddenly_elsewhere_is_a_cut_though_the_players_did_not_move():
    """The phone was moved between two shots: the picture is put back on one view (steady.py), the
    players stand where they stood, and only the movement of the camera tells the cut."""
    n = 200
    diff = np.full(n, 0.4)
    diff[80] = 4.0
    dets = [players() for _ in range(n)]
    assert not find_takes(np.full(n, 0.9), diff, dets, FPS).edited
    assert find_takes(np.full(n, 0.9), diff, dets, FPS, jumps=[80]).cuts == [80]
    # a blow to the camera, taken off the picture: nothing else changes, no cut
    assert not find_takes(np.full(n, 0.9), np.full(n, 0.4), dets, FPS, jumps=[80]).edited
