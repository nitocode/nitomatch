"""bokc's work plugged into the volleyball analysis (bokc.py): the ball TrackNet sees, cut into pieces of path;
the variant chosen per match."""

import numpy as np

from nitomatch.sports.volleyball import ball as balls
from nitomatch.sports.volleyball import bokc, motion


def test_the_ball_tracknet_sees_is_cut_where_it_is_lost_or_the_view_changes(monkeypatch):
    rows = 40
    view = np.zeros(rows, np.int32)
    view[30:] = 1  # a cut of the video
    view[38:] = -1  # a view nobody marked
    warp = np.tile(np.eye(3), (rows, 1, 1))
    monkeypatch.setattr(motion, "views", lambda found: (view, warp, None))
    found = {"frame": np.arange(rows) * 2}  # every other picture of the video read
    seen = np.zeros((2 * rows, 3))
    seen[:, 0], seen[:, 1] = np.arange(2 * rows), 5.0
    visible = np.zeros(rows, bool)
    visible[0:10] = True  # a piece
    visible[10:12] = False  # lost two frames read: the same piece
    visible[12:20] = True
    visible[24] = True  # alone: too short to be a piece
    visible[28:35] = True  # across the cut: two pieces, the first one too short
    visible[36:40] = True  # the same piece, then on a view nobody marked
    seen[found["frame"], 2] = visible
    out = bokc.ball_of(found, {"ball": seen})
    assert isinstance(out, balls.Path) and len(out.xy) == rows
    assert (out.chain[0:20] == 0).all() and np.isnan(out.xy[10:12]).all()
    assert np.allclose(out.xy[5], [10.0, 5.0])  # on the frame read, picture 10
    assert (out.chain[20:30] == -1).all() and np.isnan(out.xy[20:30]).all()
    assert (out.chain[30:38] == 1).all() and (out.chain[38:] == -1).all()
    assert np.isnan(out.xy[38:]).all()


def test_the_version_is_chosen_per_match():
    assert bokc.chosen({"engine": "va"})
    assert not bokc.chosen({}) and not bokc.chosen(None) and not bokc.chosen({"engine": "vb"})


def _indoor_weights(models):
    (models / bokc.BALL_MODELS["indoor"]).mkdir(parents=True)
    (models / bokc.BALL_MODELS["indoor"] / "TrackNet_best.pt").write_bytes(b"")


def test_an_indoor_court_gets_the_indoor_ball_weights_once_they_are_downloaded(tmp_path, monkeypatch):
    from nitobad import config

    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    indoor, beach = {"court": {"kind": "indoor"}}, {"court": {"kind": "beach"}}
    assert bokc.ball_model(indoor) == "beach" and bokc.ball_model(beach) == "beach"
    _indoor_weights(tmp_path)
    assert bokc.ball_model(indoor) == "indoor" and bokc.ball_model({}) == "indoor"
    assert bokc.ball_model(beach) == "beach"
    assert bokc.weights("indoor")[0].parent.name == "tracknetv3-indoor-volleyball"


def test_a_ball_read_with_the_beach_weights_is_read_again_once_the_indoor_ones_are_there(tmp_path, monkeypatch):
    import json

    from nitobad import config

    models, folder = tmp_path / "models", tmp_path / "match"
    models.mkdir()
    folder.mkdir()
    monkeypatch.setattr(config, "MODELS_DIR", models)
    (folder / "info.json").write_text(json.dumps({"engine": "va", "court": {"kind": "indoor"}}))
    found = {"frame": np.arange(4), "p_frame": np.arange(4)}
    cache = {"stamp": np.array(bokc._stamp(found)), "ball": np.zeros((4, 3)), "app": np.zeros((4, 144))}
    np.savez(folder / bokc.CACHE, **cache)  # made before the weights were told apart: the beach ones
    assert bokc.load(folder, found) is not None
    _indoor_weights(models)
    assert bokc.load(folder, found) is None and bokc.wanted(folder, found)
    np.savez(folder / bokc.CACHE, model=np.array("indoor"), **cache)
    assert bokc.load(folder, found) is not None
