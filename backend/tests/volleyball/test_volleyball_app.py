"""The volleyball application without a server and without its engine (a fake one stands for analyse.py): a match
made on a tiny video, read, its court marked, its rallies corrected, a video made of it, carried to another
computer."""

import json
import sys
import time

import pytest
import volleyball_fake as fake

from nitomatch.sports.volleyball import bundle, cli, i18n, jobs
from nitomatch.sports.volleyball import app as app_module

cv2 = pytest.importorskip("cv2")


def test_a_match_from_new_to_analysed(tmp_path, monkeypatch):
    app, engine = fake.project(tmp_path, monkeypatch)
    match = app.create({"name": "Finale régionale", "video": "videos/a.avi"})
    assert match == "finale-regionale"
    assert app.create({"name": "Finale régionale", "video": "videos/a.avi"}) == "finale-regionale-2"
    info = app.info(match)
    assert (info["status"], info["level"], info["court"]) == ("new", None, {"kind": "indoor", "net": "men"})
    assert info["teams"] == {"A": {"name": "Team A", "color": "#f2b705"}, "B": {"name": "Team B", "color": "#1f6feb"}}
    assert info["video"] == {
        "name": "a.avi",
        "path": (tmp_path / "volleyball" / "videos" / "a.avi").resolve().as_posix(),
        "url": "/api/volleyball/matches/finale-regionale/video",
    }
    # before the video is read: what the file says, and one view, its first picture
    assert (info["fps"], info["size"], info["duration_s"]) == (30.0, [320, 180], 5.0)
    assert info["views"] == [
        {"id": 0, "at_s": 0.0, "seconds": None, "share": None, "marked": False, "rms_px": None, "quality": None}
    ]
    assert (info["job"], info["players"], info["corrections"]) == (None, {}, [])
    with pytest.raises(LookupError):
        app.results(match)
    with pytest.raises(ValueError):
        app.create({"name": "x", "video": "videos/none.mp4"})
    with pytest.raises(ValueError):
        app.create({"name": "x", "video": "../outside.mp4"})
    with pytest.raises(LookupError):
        app.info("nobody")

    # the analysis: the video is read, and no result while the court is not marked
    assert [step.kind for step in app.steps(match)] == ["detect", "results"]
    job = fake.wait(app.analyse(match))
    assert (job.kind, job.state, job.error) == ("analysis", "done", None)
    assert [(s["kind"], s["state"], s["progress"]) for s in job.to_json()["steps"]] == [
        ("detect", "done", 1.0),
        ("results", "done", 1.0),
    ]
    assert any("not marked" in line for line in job.log) and "  frame 75 (2.5 s)" in job.log
    info = app.info(match)
    assert info["status"] == "detected" and [v["id"] for v in info["views"]] == [0, 1]
    assert info["views"][0]["seconds"] == 4.0 and not app.computing()

    # the court marked: the results follow at once
    state = app.save_view(match, 0, fake.clicks())
    assert state["fit"]["quality"] == "good" and state["clicks"]["points"]["corner_a_left"] == [40.0, 150.0]
    info = app.info(match)
    assert info["status"] == "analysed"
    assert info["views"][0] | {"marked": True, "rms_px": 2.5, "quality": "good"} == info["views"][0]
    assert not info["views"][1]["marked"]
    assert app.results(match)["match"]["score"]["points"] == {"A": 2, "B": 1}
    listed = {card["id"]: card for card in app.matches()}
    assert listed[match]["summary"] == {
        "score": {"A": 2, "B": 1},
        "sets": [{"A": 2, "B": 1}],
        "rallies": 3,
        "longest_rally_s": 6.5,
    }
    assert (listed[match]["status"], listed[match]["video"], listed[match]["job"]) == ("analysed", "a.avi", None)
    assert listed["finale-regionale-2"]["summary"] is None

    # read once: taken up, the analysis only makes the results again; asked again, it reads the video again
    assert [step.kind for step in app.steps(match)] == ["results"]
    assert [step.kind for step in app.steps(match, redo=True)] == ["detect", "results"]
    engine.calls.clear()
    assert fake.wait(app.analyse(match)).state == "done" and engine.calls == ["build"]

    # removed: its folder goes, its video stays
    app.delete(match)
    assert match not in {card["id"] for card in app.matches()}
    assert (tmp_path / "volleyball" / "videos" / "a.avi").is_file()


def test_a_match_keeps_the_version_it_was_made_with(tmp_path, monkeypatch):
    app, _ = fake.project(tmp_path, monkeypatch)
    ours = app.create({"name": "Nous", "video": "videos/a.avi"})
    his = app.create({"name": "Lui", "video": "videos/a.avi", "engine": "va"})
    assert (app.info(ours)["engine"], app.info(his)["engine"]) == ("vb", "va")
    assert {card["id"]: card["engine"] for card in app.matches()} == {ours: "vb", his: "va"}
    # what is said of a match afterwards never changes its version
    app.update(his, {"name": "Toujours lui", "engine": "vb"})
    assert app.info(his)["engine"] == "va"
    with pytest.raises(ValueError):
        app.create({"name": "x", "video": "videos/a.avi", "engine": "bokc"})
    # a match file written before the versions is ours
    info = json.loads((app.folder(ours) / "info.json").read_text(encoding="utf-8"))
    info.pop("engine")
    (app.folder(ours) / "info.json").write_text(json.dumps(info), encoding="utf-8")
    assert app.info(ours)["engine"] == "vb"


def test_the_court_is_marked_before_and_after_the_video_is_read(tmp_path, monkeypatch):
    app, engine = fake.project(tmp_path, monkeypatch)
    match = app.create({"name": "Essai", "video": "videos/a.avi", "court": {"net": "women"}})
    folder = app.folder(match)

    # before: view 0 only, on the first picture of the video
    state = app.view_state(match, 0)
    assert state["size"] == [320, 180] and state["court"]["net_height"] == 2.24
    assert (state["clicks"], state["fit"], state["outline"]) == ({"points": {}, "lines": {}}, None, None)
    assert state["picture"] == "/api/volleyball/matches/essai/views/0/picture"
    assert state["picture_enhanced"] == state["picture"] + "?enhanced=1"
    assert {mark["name"] for mark in state["marks"]} == set(fake.FLOOR)
    assert app.picture(match, 0) == fake.JPEG and app.picture(match, 0, enhanced=True) == fake.JPEG + b"+"
    assert app.picture(match, 0) == fake.JPEG and engine.calls.count("picture 0 plain") == 1  # kept in memory
    with pytest.raises(LookupError):
        app.view_state(match, 1)

    # a preview saves nothing and says why the clicks do not place a camera yet
    preview = app.preview_view(match, 0, fake.clicks(points=3))
    assert preview == {"fit": None, "outline": None, "error": "click at least 4 marks on the floor"}
    assert app.preview_view(match, 0, {"points": {"corner_a_left": "here"}})["error"]
    assert app.preview_view(match, 0, fake.clicks())["error"] is None
    assert not (folder / "views").exists()
    with pytest.raises(ValueError):
        app.save_view(match, 0, fake.clicks(points=3))
    with pytest.raises(LookupError):
        app.preview_view(match, 4, fake.clicks())

    # saved before the video is read: kept as sent, with the camera it gives; no result to make yet
    engine.calls.clear()
    app.save_view(match, 0, fake.clicks())
    saved = json.loads((folder / "views" / "0.json").read_text(encoding="utf-8"))
    assert saved["points"] == {k: [float(x), float(y)] for k, (x, y) in fake.clicks()["points"].items()}
    assert saved["lines"] == {"net_tape": [[60.0, 100.0], [260.0, 100.0]]}
    assert saved["fit"]["rms_px"] == 2.5 and saved["outline"]
    assert engine.calls == ["fit"] and app.info(match)["status"] == "new" and app.info(match)["views"][0]["marked"]

    # once the video is read the clicks are used, and the other views can be marked
    assert fake.wait(app.analyse(match)).state == "done"
    assert app.info(match)["status"] == "analysed"
    app.save_view(match, 1, fake.clicks())
    assert [view["id"] for view in app.results(match)["match"]["views"]] == [0, 1]

    # another court: the same clicks placed again on it (those that cannot keep no camera), the results made again
    engine.calls.clear()
    info = app.update(match, {"court": {"kind": "beach", "net": 2.3}})
    assert info["court"] == {"kind": "beach", "net": 2.3} and engine.calls.count("build") == 1
    assert [(view["marked"], view["rms_px"]) for view in info["views"]] == [(True, None), (True, None)]
    assert app.view_state(match, 0)["clicks"]["points"] and app.view_state(match, 0)["fit"] is None

    # a view unmarked; the last one gone, the results go too
    app.clear_view(match, 1)
    assert app.info(match)["status"] == "analysed"
    state = app.clear_view(match, 0)
    assert state["clicks"] == {"points": {}, "lines": {}} and app.info(match)["status"] == "detected"


def test_what_the_owner_says_and_corrects(tmp_path, monkeypatch):
    app, engine = fake.project(tmp_path, monkeypatch)
    match = app.create(
        {
            "name": "Essai",
            "video": "videos/a.avi",
            "date": "2026-11-28",
            "level": "club",
            "court": {"kind": "indoor", "net": "mixed"},
            "teams": {"A": {"name": "Levallois", "color": "#AA0000"}, "B": {"name": ""}},
        }
    )
    info = app.info(match)
    assert (info["date"], info["level"], info["court"]["net"]) == ("2026-11-28", "club", "mixed")
    assert info["teams"] == {
        "A": {"name": "Levallois", "color": "#aa0000"},
        "B": {"name": "Team B", "color": "#1f6feb"},
    }
    for wrong in (
        {"name": " "},
        {"date": "tomorrow"},
        {"level": "world"},
        {"court": {"kind": "grass"}},
        {"court": {"net": 4.2}},
        {"teams": {"A": {"color": "red"}}},
        {"players": {"C1": {"name": "x"}}},
    ):
        with pytest.raises(ValueError):
            app.update(match, wrong)
    assert app.info(match) == info

    app.save_view(match, 0, fake.clicks())
    assert fake.wait(app.analyse(match)).state == "done"

    # names, level, teams: told again on what was found (no rally looked for again)
    engine.calls.clear()
    info = app.update(
        match, {"name": "Autre nom", "players": {"A1": {"name": "Léa", "number": "7"}, "B2": {"name": "Zoé"}}}
    )
    assert info["id"] == match and info["name"] == "Autre nom" and engine.calls == ["rescore"]
    assert info["players"] == {"A1": {"name": "Léa", "number": 7}, "B2": {"name": "Zoé", "number": None}}
    assert app.results(match)["players"][0]["name"] == "Léa"
    # the players are sent whole: one left out is forgotten
    assert app.update(match, {"players": {"A1": {"name": "Léa", "number": None}}})["players"] == {
        "A1": {"name": "Léa", "number": None}
    }
    engine.calls.clear()
    assert app.update(match, {"name": "Autre nom"})["name"] == "Autre nom" and engine.calls == []  # nothing changed

    # corrections: the whole list each time, kept as sent, what is not one left out
    engine.calls.clear()
    sent = [
        {"t": 10.0, "set": {"winner": "A", "reason": "ace"}},
        {"t": 30.0, "add": {"end": 36.0, "winner": "B"}},
        {"touch": 11.25, "set": {"kind": "attack", "player": "A1"}},
        {"t": "soon", "set": {}},
        "nothing",
    ]
    answer = app.save_review(match, {"corrections": sent})
    assert engine.calls == ["rescore"]
    assert answer["match"]["corrections"] == sent[:3] == app.corrections(match)
    assert answer["results"]["match"]["score"]["points"] == {"A": 3, "B": 0}
    assert app.save_review(match, {"corrections": []})["results"]["match"]["score"]["points"] == {"A": 2, "B": 1}
    with pytest.raises(ValueError):
        app.save_review(match, {})

    # before any result: saved all the same, and no results to give
    other = app.create({"name": "Plus tard", "video": "videos/a.avi"})
    answer = app.save_review(other, {"corrections": sent[:1]})
    assert answer["results"] is None and answer["match"]["corrections"] == sent[:1]


def test_one_job_at_a_time_whatever_the_sport(tmp_path, monkeypatch):
    app, engine = fake.project(tmp_path, monkeypatch)
    fake.write_video(tmp_path / "volleyball" / "videos" / "slow.avi", frames=30)
    match = app.create({"name": "Long", "video": "videos/slow.avi"})
    other = app.create({"name": "Autre", "video": "videos/a.avi"})

    app.busy = lambda: True  # another sport is analysing
    with pytest.raises(RuntimeError):
        app.analyse(match)
    app.busy = lambda: False

    job = app.analyse(match)
    assert app.computing() and app.running(match) is job
    assert app.info(match)["job"]["id"] == job.id and app.state()["jobs"][0]["id"] == job.id
    assert {card["id"]: card["job"] for card in app.matches()} == {match: job.id, other: None}
    with pytest.raises(RuntimeError):
        app.analyse(other)
    with pytest.raises(RuntimeError):
        app.delete(match)
    until = time.time() + 30
    while (job.process is None or len(job.log) < 2) and time.time() < until:
        time.sleep(0.02)
    assert app.cancel(job.id) is job
    assert fake.wait(job).state == "cancelled" and job.steps[0].state == "cancelled"
    # stopped: nothing half written is left, the match is as it was
    assert not list(app.folder(match).glob("detections*")) and app.info(match)["status"] == "new"
    assert not app.computing() and app.state() == {"gpu": None, "ffmpeg": app.state()["ffmpeg"], "jobs": []}
    with pytest.raises(LookupError):
        app.job("nobody")
    app.delete(match)

    # a results step that fails says why; the server keeps going
    def broken(folder, say=print):
        raise ValueError("no ball in this video")

    monkeypatch.setattr(engine, "build", broken)
    job = fake.wait(app.analyse(other))
    assert (job.state, job.error) == ("failed", "no ball in this video")
    assert [step.state for step in job.steps] == ["done", "failed"] and job.log[-1] == "!! no ball in this video"


def test_videos_made_of_a_match(tmp_path, monkeypatch):
    app, engine = fake.project(tmp_path, monkeypatch)
    match = app.create({"name": "Essai", "video": "videos/a.avi"})
    with pytest.raises(RuntimeError):
        app.render(match, {})  # not analysed yet
    app.save_view(match, 0, fake.clicks())
    assert fake.wait(app.analyse(match)).state == "done"
    with pytest.raises(ValueError):
        app.render(match, {"scope": "everything"})
    with pytest.raises(ValueError):
        app.render(match, {"highlights_max": 0})
    for wrong in (
        {"scale": 3.0},
        {"opacity": 0.0},
        {"opacity": "half"},
        {"plan_pos": "middle"},
        {"theme": "neon"},
        {"accent": "red"},
        {"team_colors": ["#000000"]},
        {"team_colors": ["#000000", "blue"]},
        {"logo": "../x"},
        {"club_name": "x" * 41},
    ):
        with pytest.raises(ValueError):
            app.render(match, wrong)
    assert app.renders(match) == [] and not list((app.folder(match) / "renders").glob("*"))

    i18n.set_lang("fr")
    job = app.render(
        match,
        {"scope": "highlights", "arrows": True, "speed": False, "highlights_max": 5, "scale": 1.3, "plan_pos": "TR"},
    )
    i18n.set_lang("en")
    assert job.kind == "video" and [step.kind for step in job.steps] == ["video"]
    assert job.to_json()["steps"][0]["label"] == "Fabrication de la vidéo"
    assert fake.wait(job).state == "done"
    (made,) = app.renders(match)
    assert job.result == made["url"] == f"/api/volleyball/matches/{match}/files/{made['name']}"
    assert made["name"].startswith("highlights-") and made["name"].endswith(".mp4")
    assert isinstance(made["made"], float) and abs(made["made"] - time.time()) < 60 and made["size_mb"] == 0.0
    assert made["options"] == {
        "lang": "fr",
        "scope": "highlights",
        "score": True,
        "court": True,
        "players": True,
        "names": True,
        "ball_trail": True,
        "arrows": True,
        "touches": True,
        "speed": False,
        "titles": True,
        "sets": True,
        "serving": True,
        "rings": True,
        "numbers": True,
        "trail": True,
        "plan_players": True,
        "plan_ball": True,
        "scale": 1.3,
        "opacity": 1.0,
        "score_pos": "TL",
        "plan_pos": "TR",
        "logo_pos": "TR",
        "theme": "esport",
        "accent": "#4fd8ff",
        "panel": "#0e1822",
        "text": "#f5f5f5",
        "ball_color": "#ffdc3c",
        "team_colors": ["", ""],
        "club_name": "",
        "logo": "",
        "highlights_max": 5,
    }

    # what a video with these options would draw, on one picture, to choose them while looking
    assert app.preview_render(match, {"t": 2.5, "score_pos": "BL", "scale": 0.8}) == fake.JPEG
    assert engine.calls[-1] == "preview 2.5 BL BR 0.8"
    with pytest.raises(ValueError):
        app.preview_render(match, {"t": -1})
    assert app.file(match, made["name"]).read_bytes() == b"a video"
    assert app.file(match, "match.json").is_file()
    for name in ("info.json", "../info.json", "nothing.mp4", "detections.npz"):
        with pytest.raises(LookupError):
            app.file(match, name)

    # a video that fails leaves nothing behind
    job = fake.wait(app.render(match, {"lang": "en", "scope": "match", "broken": True}))
    assert job.state == "done"  # an option nobody knows is not passed on
    job = fake.wait(app.render(match, {"lang": "en", "scope": "rallies"}))
    assert len(app.renders(match)) == 3 and app.renders(match)[0]["options"]["scope"] == "rallies"
    monkeypatch.setattr(app_module, "SCOPES", (*app_module.SCOPES, "broken"))
    job = fake.wait(app.render(match, {"scope": "broken"}))
    assert job.state == "failed" and len(app.renders(match)) == 3
    assert len(list((app.folder(match) / "renders").glob("*"))) == 6

    app.delete_render(match, made["name"])
    assert made["name"] not in {r["name"] for r in app.renders(match)}
    assert len(list((app.folder(match) / "renders").glob("*"))) == 4
    with pytest.raises(LookupError):
        app.delete_render(match, made["name"])


def test_what_the_interface_draws(tmp_path, monkeypatch):
    app, engine = fake.project(tmp_path, monkeypatch)
    match = app.create({"name": "Essai", "video": "videos/a.avi"})
    assert app.frame(match, 1.0)[:2] == b"\xff\xd8"
    with pytest.raises(LookupError):
        app.frame(match, 99.0)
    # before the video is read: nothing to draw, said without an error
    empty = app.tracks(match, 0.0, 30.0)
    assert (empty["frames"], empty["players"], empty["ball"], empty["fps"]) == ([], [], [], 30.0)
    with pytest.raises(LookupError):
        app.replay(match, 1)

    app.save_view(match, 0, fake.clicks())
    assert fake.wait(app.analyse(match)).state == "done"
    tracks = app.tracks(match, 1.0, 2.0)
    assert len(tracks["frames"]) == 30 and tracks["players"][0][0]["court"] == [4.5, 3.0]
    assert len(app.tracks(match, 0.0, 40.0)["frames"]) == fake.FRAMES
    with pytest.raises(ValueError):
        app.tracks(match, 0.0, 40.5)
    assert app.replay(match, 2)["rally"] == {"id": 2}
    with pytest.raises(LookupError):
        app.replay(match, 9)


def test_a_match_carried_to_another_computer(tmp_path, monkeypatch):
    app, engine = fake.project(tmp_path / "here", monkeypatch)
    match = app.create({"name": "Essai", "video": "videos/a.avi", "level": "pro"})
    app.save_view(match, 0, fake.clicks())
    assert fake.wait(app.analyse(match)).state == "done"
    app.save_review(match, {"corrections": [{"t": 10.0, "set": {"winner": "A"}}]})
    fake.wait(app.render(match, {}))
    packed = bundle.export_match(app, match)
    assert packed.parent == app.root / "exports" and packed.suffix == ".zip"

    import zipfile

    with zipfile.ZipFile(packed) as archive:
        names = set(archive.namelist())
        sheet = json.loads(archive.read("bundle.json"))
        carried = json.loads(archive.read("match/info.json"))
    assert names == {
        "bundle.json",
        "match/info.json",
        "match/detections.npz",
        "match/match.json",
        "match/review.json",
        "match/views/0.json",
    }  # neither the video nor the videos made of it
    assert (sheet["sport"], sheet["kind"], sheet["videos"][0]["name"]) == ("volleyball", "analysis", "a.avi")
    assert carried["video"] == "a.avi"  # named, not located

    there, _ = fake.project(tmp_path / "there", monkeypatch)
    video = (there.root / "videos" / "a.avi").resolve()
    found = bundle.import_match(there, packed)  # its video found by name
    assert found == "essai"
    info = there.info(found)
    assert (info["status"], info["level"], info["video"]["path"]) == ("analysed", "pro", video.as_posix())
    assert there.corrections(found) == [{"t": 10.0, "set": {"winner": "A"}}]
    assert there.results(found)["match"]["score"]["points"] == {"A": 3, "B": 0}
    assert bundle.import_match(there, packed) == "essai-2"  # not asked a name: one of its own
    with pytest.raises(FileExistsError):
        bundle.import_match(there, packed, name="essai")
    assert bundle.import_match(there, packed, "videos/a.avi", "essai", replace=True) == "essai"
    video.unlink()
    with pytest.raises(LookupError):
        bundle.import_match(there, packed, name="sans-video")
    (packed.parent / "other.zip").write_bytes(b"not a zip")
    with pytest.raises(ValueError):
        bundle.import_match(there, packed.parent / "other.zip")

    # a match only prepared travels too
    prepared = app.create({"name": "À venir", "video": "videos/a.avi"})
    with zipfile.ZipFile(bundle.export_match(app, prepared)) as archive:
        assert json.loads(archive.read("bundle.json"))["kind"] == "setup"
    old = app.root / "exports" / "old.zip"
    old.write_bytes(b"x")
    import os

    os.utime(old, (time.time() - 7200, time.time() - 7200))
    bundle.clean_exports(app)
    assert not old.exists() and packed.exists()


def test_videos_of_the_library(tmp_path, monkeypatch):
    elsewhere = tmp_path / "disk" / "matches"
    fake.write_video(elsewhere / "2026" / "final.avi", frames=10)
    (elsewhere / "notes.txt").write_text("x", encoding="utf-8")
    app, _ = fake.project(tmp_path, monkeypatch, videos=[elsewhere, tmp_path / "nowhere"])
    listed = app.library.videos()
    assert [(v["name"], v["folder"]) for v in listed] == [("a.avi", "videos"), ("final.avi", "matches/2026")]
    assert listed[0]["path"] == "videos/a.avi" and listed[1]["path"] == (elsewhere / "2026" / "final.avi").as_posix()
    assert app.library.disk()["video_folders"] == [str(elsewhere.resolve())]
    match = app.create({"video": listed[1]["path"]})  # used where it is, named after it
    assert match == "final" and app.video(match) == (elsewhere / "2026" / "final.avi").resolve()
    for path in ("videos/a.avi/..", str(elsewhere / "notes.txt"), str(tmp_path / "secret.mp4"), ""):
        with pytest.raises(ValueError):
            app.library.safe_video(path)
    target, part = app.library.upload_target("../../My match (1).MP4", 1000)
    assert target == app.root / "videos" / "My match _1_.MP4" and part.name == "My match _1_.MP4.part"
    with pytest.raises(ValueError):
        app.library.upload_target("notes.txt", 10)
    with pytest.raises(ValueError):
        app.library.upload_target("big.mp4", 10**18)
    # the data folder moved: the video of a match is found again by its name
    info = app.read_info(match)
    app.write_info(match, {**info, "video": "D:/old/place/a.avi"})
    assert app.video(match) == (app.root / "videos" / "a.avi").resolve()
    app.write_info(match, {**info, "video": "D:/old/place/gone.avi"})
    with pytest.raises(LookupError):
        app.video(match)


def test_texts_and_names():
    assert jobs.slug("Finale régionale — set 2") == "finale-regionale-set-2" and jobs.slug("???") == "match"
    assert i18n.parse("fr-FR,fr;q=0.9,en;q=0.8") == "fr" and i18n.parse("de-DE") == "en" and i18n.parse(None) == "en"
    i18n.set_lang("fr")
    try:
        assert i18n.tr("no_match", match="x") == "match introuvable : x"
        assert i18n.tr("something nobody wrote") == "something nobody wrote"
    finally:
        i18n.set_lang("en")
    assert i18n.tr("no_match", match="x") == "no such match: x"
    assert i18n.both("team_a") == {"en": "Team A", "fr": "Équipe A"}
    assert all(set(entry) == {"en", "fr"} for entry in i18n.TEXTS.values())


def test_the_command_line(tmp_path, monkeypatch, capsys):
    from nitomatch.sports import volleyball

    engine = fake.Engine()
    monkeypatch.setattr(volleyball, "analyse", engine, raising=False)
    monkeypatch.setitem(sys.modules, "nitomatch.sports.volleyball.analyse", engine)
    video = fake.write_video(tmp_path / "a.avi", frames=5)
    folder = tmp_path / "match"
    assert cli.main(["detect", str(video), str(folder)]) == 0 and (folder / "detections.npz").is_file()
    assert "  frame 75 (2.5 s)" in capsys.readouterr().out
    assert cli.main(["detect", str(tmp_path / "none.mp4"), str(folder)]) == 1
    assert "none.mp4" in capsys.readouterr().err
    info = {"name": "x", "court": {"kind": "indoor", "net": "men"}, "teams": {}, "players": {}, "video": str(video)}
    (folder / "info.json").write_text(json.dumps(info), encoding="utf-8")
    assert cli.main(["build", str(folder)]) == 0 and "not marked" in capsys.readouterr().out
    options = tmp_path / "options.json"
    options.write_text(json.dumps({"scope": "match"}), encoding="utf-8")
    out = folder / "renders" / "v.mp4"
    assert cli.main(["render", str(folder), str(options), str(out)]) == 0 and out.read_bytes() == b"a video"
    assert cli.main(["render", str(folder), str(options), str(out), "--video", str(tmp_path / "no.mp4")]) == 1
    assert engine.calls == ["detect", "build", "render"]


def test_the_court_of_a_long_video_is_computed_in_the_background(tmp_path, monkeypatch):
    from nitomatch.sports.volleyball import app as app_module

    app, engine = fake.project(tmp_path, monkeypatch)
    match = app.create({"video": "videos/a.avi"})
    fake.wait(app.analyse(match))
    monkeypatch.setattr(app_module, "REBUILD_NOW_S", 1.0)  # the fake video lasts 5 s: a long one
    engine.calls.clear()
    state = app.save_view(match, 0, fake.clicks())
    assert state["fit"]["quality"] == "good"  # the marks are kept at once...
    job = list(app.jobs.values())[-1]  # ...and the results follow in a job, without reading the video again
    assert job.kind == "analysis" and [step.kind for step in job.steps] == ["results"]
    assert fake.wait(job).state == "done" and app.info(match)["status"] == "analysed"
    assert any(call.startswith("build") for call in engine.calls) and not any("detect" in c for c in engine.calls)


def test_the_line_up_is_optional_and_said_on_a_picture(tmp_path, monkeypatch):
    app, engine = fake.project(tmp_path, monkeypatch)
    match = app.create({"name": "Essai", "video": "videos/a.avi"})
    with pytest.raises(RuntimeError):
        app.lineup(match, 1.0)  # nothing seen yet
    app.save_view(match, 0, fake.clicks())
    assert fake.wait(app.analyse(match)).state == "done"

    # what the analysis made of everybody on the picture: the interface proposes it
    seen = app.lineup(match, 1.0)
    assert seen["view"] == 0 and seen["saved"] == []
    assert [person["id"] for person in seen["people"]] == ["A1", None]

    for wrong in (
        {"view": 0, "frame": 30, "players": [{"box": [1, 2, 3], "id": "A1"}]},  # not a box
        {"view": 0, "frame": 30, "players": [{"box": [5, 5, 1, 1], "id": "A1"}]},  # upside down
        {"view": 0, "frame": 30, "players": [{"box": [1, 2, 3, 4], "id": "C1"}]},  # no such team
        {"view": 0, "frame": 30, "players": [{"box": [1, 2, 3, 4], "id": "A1"}, {"box": [5, 6, 7, 8], "id": "A1"}]},
        {"view": 0, "frame": 30, "players": [{"box": [k, 1, k + 1, 2], "id": f"A{k}"} for k in range(1, 10)]},
        {"frame": 30, "players": []},  # which view
    ):
        with pytest.raises(ValueError):
            app.save_lineup(match, wrong)
    assert not (app.folder(match) / "lineup.json").exists()

    builds = engine.calls.count("build")
    said = {
        "view": 0,
        "frame": 30,
        "players": [{"box": [10, 20, 30, 80], "id": "A3"}],
        "others": [{"box": [100, 20, 120, 80]}],
    }
    answer = app.save_lineup(match, said)
    assert answer["job"] is None and engine.calls.count("build") == builds + 1  # a short video: at once
    saved = json.loads((app.folder(match) / "lineup.json").read_text(encoding="utf-8"))
    assert saved == {"moments": {"0": {"frame": 30, "players": said["players"], "others": said["others"]}}}
    seen = app.lineup(match, 1.0)
    assert seen["saved"] == [{"view": 0, "frame": 30, "t": 1.0}] and seen["people"][0]["id"] == "A3"

    # nobody said on the view: that view's moment goes; back to the analysis alone
    app.save_lineup(match, {"view": 0, "frame": 30, "players": [], "others": []})
    assert not (app.folder(match) / "lineup.json").exists()
    app.save_lineup(match, said)
    app.clear_lineup(match)
    assert not (app.folder(match) / "lineup.json").exists() and engine.calls.count("build") == builds + 4


def test_huds_are_saved_by_name(tmp_path, monkeypatch):
    app, _ = fake.project(tmp_path, monkeypatch)
    assert app.templates() == []
    look = {"theme": "broadcast", "accent": "#E63946", "club_name": " VB Club ", "sets": False, "scope": "rallies"}
    (saved,) = app.save_template({"name": "Club", "hud": look})
    assert saved["name"] == "Club" and "scope" not in saved["hud"] and "highlights_max" not in saved["hud"]
    assert (saved["hud"]["theme"], saved["hud"]["accent"], saved["hud"]["club_name"]) == (
        "broadcast",
        "#e63946",
        "VB Club",
    )
    assert saved["hud"]["sets"] is False and saved["hud"]["score"] is True
    # the same name replaces; names are sorted
    app.save_template({"name": "Club", "hud": {"theme": "minimal"}})
    names = [item["name"] for item in app.save_template({"name": "amical", "hud": {}})]
    assert names == ["amical", "Club"] and app.templates()[1]["hud"]["theme"] == "minimal"
    for wrong in ({"name": "", "hud": {}}, {"name": "x" * 41, "hud": {}}, {"name": "a", "hud": {"theme": "neon"}}):
        with pytest.raises(ValueError):
            app.save_template(wrong)
    assert [item["name"] for item in app.delete_template("Club")] == ["amical"]
    assert [item["name"] for item in app.delete_template("nobody")] == ["amical"]
    # a file broken by hand is no saved HUD, not an error
    (app.root / app_module.TEMPLATES).write_text("{", encoding="utf-8")
    assert app.templates() == []


def test_a_match_keeps_its_hud_for_its_videos(tmp_path, monkeypatch):
    app, _ = fake.project(tmp_path, monkeypatch)
    match = app.create({"name": "Essai", "video": "videos/a.avi"})
    first = app.hud(match)
    assert first["saved"] is False and first["hud"]["theme"] == "esport" and "scope" not in first["hud"]
    with pytest.raises(ValueError):
        app.save_hud(match, {"theme": "neon"})
    kept = app.save_hud(match, {"theme": "minimal", "sets": False, "club_name": "VB", "scope": "rallies"})
    assert kept["saved"] and app.hud(match) == kept and "scope" not in kept["hud"]
    # a video asked without them takes the match's HUD; what it is asked with wins
    app.save_view(match, 0, fake.clicks())
    assert fake.wait(app.analyse(match)).state == "done"
    assert fake.wait(app.render(match, {"scope": "rallies", "club_name": "Autre"})).state == "done"
    (made,) = app.renders(match)
    assert (made["options"]["theme"], made["options"]["sets"], made["options"]["club_name"]) == (
        "minimal",
        False,
        "Autre",
    )
    # a HUD file broken by hand: the defaults
    (app.folder(match) / app_module.HUD).write_text('{"theme": "neon"}', encoding="utf-8")
    assert app.hud(match)["saved"] is False
