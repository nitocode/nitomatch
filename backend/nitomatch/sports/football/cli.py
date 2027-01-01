"""Command line of the football engine: football <step> ...  (`football -h`, or `football <step> -h`).

`football` stands for `python -m nitomatch.sports.football`, run from the backend folder with its virtual
environment (football.ps1 / football.sh at the root of the repository do it). The web app runs the same steps:
this is for a step alone, a test on a clip, or a machine without a browser.

Typical first test, on a 5-minute clip (<m> = a match folder, <r> = its results folder):
    football doctor
    football match --new <m>/match.yaml
    football check gopro.mp4 dji.mp4
    football sync gopro.mp4 dji.mp4                      (a clap at the start of the full videos)
    football prepare gopro.mp4 --start 600 --duration 300 -o clips/gopro.mp4
    football calibrate clips/gopro.mp4 --match <m>/match.yaml --camera cam1
    football detect clips/gopro.mp4 -o <r>/cam1/tracks.csv --preview <r>/cam1/preview.mp4
    football track <r>/cam1/detections.csv -o <r>/cam1/tracks.csv --lost 6   (other tracking settings, no GPU)
    football teams <r>/cam1/tracks.csv --match <m>/match.yaml --camera cam1
    football identify <r>/cam1/tracks.csv --match <m>/match.yaml --camera cam1
    football name <r>/cam1/tracks.csv --match <m>/match.yaml --camera cam1 --preview <r>/cam1/players.mp4
    football stats <r>/cam1/tracks.csv --calib <m>/calib/cam1.json -o <r>/match.json

With several cameras (detect, teams, identify for each one in <r>/<camera>/):
    football fuse <r> --match <m>/match.yaml --preview
    football events <r> --match <m>/match.yaml
    football stats <r>/positions.csv --calib <m>/calib/cam1.json -o <r>/match.json
"""

import argparse
import json
import sys
from pathlib import Path


def cmd_doctor(a):
    from .hardware import pick_profile, system_info

    info = system_info()
    print(f"python   {info['python']}  ({info['os']}, {info['cpu_threads']} CPU threads)")
    print(f"ffmpeg   {info['ffmpeg'] or 'NOT FOUND: install it and add it to the PATH'}")
    if info["torch"] is None:
        print("torch    not installed (needed by detect: see docs/install.md)")
    else:
        print(f"torch    {info['torch']}")
        memory = f" ({info['vram_gb']} GB)" if info["vram_gb"] else ""
        print(
            f"gpu      {info['gpu']}{memory}"
            if info["accelerated"]
            else "gpu      none usable by PyTorch: detection runs on the CPU (fine for short tests)"
        )
    from nitobad.detectors import chosen

    p = pick_profile(info["accelerated"], info["vram_gb"])
    print(f"detector {chosen()} (NITOMATCH_DETECTOR: yolo or rfdetr)")
    print(f"profile  {p.name}: {p.model}, {p.imgsz} px, 1 frame out of {p.stride} ({p.note})")


def cmd_match(a):
    from .config import ConfigError, load, new, summary

    try:
        if a.new:
            print(f"created {new(Path(a.file))}: fill it in, then run `football match {a.file}`")
            return
        print(summary(load(Path(a.file))))
    except ConfigError as error:
        raise SystemExit(f"match file: {error}") from None


def cmd_check(a):
    from .check import report
    from .video import probe

    for video in a.videos:
        print(report(Path(video).name, probe(Path(video))))


def cmd_prepare(a):
    from .video import prepare

    try:
        print(
            prepare(
                [Path(v) for v in a.video],
                Path(a.output),
                size_gb=a.size_gb,
                height=a.height or None,
                fps=a.fps,
                crf=a.crf,
                audio=not a.no_audio,
                gpu=a.gpu,
                start=a.start,
                duration=a.duration,
            )
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None


def cmd_cut(a):
    from .video import cut

    print(cut(Path(a.video), Path(a.output), a.start, a.duration))


def cmd_sync(a):
    if a.clock or a.match:
        return _sync_clock(a)
    if not a.video_b:
        raise SystemExit("two videos are needed (or --match with --clock)")
    from .sync import find_offset
    from .video import audio, probe

    for video in (a.video_a, a.video_b):
        if not probe(Path(video))["has_audio"]:
            raise SystemExit(
                f"{Path(video).name} has no sound: try --clock (the clock shown on the video), "
                "or set offset_s by hand in match.yaml"
            )
    rate = 8000
    if a.window:  # a clap at the start of both videos: the first seconds only (quick)
        first = audio(Path(a.video_a), rate, duration=a.window)
        second = audio(Path(a.video_b), rate, duration=a.window)
        offset = find_offset(first, second, rate, max_offset=a.window / 2)
    else:  # the whole recordings, wherever each camera was started
        from .sync import sound_offset

        found = sound_offset(audio(Path(a.video_a), rate), audio(Path(a.video_b), rate), rate)
        if found is None or not found.sure:
            said = "" if found is None else f" ({found.agreeing} of {found.pieces} five-minute pieces agree)"
            raise SystemExit(
                f"the two soundtracks do not seem to be of the same match{said}: try --clock, or set "
                "offset_s by hand in match.yaml"
            )
        offset = found.offset_s
        print(f"{found.agreeing} of {found.pieces} five-minute pieces agree, to {found.spread_s:.3f} s")
    print(f"offset: {offset:+.3f} s  (time in {Path(a.video_b).name} + offset = time in {Path(a.video_a).name})")


def _sync_clock(a):
    """Offsets from the clock shown on the videos: two videos, or every camera of a match file (against the first)."""
    from .sync import clock_offset_anywhere

    if a.match:
        from .config import ConfigError, load

        try:
            config = load(Path(a.match))
        except ConfigError as error:
            raise SystemExit(f"match file: {error}") from None
        pairs = [(config.cameras[0].file, c.file, c.id) for c in config.cameras[1:]]
        print(f"{config.cameras[0].id}: offset_s 0 (the reference)")
    else:
        if not a.video_b:
            raise SystemExit("two videos are needed (or --match)")
        pairs = [(Path(a.video_a), Path(a.video_b), Path(a.video_b).name)]
    for first, other, name in pairs:
        if not a.clock:  # the sound first, when both cameras have some: it needs no clock on the picture
            from .sync import sound_offset_of

            heard = sound_offset_of(Path(first), Path(other))
            if heard is not None and heard.sure:
                print(
                    f"{name}: offset_s {heard.offset_s:+.3f}  (the sound: {heard.agreeing} of {heard.pieces} "
                    f"five-minute pieces agree, to {heard.spread_s:.3f} s; time in {name} + offset = time in "
                    f"{Path(first).name})"
                )
                continue
        found = clock_offset_anywhere(Path(first), Path(other), window_s=a.window or 120)
        if found is None:
            print(f"{name}: no clock found on both videos (from the start, then further in): set offset_s by hand")
        elif found.margin < 0.05:
            print(
                f"{name}: offset_s {found.offset_s:+.2f} ?? the clocks look alike at several offsets "
                f"(margin {found.margin:.2f}): check by eye"
            )
        else:
            print(
                f"{name}: offset_s {found.offset_s:+.2f}  (clocks alike at {found.score:.0%} over "
                f"{found.seconds} s; time in {name} + offset = time in {Path(first).name})"
            )
    if a.match:
        print("put these values in the match file (cameras[].offset_s)")


def cmd_calibrate(a):
    from .calibrate import PitchSize, calibrate, report

    size, video, output, height = PitchSize(), a.video, a.output, None
    if a.match:
        from .config import ConfigError, load

        try:
            config = load(Path(a.match))
        except ConfigError as error:
            raise SystemExit(f"match file: {error}") from None
        camera = next((c for c in config.cameras if c.id == a.camera), None)
        if camera is None:
            raise SystemExit(f"camera {a.camera!r} is not in {a.match} ({', '.join(c.id for c in config.cameras)})")
        size = PitchSize.of_match(config)
        video = video or camera.file
        output = output or camera.calibration or Path(a.match).parent / "calib" / f"{a.camera}.json"
        height = camera.height_m
    size = size.sized(a.length or size.length_m, a.width or size.width_m, a.goal_width or size.goal_width_m)
    if not video:
        raise SystemExit("which video? give it, or --match with a camera that has a file")
    output = Path(output or Path("data/calib") / f"{a.camera}.json")
    motion = None
    if a.match and camera.follows is not False:  # a camera that follows play, once its movement is measured
        from .review import run_dir_of
        from .track import camera_motion

        motion = camera_motion(run_dir_of(config) / a.camera)
        if motion is None and camera.follows:
            raise SystemExit(
                f"calibrate: the match file says {a.camera} follows play: measure its movement first "
                "(`football detect`, then `football drift`)"
            )
    if a.auto:
        motion = _found_marks(a, config if a.match else None, video, output, size, motion)
    try:
        done = calibrate(
            Path(video),
            a.camera,
            output,
            size,
            at_s=a.at,
            points_path=Path(a.points) if a.points else None,
            window=not a.no_window,
            camera_height=height,
            motion=motion,
        )
    except ValueError as error:
        raise SystemExit(f"calibrate: {error}") from None
    if done is None:
        print("closed without saving the calibration (the clicks are kept for next time)")
        return
    for line in report(done[1], None if done[0].estimate else height, done[2], follows=done[0].reference is not None):
        print(line)
    print(
        f"saved {output}; check the images {output.stem}.check.jpg (lines on the video) and "
        f"{output.stem}.top.jpg (seen from above)"
    )


def _tiles(a, model: str) -> tuple[int, int] | None:
    """The tiles `detect` cuts each picture into: `--tiles` when given, else what the pitch of `--match` asks for
    (a full-size one: formats.py). RF-DETR only, None with YOLO: it finds the players far away as it is."""
    from nitobad.detectors import family

    if family(model) != "rfdetr" or a.tiles == "none":
        return None
    if a.tiles:
        try:
            columns, rows = (int(n) for n in a.tiles.lower().split("x"))
        except ValueError:
            raise SystemExit(f"--tiles {a.tiles}: columns x rows, as in 3x2, or none") from None
        if columns < 1 or rows < 1:
            raise SystemExit(f"--tiles {a.tiles}: at least 1x1")
        return (columns, rows) if columns * rows > 1 else None
    if not a.match:
        return None
    from .config import ConfigError, load
    from .formats import of as game_of

    try:
        return game_of(load(Path(a.match))).pitch.tiles
    except ConfigError as error:
        raise SystemExit(f"match file: {error}") from None


def cmd_detect(a):
    from .detect import detect, preview
    from .hardware import resolve

    p = resolve(a.profile)
    output = Path(a.output)
    detections = output.with_name("detections.csv")
    if output.name == detections.name:
        raise SystemExit(f"{output} would be overwritten by the tracks: name the output tracks.csv")
    tiles = _tiles(a, a.model or p.model)
    print(
        f"profile {p.name}: {a.model or p.model}, "
        + (f"{tiles[0]} x {tiles[1]} tiles (a full-size pitch)" if tiles else f"{a.imgsz or p.imgsz} px")
        + f", 1 frame out of {a.stride or p.stride}"
    )
    if a.preview and (len(a.video) > 1 or Path(a.video[0]).is_dir()):
        raise SystemExit("--preview draws on one video: give the joined copy (`football prepare`), not its pieces")
    movement = None
    if a.movement and len(a.video) == 1 and not Path(a.video[0]).is_dir():
        from .drift import measure_ahead

        # the processor measures how the camera turns while the graphics card finds the players (`drift` takes it)
        movement = measure_ahead(Path(a.video[0]), output.parent)
    try:
        detect(
            [Path(v) for v in a.video],
            detections,
            model=a.model or p.model,
            imgsz=a.imgsz or p.imgsz,
            stride=a.stride or p.stride,
            device=a.device or p.device,
            half=p.half,
            tiles=tiles,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print(f"{detections}: every box, before tracking")
    _track(detections, output, a.lost, a.conf)
    if movement is not None:
        print("the camera's movement: " + ("measured, for `drift`" if movement() else "not measured (`drift` will)"))
    if a.preview:
        print(f"preview: {preview(Path(a.video[0]), output, Path(a.preview))}")


def _track(detections: Path, output: Path, lost_s: float, conf: float):
    from .track import track_file

    if output.resolve() == detections.resolve():
        raise SystemExit(f"{output} would overwrite the detections: name the output tracks.csv")
    done = track_file(detections, output, lost_s=lost_s, keep_conf=conf)
    print(
        f"{output}: {done['tracks']} tracks over {done['frames']} frames (a hidden player is waited for "
        f"{lost_s:g} s = {done['lost_frames']} frames), {done['balls']} ball boxes"
        + (", following the camera's movement" if done.get("followed") else "")
    )


def cmd_track(a):
    if a.preview and not a.video:
        raise SystemExit("--preview needs --video (the video detect read)")
    _track(Path(a.detections), Path(a.output), a.lost, a.conf)
    if a.preview:
        from .detect import preview

        print(f"preview: {preview(Path(a.video), Path(a.output), Path(a.preview))}")


def _found_marks(a, config, video, output: Path, size, motion):
    """`calibrate --auto`: the marks and lines of a camera that follows play found on its video (autocalib.py),
    written as its clicks file, an earlier one kept aside as <camera>.points.before-auto.yaml. Returns the
    camera's movement the clicks hold through: the one given, or, behind a lens that bends the picture, the one
    made of the measured one (settle.py), written as the camera's drift.json (the measured one kept next to it)."""
    from .autocalib import NotFound, find

    if motion is None or not getattr(motion, "follows", False):
        raise SystemExit(
            "calibrate --auto: for a camera that follows play, once its movement is measured "
            "(`football detect`, then `football drift`)"
        )
    points = Path(a.points) if a.points else output.with_name(output.stem + ".points.yaml")
    detections, folder = None, None
    if config is not None:
        from .drift import as_measured
        from .review import run_dir_of

        folder = run_dir_of(config) / a.camera
        detections = folder / "detections.csv"
        motion = as_measured(folder) or motion  # searched again: from the movement as it was measured

    def progress(share: float, what: str):
        print(f"frame {round(share * 100)} ({what})", flush=True)

    try:
        found = find(a.camera, Path(video), motion, size, detections, progress=progress)
    except NotFound as error:
        raise SystemExit(f"calibrate --auto: {error}: click the marks by hand") from None
    if points.exists():
        points.replace(points.with_name(points.name.replace(".points.yaml", ".points.before-auto.yaml")))
    found.clicks.save(points)
    print(
        f"found    {len(found.clicks.lines)} lines and {len(found.clicks.points)} marks on "
        f"{len({ln.at_s for ln in found.clicks.lines})} frames, written to {points.name}"
    )
    for note in found.notes:
        print(f"note     {note}")
    if folder is not None:
        from .drift import keep_measured, keep_settled

        if found.motion is not None:
            keep_settled(folder, found.motion)
            motion = found.motion
        else:  # found through the movement as measured: it is the camera's again, were it made for a lens before
            keep_measured(folder)
    return motion


def _match_camera(match: str, camera_id: str, calibrated: bool = True):
    """The match file, one of its cameras, and that camera's calibration (loaded). `calibrated` False: None for a
    camera not calibrated yet, instead of stopping."""
    from .config import ConfigError, load
    from .pitch import Calibration

    try:
        config = load(Path(match))
    except ConfigError as error:
        raise SystemExit(f"match file: {error}") from None
    camera = next((c for c in config.cameras if c.id == camera_id), None)
    if camera is None:
        raise SystemExit(f"camera {camera_id!r} is not in {match} ({', '.join(c.id for c in config.cameras)})")
    path = camera.calibration or Path(match).parent / "calib" / f"{camera_id}.json"
    if not path.exists() and not calibrated:
        return config, camera, None
    if not path.exists():
        raise SystemExit(f"{path} not found: run `football calibrate --match {match} --camera {camera_id}` first")
    try:
        return config, camera, Calibration.load(path)
    except ValueError as error:
        raise SystemExit(str(error)) from None


def cmd_drift(a):
    from .drift import MOVED_PX, run

    config, camera, calibration = _match_camera(a.match, a.camera, calibrated=False)
    path = camera.calibration or Path(a.match).parent / "calib" / f"{a.camera}.json"
    output = Path(a.output) if a.output else Path(a.tracks).with_name("drift.json")
    try:
        done = run(
            Path(camera.file), calibration, output, Path(path), every_s=a.every, log=print, follows=camera.follows
        )
    except ValueError as error:
        raise SystemExit(f"drift: {error} (`football calibrate --match {a.match} --camera {a.camera}`)") from None
    looks = len(done["drift"].times)
    if done.get("follows"):
        print(
            f"{output}: this camera follows play: where it looks is known for each of its {looks} frames "
            f"({done['keyframes']} keyframes)"
        )
        detections = Path(a.tracks).with_name("detections.csv")
        if detections.exists():  # the players are followed again, the camera's movement taken off
            from .track import KEEP_CONF, LOST_S

            _track(detections, Path(a.tracks), LOST_S, KEEP_CONF)
        if done["drift"].bend:
            print(f"made again for the lens its marks were found through (k1 {done['drift'].bend:+.4f})")
        elif done["note"]:
            print(f"note: {done['note']}")
        if calibration is None:
            print(
                f"next: its marks, clicked on several frames, then `football calibrate --match {a.match} "
                f"--camera {a.camera} --no-window`"
            )
        return
    if done["note"]:
        print(
            f"{output}: the camera's movement could not be measured ({done['note']}): the calibration is used as it is"
        )
    elif not done["moved"]:
        print(f"{output}: the camera did not move (less than {MOVED_PX:g} pixel over {looks} looks at the video)")
    if done["note"] or not done["moved"]:
        return
    print(
        f"{output}: the camera turned by up to {done['max_deg']:.2f} degrees since the calibration frame "
        f"({done['at_s']:g} s): {done['max_px']:.0f} pixels in the middle of the picture, {done['end_px']:.0f} at "
        f"the end ({looks} looks at the video)"
    )
    for turn in done["turns"]:
        print(
            f"  turned at {int(turn['t'] // 60)}:{turn['t'] % 60:04.1f}: {turn['px']:.0f} pixels "
            f"({turn['deg']:.2f} degrees)"
        )
    if done["shakes"]:
        print(
            f"  shaken {len(done['shakes'])} times without turning (a ball in its net?): "
            + ", ".join(f"{int(s['t'] // 60)}:{s['t'] % 60:02.0f}" for s in done["shakes"])
        )
    print("the steps that follow (teams, identify, fuse, stats) place everything as if it had not moved")


def cmd_teams(a):
    from .teams import run

    config, camera, calibration = _match_camera(a.match, a.camera)
    from .formats import of as game_of

    game = game_of(config, calibration.goal_width_m)  # no referee said: their colour is not looked for
    done = run(
        Path(a.tracks),
        camera.file,
        calibration,
        config.teams,
        referee_colour=game.referee_colour,
        seen=camera.colours,
        team_of=config.team_of,
        play=config.play_of(camera.id),
        game=game,
    )
    names = {t.id: t.name for t in config.teams}
    print(
        f"{done['path']}: {done['tracks']} tracks on the pitch, {done['cut']} cut where the colour changes "
        f"(the tracker jumped to another player)"
    )
    for team in sorted(set(done["given"]) | set(done["examples"])):
        what = [f"{done['given'][team]} colours given"] if done["given"].get(team) else []
        what += [f"{done['examples'][team]} crops of named players"] if done["examples"].get(team) else []
        print(f"  shown for {names.get(team, 'not a player' if team == 'other' else team)}: {', '.join(what)}")
    for team, n in sorted(done["counts"].items()):
        print(f"  {names.get(team, team)}: {n} pieces")
    pal = done["palette"]
    for (team, role, group), centre in zip(pal.names, pal.centres):
        who = (
            f"{names[team]}, {group} ({role})"
            if team in names
            else "the referee"
            if role == "referee"
            else f"{group} (a colour of no team: goalkeeper? referee? say it in the match file)"
        )
        print(f"  colour {who}: L {centre[0]:.0f}, a {centre[1]:.0f}, b {centre[2]:.0f}")
    print(f"check by eye: {done['path'].with_suffix('.jpg')}")


def cmd_identify(a):
    from .identify import run

    config, camera, calibration = _match_camera(a.match, a.camera)
    try:
        done = run(Path(a.tracks), calibration, config, a.camera, camera.file, log=print)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from None
    left = sum(p.seen_s for p in done["left_out"])
    print(
        f"{done['path']}: {len(done['players'])} players from {done['pieces']} pieces "
        f"({len(done['left_out'])} pieces left out, {left:.0f} s)"
    )
    if done["names"] or done["tags"]:
        said = sum(len(v) for k, v in done["tags"].items() if k != "none")
        print(
            f"names.yaml: {len(done['names'])} names used"
            + (f", {said} pieces with only their team" if said else "")
            + (f", {len(done['tags']['none'])} not players" if done["tags"].get("none") else "")
        )
    for name, track, at in done["missing"]:
        print(f"  !! {name}: track {track}{'' if at is None else f'@{at:g}'} matches no piece (run detect again?)")
    numbers = done["numbers"]
    if numbers["numbered"]:
        print(
            f"shirt numbers: read on {numbers['numbered']} of {numbers['pieces']} pieces ({numbers['views']} views "
            f"big enough to read)"
        )
    print("    id           name        number  team  pieces   seen   height")
    for p in done["players"]:
        height = f"{p.height:.2f} m" if p.height else "  ?"
        print(
            f"  {p.id:<12} {p.name or '-':<12} {'-' if p.number is None else p.number:>5}  {p.team or '-':>3}  "
            f"{len(p.pieces):>6}  {p.seen_s:>4.0f} s  {height}"
        )
    if not done["names"]:
        print("next: `football name` to put a first name on each player")


def cmd_numbers_train(a):
    from .numbers import reader_path
    from .numbers_train import train

    out = Path(a.output) if a.output else reader_path()
    train(out, a.thousands, a.workers)
    print(f"{out}: the reader of shirt numbers; `football identify` uses it from now on")


def cmd_name(a):
    import cv2

    from ...images import write_image
    from .detect import preview
    from .identify import read
    from .naming import labeller, sheet, template

    config, camera, _ = _match_camera(a.match, a.camera)
    tracks = Path(a.tracks)
    found = read(tracks.with_name("players.json"))
    if not found:
        raise SystemExit(f"{tracks.with_name('players.json')} not found: run `football identify` first")
    players = found["players"]
    picture = tracks.with_name("players.jpg")
    write_image(picture, sheet(camera.file, tracks, players))
    names = tracks.with_name("names.yaml")
    if names.exists() and not a.new:
        print(f"{names}: kept as it is (your names); --new writes it again from players.json")
    else:
        fps = cv2.VideoCapture(str(camera.file)).get(cv2.CAP_PROP_FPS) or 25.0
        names.write_text(template(players, a.camera, [p.name for p in config.players], fps), encoding="utf-8")
        print(f"{names}: replace A1, A2... by the first names (see {picture.name}), then run `football identify`")
    named = sum(1 for p in players if p.get("name"))
    print(f"{picture}: one row per player; {named} of {len(players)} players named")
    if a.preview:
        print(f"preview: {preview(camera.file, tracks, Path(a.preview), labeller(players))}")


def cmd_fuse(a):
    from .config import ConfigError, load
    from .fuse import run

    try:
        config = load(Path(a.match))
        done = run(Path(a.folder), config)
    except (ConfigError, ValueError, FileNotFoundError) as error:
        raise SystemExit(f"fuse: {error}") from None
    cams = [v.camera for v in done["views"]]
    print(
        f"{Path(a.folder) / 'positions.csv'}: {len(done['fused'])} players, {len(done['times'])} instants "
        f"({len(done['times']) / 10:.0f} s)"
    )
    print("    player       name         team  " + "  ".join(f"{c:<12}" for c in cams))
    for f in done["fused"]:
        print(
            f"  {f.id:<14} {f.name or '-':<12} {f.team or '-':>3}   "
            + "  ".join(f"{f.views.get(c, '-'):<12}" for c in cams)
        )
    for camera, pid in done["alone"]:
        print(
            f"  !! {camera} {pid}: seen with nobody of the other cameras long enough, its pieces stay out "
            f"unless a nearer camera claims them"
        )
    if done["counts"].get("tracks cut"):
        print(
            f"tracks cut where a nearer camera saw them go from one player to another: {done['counts']['tracks cut']}"
        )
    if done["counts"].get("taken back"):
        print(
            f"stretches taken from a player because one camera followed someone else under his name (the other "
            f"camera's version joins up with before and after): {done['counts']['taken back']}"
        )
    print(f"pieces of track given to another player because a nearer camera saw someone else: {done['moved']}")
    seen = done["seen"]
    print(
        "players seen at each instant, on average: "
        + ", ".join(f"{c} alone {n:.1f}" for c, n in seen.items() if c != "fused")
        + f", fused {seen['fused']:.1f}"
    )
    counts = done["counts"]
    seen = max(counts.get("seen", 0), 1)
    print(
        f"positions from several cameras {counts.get('several cameras', 0) / seen:.0%}, one camera "
        f"{counts.get('one camera', 0) / seen:.0%}, cameras disagreeing (nearest kept) "
        f"{counts.get('conflict', 0) / seen:.0%}"
    )
    instants = max(len(done["times"]), 1)
    print(
        f"ball known {counts.get('ball', 0) / instants:.0%} of the time (followed, short holes filled), "
        + ", ".join(f"{c} alone {n / instants:.0%}" for c, n in counts.get("ball by camera", {}).items())
    )
    for camera, late in counts.get("sync", {}).items():
        if late:
            print(f"clocks lined up with the ball: {camera} {late:+.3f} s on top of the match file's offset")
    for camera, (near, further) in counts.get("depth", {}).items():
        print(
            f"{camera} put right by the other cameras: people were placed {near + further * 100:+.2f} m off at "
            f"10 m from it, {near + further * 900:+.2f} m at 30 m (along its line of sight)"
        )
    if counts.get("ball crossed"):
        print(
            f"ball placed where the lines of sight of two cameras cross: {counts['ball crossed'] / instants:.0%} "
            f"of the time (its height is then known)"
        )
    shaky = counts.get("steps faster than 10 m/s")
    if shaky:
        print(f"steadier positions: steps faster than 10 m/s {shaky['before']:.1%} -> {shaky['after']:.1%}")
    names_of = {f.id: f.name for f in done["fused"]}
    for pid, by_colour, by_goal in done["keepers"]:
        print(
            f"  goalkeeper {names_of.get(pid) or pid}: in the goal team {by_goal} defends most of the time, so "
            f"team {by_goal} (his shirt looked like team {by_colour})"
        )
    for pid, names in done["name_conflicts"].items():
        print(f"  !! {pid} has two names in two cameras: {', '.join(sorted(names))}")
    if a.preview:  # each camera's video with the players of the match (fused) on the boxes
        from .detect import preview
        from .naming import labeller

        files = {c.id: c.file for c in config.cameras}
        for camera in cams:
            players = [{"id": f.id, "name": f.name, "pieces": f.pieces.get(camera, [])} for f in done["fused"]]
            out = Path(a.folder) / camera / "fused.mp4"
            print(f"preview: {preview(files[camera], Path(a.folder) / camera / 'tracks.csv', out, labeller(players))}")


def cmd_events(a):
    from .config import ConfigError, load
    from .events import run

    try:
        config = load(Path(a.match))
        found = run(Path(a.folder), config)
    except (ConfigError, ValueError, FileNotFoundError) as error:
        raise SystemExit(f"events: {error}") from None
    check = found["check"]
    print(
        f"{found['path']}: {len(found['events'])} actions; ball known {check['ball_known']:.0%} of the time, "
        f"held by a player {check['ball_held']:.0%}, {check['possessions']} possessions"
    )
    for team, t in found["teams"].items():
        share = f"{t['possession_share']:.0%}" if t["possession_share"] is not None else "-"
        print(
            f"  team {team}: {t['goals']} goal(s), possession {share}, passes {t['passes_completed']}/{t['passes']}"
            f", shots {t['shots_on_target']}/{t['shots']} on target"
        )
    print(
        f"  goals from: {check['goals_from']}"
        + (
            f" (sides of the score on the video: {' | '.join(t or '?' for t in check['scoreboard_sides'])})"
            if check.get("scoreboard_sides")
            else ""
        )
    )
    for e in found["events"]:
        if e["type"] == "goal":
            who = e.get("name") or e.get("player") or "?"
            print(
                f"  goal {e['team']} at {int(e['t'] // 60)}:{int(e['t'] % 60):02d} by {who}"
                + (" (own goal)" if e.get("own_goal") else "")
                + (f", assist {e['assist']}" if e.get("assist") else "")
            )
    for team, n in (check.get("goals_not_found") or {}).items():
        print(
            f"  team {team}: {n} goal(s) of the known score not found in the video (ball not seen going in): "
            "give their time in the match file (known.goals) to place them"
        )
    if check["goals_without_kickoff"]:
        print(
            f"  ball in a goal mouth, not counted as a goal: "
            f"{', '.join(f'{t:.0f} s' for t in check['goals_without_kickoff'][:30])}"
            + (" ..." if len(check["goals_without_kickoff"]) > 30 else "")
        )
    for t, reason in check.get("kickoffs_without_goal") or []:
        print(f"  kick-off at {int(t // 60)}:{int(t % 60):02d} follows no goal: {reason}")
    if check.get("corrections"):
        print(
            f"  corrections of the owner (match file, known.corrections): {check['corrections']} applied"
            if not check.get("corrections_not_applied")
            else f"  corrections of the owner (match file, known.corrections): {check['corrections']}, "
            f"{len(check['corrections_not_applied'])} not applied"
        )
    for t, why in check.get("corrections_not_applied") or []:
        print(f"    not applied, {int(t // 60)}:{int(t % 60):02d}: {why}")
    for t, team in check.get("nets_without_kickoff") or []:
        print(
            f"  ball in a net at {int(t // 60)}:{int(t % 60):02d} (a goal for team {team or '?'} if it was given), "
            "no kick-off after it: not counted"
        )


def cmd_scoreboard(a):
    from .scoreboard import read, write

    if a.match:  # every camera of the match file in turn, until one shows a score (not every camera has a banner)
        from .config import ConfigError, load

        try:
            config = load(Path(a.match))
        except ConfigError as error:
            raise SystemExit(f"scoreboard: {error}") from None
        videos = [(Path(c.file), c.id) for c in config.cameras]
    elif a.video:
        videos = [(Path(a.video), a.camera)]
    else:
        raise SystemExit("scoreboard: give a video, or --match to try every camera of the match file")
    board = video = camera = None
    for video, camera in videos:
        if not video.exists():
            print(f"{video} not found")
            continue
        print(f"== {camera or video.name}")
        board = read(video, log=print)
        if board.found:
            break
    if board is None:
        raise SystemExit("scoreboard: no video found")
    out = write(Path(a.output) if a.output else video.with_name("scoreboard.json"), board, video, camera)
    if not board.found:
        print(
            f"{out}: no score shown on the video (the goals will come from the match file, else from the ball: to check)"
        )
        return
    print(f"{out}: score shown on the video {' - '.join(map(str, board.score))}")
    for n, side in enumerate(board.sides):
        print(
            f"  side {n + 1} at x {side.box[0]}-{side.box[2]} px: changes at "
            + ", ".join(f"{int(t // 60)}:{int(t % 60):02d}" for t in side.changes)
        )
    for start, end in board.gaps:
        print(
            f"  banner away from {start:.0f} s to {end:.0f} s (advert, replay...): a goal then is counted when "
            f"it comes back"
        )


def cmd_minimap(a):
    from .config import ConfigError, load
    from .i18n import set_lang
    from .minimap import render

    if a.lang:
        set_lang(a.lang)  # the video's own language, not necessarily the one of who asked for it
    try:
        config = load(Path(a.match))
        out = render(
            Path(a.folder),
            config,
            a.camera,
            Path(a.output) if a.output else None,
            size=a.size,
            start_s=a.start,
            duration_s=a.duration,
        )
    except (ConfigError, ValueError, FileNotFoundError) as error:
        raise SystemExit(f"minimap: {error}") from None
    print(f"{out}: the video with the top view of the match in the bottom right corner")


def _app(a):
    """The football application over a data folder: NitoMatch's own (data/football) unless --data says another."""
    from .app import App

    if a.data:
        return App(Path(a.data), a.videos or [])
    import os

    from nitobad.config import DATA_DIR, env_raw

    return App(DATA_DIR / "football", (a.videos or []) + [f for f in (env_raw("VIDEOS") or "").split(os.pathsep) if f])


def cmd_export(a):
    from .exchange import export_match

    try:
        print(export_match(_app(a), a.match, a.kind, Path(a.output) if a.output else None))
    except (LookupError, ValueError) as error:
        raise SystemExit(str(error)) from None


def _report(done):
    print(f"match {done['id']!r} ({done['name']}) is in NitoMatch")
    if done.get("aside"):
        print(f"  the match that was there is kept in replaced/{done['aside']}")
    for video in done["videos"]:
        print(
            f"  {video['camera']}: {video['name']}"
            + (
                ""
                if video["found"]
                else "  !! not found on this computer: put "
                "it in a folder NitoMatch sees (NITOMATCH_VIDEOS), then point the camera at it in the Analysis tab"
            )
        )


def cmd_import(a):
    from .exchange import import_match

    try:
        _report(import_match(_app(a), Path(a.bundle), "replace" if a.replace else "copy" if a.copy else "new"))
    except FileExistsError as error:
        raise SystemExit(
            f"{error}: --replace to take its place (it is put aside), --copy to import next to it"
        ) from None
    except (LookupError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None


def cmd_adopt(a):
    from .exchange import adopt_nitofoot

    try:
        done = adopt_nitofoot(
            _app(a), Path(a.project), a.match, link=a.link, mode="replace" if a.replace else "copy" if a.copy else "new"
        )
    except FileExistsError as error:
        raise SystemExit(
            f"{error}: --replace to take its place (it is put aside), --copy to import next to it"
        ) from None
    except (LookupError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    _report(done)
    print(f"  results: {done['results']}" + (f" ({done['files']} files copied)" if done["files"] else ""))


def _team_reading(run_dir: Path, config, calibration, game, actions: dict, offsets: dict | None) -> dict | None:
    """match.json's `team_reading`; None, said, when it cannot be read: it comes on top of the rest of the results,
    which stand without it."""
    import time

    from .events import DEFINITIONS as EVENTS
    from .team_reading import cameras_of, read

    began = time.time()
    try:
        found = read(
            run_dir,
            calibration.length_m,
            calibration.width_m,
            calibration.goal_width_m,
            cameras=cameras_of(run_dir, config, calibration, offsets),
            actions=actions,
            event_definitions=game.event_definitions(EVENTS),
            players_per_side=game.players,
        )
    except (ValueError, OSError, KeyError, IndexError) as error:
        print(f"team reading left out: {error}")
        return None
    if found:
        share = found["seen"]["pitch_share"]
        print(
            f"team reading in {time.time() - began:.0f} s"
            + (f": {share:.0%} of the pitch in view on average" if share is not None else "")
        )
    return found


def cmd_stats(a):
    from ...images import write_image
    from .export import match_document, write
    from .pitch import Calibration
    from .stats import DEFINITIONS, compute, draw_heatmaps

    try:
        calibration = Calibration.load(Path(a.calib))
    except ValueError as error:
        raise SystemExit(str(error)) from None
    from .formats import of as game_of
    from .identify import read as read_players
    from .stats import compute_players
    from .teams import main_team, read

    config = None
    if a.match:
        from .config import load

        config = load(Path(a.match))
    game = game_of(config, calibration.goal_width_m)
    definitions = game.stat_definitions(DEFINITIONS)  # "in goal" is that of the game played
    tracks = Path(a.tracks)
    sources = [{"camera": calibration.camera, "file": tracks.name, "offset_s": 0.0}]
    found = read_players(tracks.with_name("players.json"))  # written by `football identify`, if run
    fused = tracks.open(encoding="utf-8").readline().startswith("time,player")  # positions.csv from `fuse`
    stats, counts = ({}, {}) if fused else compute(tracks, calibration, min_seen_s=a.min_seen, definitions=definitions)
    identified = None
    if fused:
        from .fuse import read_positions
        from .stats import track_stats

        offsets = (found or {}).get("offsets_s", {})
        sources = [
            {"camera": c, "file": f"{c}/tracks.csv", "offset_s": float(offsets.get(c) or 0.0)}
            for c in (found or {}).get("cameras", [])
        ]
        worn = {p["id"]: p.get("number") for p in (found or {}).get("players", [])}  # the shirt numbers read
        identified = [
            {
                "id": pid,
                "name": p["name"],
                "number": worn.get(pid),
                "team": p["team"],
                "track_ids": [],
                "stats": track_stats(
                    p["rows"][:, 0], p["rows"][:, 1:3], calibration.length_m, calibration.width_m, definitions
                ),
            }
            for pid, p in sorted(read_positions(tracks).items(), key=lambda kv: (kv[1]["team"] or "~", kv[0]))
        ]
    elif found:
        per_player = compute_players(tracks, calibration, found["players"], definitions)
        identified = [
            {
                "id": p["id"],
                "name": p.get("name"),
                "number": p.get("number"),
                "team": p.get("team"),
                "track_ids": sorted({tid for tid, *_ in p["pieces"]}),
                "stats": per_player[p["id"]],
            }
            for p in found["players"]
            if p["id"] in per_player
        ]
    pieces = read(tracks.with_name("teams.csv"))  # written by `football teams`, if run
    teams = {tid: main_team(pieces[tid]) for tid in stats if tid in pieces}
    actions_path = tracks.with_name("events.json")  # written by `football events`, if run (after fuse)
    actions = json.loads(actions_path.read_text(encoding="utf-8")) if fused and actions_path.exists() else None
    team_names, match_date = None, None
    if config:
        team_names, match_date = {t.id: t.name for t in config.teams}, config.date  # the day it was played
    reading = None
    if fused and actions is not None:
        reading = _team_reading(tracks.parent, config, calibration, game, actions, (found or {}).get("offsets_s"))
    document = match_document(
        stats,
        calibration.length_m,
        calibration.width_m,
        sources,
        definitions=definitions,
        goal_width_m=calibration.goal_width_m,
        size_estimated=bool(calibration.estimate),
        teams=teams,
        identified=identified,
        actions=actions,
        team_names=team_names,
        match_date=match_date,
        game=game.public(),
        team_reading=reading,
    )
    output = write(document, Path(a.output))
    if actions:
        print(
            f"actions from {actions_path.name}: "
            + ", ".join(
                f"{t['id']} {t['goals']} goal(s), {t['passes_completed']}/{t['passes']} passes, {t['shots']} shots"
                for t in document["teams"]
            )
        )
    if fused:
        print(f"{output}: {len(identified)} players, all cameras fused ({', '.join(s['camera'] for s in sources)})")
    elif identified is not None:
        print(f"{output}: {len(identified)} players found by identify (players.json)")
    else:
        print(
            f"{output}: {counts['kept']} tracks kept, {counts['off_pitch']} off the pitch (neighbouring pitches, "
            f"benches), {counts['short']} too short (run `football identify` to get players instead of tracks)"
        )
    image = draw_heatmaps(document["players"], calibration.length_m, calibration.width_m)
    if image is not None:
        write_image(output.with_name("heatmaps.png"), image)
        print(f"heatmaps: {output.with_name('heatmaps.png')}")
    print("  player        team  distance  top speed  sprints  >15 km/h  in goal   seen")
    for p in document["players"]:
        s = p["stats"]
        who = p["name"] or (p["id"] if identified is not None else f"{p['id']} (track {p['track_ids'][0]})")
        print(
            f"  {who:<14} {p['team'] or '-':>3}  {s['distance_m']:>6.0f} m"
            f"  {s['top_speed_kmh']:>5.1f} km/h  {s['sprints']:>7}  {s['high_intensity_distance_m']:>6.0f} m"
            f"  {s['time_in_goal_s']:>5.0f} s  {s['time_seen_s']:>4.0f} s"
        )
    if calibration.estimate:
        print(
            f"(pitch size estimated by calibrate: {calibration.length_m:.1f} x {calibration.width_m:.1f} m; "
            "distances are as good as that estimate)"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="football", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="step", required=True)

    p = sub.add_parser("doctor", help="what this PC can do: ffmpeg, PyTorch, GPU, chosen detection profile")
    p.set_defaults(run=cmd_doctor)

    p = sub.add_parser("match", help="check a match file (teams, players, cameras, known score)")
    p.add_argument("file", help="match.yaml")
    p.add_argument("--new", action="store_true", help="create it from the commented template")
    p.set_defaults(run=cmd_match)

    p = sub.add_parser("check", help="is a video good enough to analyse? (resolution, fps, sound...)")
    p.add_argument("videos", nargs="+")
    p.set_defaults(run=cmd_check)

    p = sub.add_parser(
        "prepare",
        help="lighter working copy: H.264, fixed frame rate, 1080p max; the chapters "
        "of an action camera joined into one file",
    )
    p.add_argument(
        "video",
        nargs="+",
        help="a video, or the pieces of one recording in order (a folder = the "
        "videos in it, sorted by name): joined into one file",
    )
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--height", type=int, default=1080, help="max height in pixels (0 = keep)")
    p.add_argument("--fps", type=float, help="fixed frame rate (default: keep)")
    p.add_argument("--crf", type=int, default=20, help="quality: lower = better and heavier (18-23)")
    p.add_argument(
        "--size-gb",
        type=float,
        help="weight to aim at instead of a quality, in GB (e.g. 2): slower "
        "encoding, the best picture that weight allows",
    )
    p.add_argument("--start", type=float, help="seconds")
    p.add_argument("--duration", type=float, help="seconds")
    p.add_argument("--no-audio", action="store_true", help="drop the sound (only once the cameras are synced)")
    p.add_argument(
        "--gpu", action="store_true", help="encode on the graphics card when it has an encoder that works (much faster)"
    )
    p.set_defaults(run=cmd_prepare)

    p = sub.add_parser("cut", help="extract a clip (e.g. 5 minutes) from a long video, without re-encoding")
    p.add_argument("video")
    p.add_argument("--start", type=float, required=True, help="seconds")
    p.add_argument("--duration", type=float, default=300)
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(run=cmd_cut)

    p = sub.add_parser("sync", help="time offset between cameras, from their sound or the clock shown on them")
    p.add_argument("video_a", nargs="?")
    p.add_argument("video_b", nargs="?")
    p.add_argument(
        "--clock",
        action="store_true",
        help="use the clock shown on the videos (complex cameras, no sound) instead of the sound",
    )
    p.add_argument(
        "--match",
        help="every camera of this match file against the first one (with the sound when "
        "they have some, else with the clock)",
    )
    p.add_argument(
        "--window",
        type=float,
        help="with the sound: only the first seconds, this many (a clap at the "
        "start); default: the whole recordings, wherever each camera was "
        "started. With --clock: seconds of clock compared (default 120)",
    )
    p.set_defaults(run=cmd_sync)

    p = sub.add_parser("calibrate", help="click pitch marks on the video: pixels -> metres, lens corrected")
    p.add_argument("video", nargs="?", help="the video detect will use (default: the camera's file in --match)")
    p.add_argument("--camera", required=True, help="camera id, as in the match file")
    p.add_argument("--match", help="match.yaml: pitch size, camera height, where to save")
    p.add_argument("--length", type=float, help="pitch length in metres (default: match file, else estimated)")
    p.add_argument("--width", type=float, help="pitch width in metres (default: match file, else estimated)")
    p.add_argument("--goal-width", type=float, help="goal width in metres (default: match file, else estimated)")
    p.add_argument("--at", type=float, default=5.0, help="second of the video to show (first time only)")
    p.add_argument("--points", help="clicks file (default: <calibration>.points.yaml)")
    p.add_argument("--no-window", action="store_true", help="no window: fit from the clicks file as it is")
    p.add_argument(
        "--auto",
        action="store_true",
        help="a camera that follows play: find its marks and lines on the video (the painted lines), written as "
        "its clicks file, then fit (with --no-window: no window to check them first)",
    )
    p.add_argument(
        "-o", "--output", help="calibration file (default: from the match file, else data/calib/<camera>.json)"
    )
    p.set_defaults(run=cmd_calibrate)

    from .track import KEEP_CONF, LOST_S

    p = sub.add_parser("detect", help="detect players and ball (GPU, or CPU for short tests), then track them")
    p.add_argument(
        "video",
        nargs="+",
        help="the video, or the pieces of one recording in order (a folder = the "
        "videos in it): the camera's own files while they are there",
    )
    p.add_argument(
        "-o", "--output", required=True, help="tracks.csv (every box is also kept next to it in detections.csv)"
    )
    p.add_argument("--preview", help="also write an annotated video")
    p.add_argument("--profile", default="auto", help="auto (default), cpu, gpu-small or gpu: see football doctor")
    p.add_argument("--model", help="weights (default: from the profile)")
    p.add_argument("--imgsz", type=int, help="input size in pixels (default: from the profile)")
    p.add_argument("--stride", type=int, help="analyse 1 frame out of N (default: from the profile)")
    p.add_argument("--device", help="cpu or 0 (default: from the profile)")
    p.add_argument(
        "--match",
        help="the match file: on a full-size pitch RF-DETR looks at each picture in tiles (players far away are small)",
    )
    p.add_argument("--tiles", help="the tiles themselves, columns x rows (3x2), or none: instead of what --match asks")
    p.add_argument("--conf", type=float, default=KEEP_CONF, help="score needed to start a track or be kept alone")
    p.add_argument(
        "--lost", type=float, default=LOST_S, help=f"seconds a hidden player's track waits (default: {LOST_S:g})"
    )
    p.add_argument(
        "--movement",
        action="store_true",
        help="a camera that follows play: measure how it turns at the same time, for `drift` (drift.ahead.json)",
    )
    p.set_defaults(run=cmd_detect)

    p = sub.add_parser("track", help="redo the tracking from detections.csv, in seconds, without a GPU")
    p.add_argument("detections", help="detections.csv written by detect")
    p.add_argument("-o", "--output", required=True, help="tracks.csv")
    p.add_argument("--conf", type=float, default=KEEP_CONF, help="score needed to start a track or be kept alone")
    p.add_argument(
        "--lost", type=float, default=LOST_S, help=f"seconds a hidden player's track waits (default: {LOST_S:g})"
    )
    p.add_argument("--preview", help="also write an annotated video (needs --video)")
    p.add_argument("--video", help="the video detect read, for --preview")
    p.set_defaults(run=cmd_track)

    p = sub.add_parser(
        "drift",
        help="has the camera moved since it was calibrated? (a ball in its net): measured "
        "all along the video, then every position is corrected",
    )
    p.add_argument("tracks", help="tracks.csv of that camera (drift.json is written next to it)")
    p.add_argument("--match", required=True, help="match.yaml: the camera's video and calibration")
    p.add_argument("--camera", required=True, help="camera id, as in the match file")
    p.add_argument("--every", type=float, default=5.0, help="seconds between two looks at the video (default 5)")
    p.add_argument("-o", "--output", help="where to write (default: drift.json next to the tracks)")
    p.set_defaults(run=cmd_drift)

    p = sub.add_parser("teams", help="team of each track, from the shirt colours given in the match file")
    p.add_argument("tracks", help="tracks.csv written by detect / track (teams.csv is written next to it)")
    p.add_argument("--match", required=True, help="match.yaml: team colours, the camera's video and calibration")
    p.add_argument("--camera", required=True, help="camera id, as in the match file")
    p.set_defaults(run=cmd_teams)

    p = sub.add_parser("identify", help="join the pieces of tracks into the players of the match file")
    p.add_argument("tracks", help="tracks.csv (teams.csv must be next to it; players.json is written there)")
    p.add_argument("--match", required=True, help="match.yaml: players per team, the camera's calibration")
    p.add_argument("--camera", required=True, help="camera id, as in the match file")
    p.set_defaults(run=cmd_identify)

    p = sub.add_parser(
        "numbers-train",
        help="teach the reader of shirt numbers, on drawn shirts (a few minutes on "
        "a graphics card; `identify` then reads the numbers)",
    )
    p.add_argument("--output", help="where to write the weights (default: shirt-numbers.pt in the models folder)")
    p.add_argument("--thousands", type=int, default=600, help="thousands of drawn shirts to learn from (default 600)")
    p.add_argument("--workers", type=int, default=6, help="processes drawing the shirts (default 6)")
    p.set_defaults(run=cmd_numbers_train)

    p = sub.add_parser("name", help="pictures of each player found and names.yaml to give them their first names")
    p.add_argument("tracks", help="tracks.csv (players.json must be next to it)")
    p.add_argument("--match", required=True, help="match.yaml: the players' first names, the camera's video")
    p.add_argument("--camera", required=True, help="camera id, as in the match file")
    p.add_argument("--preview", help="also write the video with each player's name on their box")
    p.add_argument("--new", action="store_true", help="write names.yaml again from players.json (names lost)")
    p.set_defaults(run=cmd_name)

    p = sub.add_parser("fuse", help="all the cameras together: one position per player, positions.csv")
    p.add_argument(
        "folder",
        help="the run folder: one sub-folder per camera of the match file (tracks.csv, "
        "players.json); positions.csv and players.json are written in it",
    )
    p.add_argument("--match", required=True, help="match.yaml: the cameras, their time offsets and calibrations")
    p.add_argument(
        "--preview",
        action="store_true",
        help="also write each camera's video with the players of the match on the boxes (fused.mp4)",
    )
    p.set_defaults(run=cmd_fuse)

    p = sub.add_parser(
        "scoreboard",
        help="the score shown on the video (banner of a five-a-side complex): when it "
        "changes, without reading it; `events` counts a goal at each change",
    )
    p.add_argument("video", nargs="?", help="a camera's video (the banner is the same on every camera of the complex)")
    p.add_argument(
        "-o",
        "--output",
        help="scoreboard.json to write (default: next to the video); put it in the run folder for `events`",
    )
    p.add_argument("--camera", help="the camera id of that video in the match file (its time offset is used)")
    p.add_argument("--match", help="match.yaml: tries its cameras in turn (not every camera shows the score)")
    p.set_defaults(run=cmd_scoreboard)

    p = sub.add_parser("events", help="the actions from positions.csv: passes, shots, goals, interceptions, saves")
    p.add_argument(
        "folder",
        help="the run folder (positions.csv and players.json written by fuse); events.json "
        "is written in it, then `stats` puts it in match.json",
    )
    p.add_argument("--match", required=True, help="match.yaml: calibration (pitch, goals), known score")
    p.set_defaults(run=cmd_events)

    p = sub.add_parser("minimap", help="a camera's video with the top view of players and ball in the corner")
    p.add_argument("folder", help="the run folder (positions.csv and players.json written by fuse)")
    p.add_argument("--match", required=True, help="match.yaml: the camera's video, offset, calibration, colours")
    p.add_argument("--camera", required=True, help="camera id, as in the match file")
    p.add_argument("--start", type=float, default=0.0, help="second of the video to start from")
    p.add_argument("--duration", type=float, help="seconds to write (default: to the end)")
    p.add_argument("--size", type=float, default=0.32, help="width of the top view, share of the video width")
    p.add_argument("-o", "--output", help="video file (default: <folder>/<camera>/minimap.mp4)")
    p.add_argument(
        "--lang",
        choices=["en", "fr"],
        help="language of the texts drawn on the video (default: NITOMATCH_LANG, else English)",
    )
    p.set_defaults(run=cmd_minimap)

    def data_options(p):
        p.add_argument("--data", help="the football data folder (default: NitoMatch's data/football)")
        p.add_argument(
            "--videos",
            action="append",
            default=[],
            metavar="FOLDER",
            help="a folder of videos of this computer (besides those of NITOMATCH_VIDEOS); can be repeated",
        )

    p = sub.add_parser("export", help="a match as one file for another computer (never its videos)")
    p.add_argument("match", help="the match, as in its address in the app")
    p.add_argument(
        "--kind",
        choices=["setup", "results", "analysis"],
        default="setup",
        help="setup: what is prepared before the analysis; results: what it found; analysis: everything "
        "it wrote, to keep working on it",
    )
    p.add_argument("-o", "--output", help="the file to write (default: in the data folder's exports/)")
    data_options(p)
    p.set_defaults(run=cmd_export)

    p = sub.add_parser("import", help="a match brought from another computer (a file made by `export`)")
    p.add_argument("bundle")
    p.add_argument("--replace", action="store_true", help="take the place of the match of the same name (put aside)")
    p.add_argument("--copy", action="store_true", help="import next to the match of the same name")
    data_options(p)
    p.set_defaults(run=cmd_import)

    p = sub.add_parser("adopt", help="a match of a NitoFoot project folder brought into NitoMatch")
    p.add_argument("project", help="the NitoFoot folder (data/matches and runs in it)")
    p.add_argument("match")
    p.add_argument("--link", action="store_true", help="leave the results where they are instead of copying them")
    p.add_argument("--replace", action="store_true", help="take the place of the match of the same name (put aside)")
    p.add_argument("--copy", action="store_true", help="import next to the match of the same name")
    data_options(p)
    p.set_defaults(run=cmd_adopt)

    p = sub.add_parser("stats", help="distance, speed, sprints, heatmap... per player, written as match.json")
    p.add_argument("tracks")
    p.add_argument("--calib", required=True)
    p.add_argument("--min-seen", type=float, default=5.0, help="ignore tracks seen less than this (s)")
    p.add_argument("--match", help="match.yaml: team names in match.json")
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(run=cmd_stats)

    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # player names with accents, in any Windows terminal
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
