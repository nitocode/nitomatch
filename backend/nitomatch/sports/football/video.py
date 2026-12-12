"""Thin wrappers around ffmpeg / ffprobe (on the PATH; for ffmpeg, the copy of the `imageio-ffmpeg` package works too)."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


def ffmpeg_exe() -> str | None:
    """ffmpeg on the PATH, else the one bundled with the imageio-ffmpeg package (pip install imageio-ffmpeg)."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def _need(tool: str) -> str:
    path = ffmpeg_exe() if tool == "ffmpeg" else shutil.which(tool)
    if not path:
        raise SystemExit(f"{tool} not found: install ffmpeg and add it to the PATH.")
    return path


class VideoOut:
    """Writes frames (BGR arrays) to a video that phones, WhatsApp and browsers play (H.264) when ffmpeg is there;
    otherwise to an MPEG-4 file with OpenCV (plays on a PC, not always in a browser)."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        import cv2

        self.path, self.size = Path(path), size
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # written as <name>.part.mp4, renamed by close(): a stopped run leaves no broken video
        self.part = self.path.with_name(f"{self.path.stem}.part{self.path.suffix}")
        ffmpeg = ffmpeg_exe()
        self.process, self.writer = None, None
        if ffmpeg:
            w, h = size
            self.process = subprocess.Popen(
                [
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    str(fps),
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.part),
                ],
                stdin=subprocess.PIPE,
            )
        else:
            self.writer = cv2.VideoWriter(str(self.part), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame: np.ndarray):
        if self.process:
            self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self.writer.write(frame)

    def close(self) -> Path:
        if self.process:
            self.process.stdin.close()
            self.process.wait()
        else:
            self.writer.release()
        if self.part.exists():
            self.part.replace(self.path)
        return self.path


# A picture in high dynamic range (the default of recent phones: HLG, Dolby Vision over HLG, or PQ). OpenCV hands
# its numbers over as they are: read as an ordinary picture it is pale, and a shirt's colour changes with the light.
HDR_TRANSFERS = ("arib-std-b67", "smpte2084")
# ffmpeg filters that bring such a picture back to ordinary colours (BT.709): linear light where 203 nits (the
# white of a sheet of paper in HDR) is the white of the copy, what is brighter folded in softly.
SDR_FILTERS = (
    "zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=mobius:desat=0,"
    "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
)


def _rate(text: str | None) -> float:
    if not text or text == "0/0":
        return 0.0
    num, _, den = text.partition("/")
    return float(num) / float(den or 1)


def parse_probe(info: dict) -> dict:
    """ffprobe JSON -> the few facts the pipeline cares about."""
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError("no video stream")
    fmt = info.get("format", {})
    rotation = 0
    for side in video.get("side_data_list", []):
        rotation = int(side.get("rotation", rotation))
    rotation = int(video.get("tags", {}).get("rotate", rotation))
    return {
        "duration": float(fmt.get("duration", 0)),
        "fps": _rate(video.get("r_frame_rate")),
        "avg_fps": _rate(video.get("avg_frame_rate")),
        "width": int(video["width"]),
        "height": int(video["height"]),
        "codec": video.get("codec_name"),
        "bitrate": int(fmt.get("bit_rate") or video.get("bit_rate") or 0),
        "size_bytes": int(fmt.get("size") or 0),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
        "rotation": rotation,
        "hdr": video.get("color_transfer") in HDR_TRANSFERS,
    }


def probe(src: Path) -> dict:
    """Duration (s), fps, size, codec, bitrate and audio presence of a video file."""
    out = subprocess.run(
        [_need("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(src)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return parse_probe(json.loads(out))


def probe_any(src: Path) -> dict:
    """probe() when ffprobe is there, else what OpenCV can tell (no sound, no codec): the copy of ffmpeg from
    imageio-ffmpeg has no ffprobe."""
    try:
        return probe(src)
    except (SystemExit, OSError, subprocess.CalledProcessError, ValueError):
        import cv2

        capture = cv2.VideoCapture(str(src))
        if not capture.isOpened():
            raise ValueError(f"cannot read {src.name}") from None
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        duration = frames / fps if fps else 0.0
        size = src.stat().st_size
        return {
            "duration": duration,
            "fps": fps,
            "avg_fps": fps,
            "width": width,
            "height": height,
            "codec": None,
            "bitrate": int(size * 8 / duration) if duration else 0,
            "size_bytes": size,
            "has_audio": None,
            "rotation": 0,
            "hdr": None,
        }


VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mts")
AUDIO_KBPS = 96  # the sound of a working copy (mono: it only lines the cameras up)
SIZE_MARGIN = 0.985  # a file asked at a given size is aimed a little under: the container weighs something too


def pieces(sources) -> list[Path]:
    """The videos of one recording, in order. An action camera cuts a long recording into chapters of 4 GB
    (GH010005, GH020005... or DJI_0938_001, _002...): a folder stands for the videos in it, sorted by name."""
    out = []
    for source in [sources] if isinstance(sources, (str, Path)) else sources:
        source = Path(source)
        if source.is_dir():
            found = sorted(
                (p for p in source.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES), key=lambda p: p.name.lower()
            )
            if not found:
                raise ValueError(f"no video in {source}")
            out += found
        else:
            out.append(source)
    return out


def concat_list(sources: list[Path], seconds: list[float | None] | None = None) -> str:
    """What ffmpeg's concat reader wants: a `file` line per piece, then how long its picture lasts. Without it
    the next piece starts where the longest track of this one ends (the sound, or the data track of a GoPro:
    0.2 s after the last frame), and each chapter would shift the picture a little more."""
    lines = ["ffconcat version 1.0"]
    for i, source in enumerate(sources):
        path = str(Path(source).resolve()).replace("\\", "/").replace("'", "'\\''")
        lines.append(f"file '{path}'")
        if seconds and seconds[i]:
            lines.append(f"duration {seconds[i]:.6f}")
    return "\n".join(lines) + "\n"


def video_kbps(size_gb: float, seconds: float, audio_kbps: float = AUDIO_KBPS) -> int:
    """Video bitrate (kbit/s) for a file of `size_gb` (1 GB = 10^9 bytes) that lasts `seconds`."""
    if seconds <= 0:
        raise ValueError("the video has no duration")
    return max(100, int(size_gb * 8e6 / seconds * SIZE_MARGIN - audio_kbps))


def picture_seconds(src: Path) -> float | None:
    """How long the picture of a video lasts (frames / frame rate), None when ffprobe cannot count them."""
    try:
        out = subprocess.run(
            [
                _need("ffprobe"),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames,r_frame_rate",
                "-of",
                "json",
                str(src),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        stream = json.loads(out)["streams"][0]
        frames, rate = int(stream["nb_frames"]), _rate(stream.get("r_frame_rate"))
        return frames / rate if frames and rate else None
    except (SystemExit, OSError, subprocess.CalledProcessError, KeyError, IndexError, ValueError):
        return None


def cut(src: Path, dst: Path, start: float, duration: float) -> Path:
    """Extracts a clip without re-encoding (cuts on the nearest keyframe, good enough for tests)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            _need("ffmpeg"),
            "-y",
            "-v",
            "error",
            "-ss",
            str(start),
            "-i",
            str(src),
            "-t",
            str(duration),
            "-c",
            "copy",
            str(dst),
        ],
        check=True,
    )
    return dst


def prepare_command(
    src: Path,
    dst: Path,
    height: int | None = 1080,
    fps: float | None = None,
    crf: int = 20,
    audio: bool = True,
    gpu: bool = False,
    start: float | None = None,
    duration: float | None = None,
    keyint: int | None = None,
    ffmpeg: str = "ffmpeg",
    joined: bool = False,
    kbps: int | None = None,
    encoder: str | None = None,
    sdr: bool = False,
) -> list[str]:
    """ffmpeg command for a working copy: H.264, constant frame rate, a keyframe every second (fast seeking),
    never upscaled. The original stays untouched: calibrations are made on the working copy.
    keyint = frames between keyframes (default: one second at the output frame rate).
    joined = `src` is a list of pieces (`concat_list`): they are read one after the other, every frame kept as
    it is (none added, none dropped: frame N of the copy is frame N of the pieces).
    kbps = video bitrate to aim at instead of a quality (`crf`): the weight of the file is what is asked, so the
    encoder takes its time (about 100 frames per second in 1080p on 8 cores) and key frames come every 2 s.
    gpu = encode on the graphics card, with `encoder` (the one `hardware_encoder` found on this machine).
    sdr = the source is in high dynamic range: the copy is brought back to ordinary colours (`SDR_FILTERS`)."""
    cmd = [ffmpeg, "-y", "-v", "error", "-stats"]
    if start:
        cmd += ["-ss", str(start)]
    if joined:
        cmd += ["-f", "concat", "-safe", "0"]
    cmd += ["-i", str(src)]
    if duration:
        cmd += ["-t", str(duration)]
    if joined:
        cmd += ["-map", "0:v:0", "-map", "0:a:0?", "-fps_mode", "passthrough"]
    filters = []
    if height:
        filters.append(f"scale=-2:'min({height},ih)'")
    if fps:
        filters.append(f"fps={fps:g}")
    if sdr:  # last: on the frames kept, at the size kept
        filters.append(SDR_FILTERS)
    if filters:
        cmd += ["-vf", ",".join(filters)]
    gop = keyint or round(fps or 30)
    hardware = encoder if gpu and encoder and encoder != "libx264" else None
    if kbps:
        gop *= 2
        if hardware:
            cmd += ["-c:v", hardware, "-b:v", f"{kbps}k", "-maxrate", f"{2 * kbps}k", "-bufsize", f"{4 * kbps}k"]
        else:
            cmd += [
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-b:v",
                f"{kbps}k",
                "-keyint_min",
                str(gop),
                "-sc_threshold",
                "0",
            ]
    elif hardware:
        from nitobad.encoders import quality_args  # the same picture quality as libx264 at this CRF

        cmd += quality_args(hardware, crf)
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)]
    cmd += ["-g", str(gop), "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    cmd += ["-c:a", "aac", "-b:a", "96k", "-ac", "1"] if audio else ["-an"]
    cmd.append(str(dst))
    return cmd


def hardware_encoder(ffmpeg: str) -> str:
    """The H.264 encoder of this machine's graphics card when it has one that works (tried on a tenth of a second
    of video, see nitobad.encoders), else libx264. NITOMATCH_ENCODER forces one."""
    from nitobad import encoders
    from nitobad.config import settings

    try:
        return encoders.pick(ffmpeg, settings.encoder)
    except RuntimeError:
        return encoders.SOFTWARE


def tone_maps(ffmpeg: str) -> bool:
    """Whether this ffmpeg has the filters of `SDR_FILTERS` (zscale is not in every build)."""
    try:
        listed = subprocess.run([ffmpeg, "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    except OSError:
        return False
    names = {line.split()[1] for line in listed.splitlines() if len(line.split()) > 2}
    return {"zscale", "tonemap"} <= names


def frame_rate(src: Path) -> float:
    """Frames per second: ffprobe when there is one, else OpenCV (the imageio-ffmpeg copy has no ffprobe)."""
    try:
        return probe(src)["fps"] or 30.0
    except (SystemExit, subprocess.CalledProcessError, ValueError):
        import cv2

        capture = cv2.VideoCapture(str(src))
        fps = capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        return fps or 30.0


def prepare(src, dst: Path, size_gb: float | None = None, **options) -> Path:
    """Writes <dst>.part.mp4, renamed at the end: a stopped run leaves no broken video.
    src = a video, or the pieces of one recording (several videos, or their folder): joined into one file.
    size_gb = the weight to aim at (1 GB = 10^9 bytes) instead of a quality."""
    sources = pieces(src)
    if not options.get("fps"):
        options["keyint"] = round(frame_rate(sources[0]))
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(f"{dst.stem}.part{dst.suffix}")
    ffmpeg = _need("ffmpeg")
    if options.get("gpu"):
        options["encoder"] = hardware_encoder(ffmpeg)
    if probe_any(sources[0]).get("hdr"):
        options["sdr"] = tone_maps(ffmpeg)
        print(
            "  picture in high dynamic range (a phone?): the copy is brought back to ordinary colours"
            if options["sdr"]
            else "  picture in high dynamic range (a phone?) and this ffmpeg has no zscale filter: the copy keeps "
            "its pale colours, and the teams may be told apart less well (a full build of ffmpeg converts them)",
            flush=True,
        )
    source, listing = sources[0], None
    if len(sources) > 1:
        source = listing = dst.with_name(f"{dst.stem}.pieces.txt")
        listing.write_text(concat_list(sources, [picture_seconds(p) for p in sources]), encoding="utf-8")
        options["joined"] = True
    if size_gb:
        seconds = sum(probe(p)["duration"] for p in sources) - (options.get("start") or 0.0)
        seconds = min(seconds, options.get("duration") or seconds)
        options["kbps"] = video_kbps(size_gb, seconds, AUDIO_KBPS if options.get("audio", True) else 0)
        print(
            f"  {len(sources)} piece(s), {seconds / 60:.1f} min: {options['kbps']} kbit/s of picture for "
            f"{size_gb:g} GB",
            flush=True,
        )
    try:
        try:
            subprocess.run(prepare_command(source, part, ffmpeg=ffmpeg, **options), check=True)
        except subprocess.CalledProcessError:
            if not options.get("gpu"):
                raise
            # e.g. "Driver does not support the required API version": a recent ffmpeg wants a recent driver
            print(
                "  the graphics card's encoder refused (driver older than this ffmpeg wants?): encoding on the "
                "processor",
                flush=True,
            )
            subprocess.run(prepare_command(source, part, ffmpeg=ffmpeg, **{**options, "gpu": False}), check=True)
    finally:
        if listing:
            listing.unlink(missing_ok=True)
    part.replace(dst)
    return dst


def audio(src: Path, rate: int = 8000, start: float = 0.0, duration: float | None = None) -> np.ndarray:
    """Mono audio track as float32 samples in [-1, 1]."""
    cmd = [_need("ffmpeg"), "-v", "error", "-ss", str(start), "-i", str(src)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
