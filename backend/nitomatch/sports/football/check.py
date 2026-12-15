"""Is a video good enough to analyse? Turns the filming guidelines (docs/football.md) into checks."""

from .i18n import tr
from .hardware import profiles

OK, WARN, ERROR = "ok", "warn", "error"
FULL_MATCH_S = 50 * 60
SLIPPED_FRAMES = 3  # frame times counted from the average rate end this many frames off: worth a fixed-rate copy


def slipped(info: dict) -> float:
    """How many frames the times of the last frames are off when counted from the average frame rate (what OpenCV
    gives, and so what every step counts with) instead of the pace of the frames. A phone can write 60 frames a
    second and an average of 59.98: after five minutes the boxes are five frames late on the picture."""
    if not info.get("avg_fps") or not info.get("fps") or not info.get("duration"):
        return 0.0
    return abs(info["avg_fps"] - info["fps"]) * info["duration"]


def assess(info: dict) -> list[tuple[str, str]]:
    """(level, message) findings for one video, from video.parse_probe() facts."""
    found = []
    w, h, fps = info["width"], info["height"], info["fps"]
    short = min(w, h)

    if short < 720:
        found.append((ERROR, f"{w}x{h}: too small, far players get under ~30 px tall (720p minimum)"))
    elif short < 1080:
        found.append(
            (
                OK,
                f"{w}x{h}: fine for players on a small pitch; the ball is tiny on the far side and shirt "
                f"numbers cannot be read: 1080p or more is recommended",
            )
        )
    elif short <= 1440:
        found.append(
            (
                OK,
                f"{w}x{h}: good (on a full-size pitch, shirt numbers are read within about 35 m only: "
                f"4K reads them twice as far)",
            )
        )
    else:
        found.append(
            (
                OK,
                f"{w}x{h}: more pixels than the detection uses, so it is slower to read, but shirt "
                f"numbers are read on the full picture: keep it for a full-size pitch; on a small one "
                f"a 1080p working copy is enough (football prepare)",
            )
        )

    if fps < 24:
        found.append((ERROR, f"{fps:g} fps: too few images per second, the ball jumps between frames"))
    elif fps < 48:
        found.append(
            (
                OK,
                f"{fps:g} fps: fine for players; 60 fps is recommended (a sharper ball and sharper shirt "
                f"numbers, tracks that break less)",
            )
        )
    else:
        found.append((OK, f"{fps:g} fps: good for the ball (the analysis can skip every other frame)"))
    if info.get("avg_fps") and abs(info["avg_fps"] - fps) > 0.5:
        found.append(
            (
                WARN,
                f"variable frame rate ({info['avg_fps']:.2f} on average): make a working copy "
                f"with a fixed rate (football prepare --fps {round(fps)})",
            )
        )
    elif slipped(info) >= SLIPPED_FRAMES:
        found.append(
            (
                WARN,
                f"{info['avg_fps']:.3f} fps on average for frames {fps:g} a second apart: counted from the "
                f"average, the times end {slipped(info):.0f} frames off (boxes late on the picture): make a "
                f"working copy with a fixed rate (football prepare --fps {round(fps)})",
            )
        )

    if info.get("bitrate") and fps:
        bpp = info["bitrate"] / (w * h * fps)
        mbps = info["bitrate"] / 1e6
        if bpp < 0.05:
            found.append((WARN, f"{mbps:.1f} Mbit/s: heavily compressed, a fast ball smears into the grass"))
        else:
            found.append((OK, f"{mbps:.1f} Mbit/s: enough detail"))
        gb_per_match = info["bitrate"] * FULL_MATCH_S / 8 / 1e9
        if gb_per_match > 6:
            found.append(
                (
                    WARN,
                    f"about {gb_per_match:.0f} GB per 50-minute match: keep the original, analyse a "
                    f"lighter working copy (football prepare)",
                )
            )

    if not info.get("has_audio"):
        found.append((WARN, "no sound: cameras cannot be synced by the clap; set offset_s by hand in match.yaml"))
    if info.get("rotation"):
        found.append((WARN, f"rotated {info['rotation']} degrees (phone?): make a working copy (football prepare)"))
    if info.get("hdr"):
        found.append(
            (
                WARN,
                "high dynamic range (HDR, a phone?): read as it is the picture is pale and the shirt colours "
                "change with the light: make a working copy, which brings them back (football prepare)",
            )
        )
    if info.get("codec") not in (None, "h264"):
        found.append((OK, f"{info['codec']}: decodes slower than H.264 on a small PC, a working copy helps"))
    return found


def estimate_minutes(duration_s: float, fps: float) -> dict[str, float]:
    """Rough detection time per profile, in minutes, for one camera."""
    return {name: duration_s * fps / p.stride / p.expected_fps / 60 for name, p in profiles().items()}


def report(name: str, info: dict) -> str:
    lines = [f"{name}  ({info['duration'] / 60:.1f} min, {info['size_bytes'] / 1e6:.0f} MB)"]
    marks = {OK: "  ok  ", WARN: "  !!  ", ERROR: "  XX  "}
    lines += [marks[level] + message for level, message in assess(info)]
    times = estimate_minutes(info["duration"], info["fps"])
    lines.append(
        "  detection time: " + ", ".join(f"{p} " + (f"~{m:.0f} min" if m >= 1 else "<1 min") for p, m in times.items())
    )
    return "\n".join(lines)


def advice(info: dict, profile: str | None = None) -> dict:
    """The same checks for the web interface, in its language: a verdict (ok, warn, error), each finding with a short
    title and what it means for the analysis, the facts, and how long detection may take on this PC's profile."""
    items = []
    w, h, fps = info["width"], info["height"], info["fps"]
    short = min(w, h)

    def add(level, title, text):
        items.append({"level": level, "title": title, "text": text})

    rate = tr(f"{fps:g} frames/s", f"{fps:g} images/s")
    if short < 720:
        add(
            ERROR,
            tr(f"{w} × {h}: too small", f"{w} × {h} : trop petit"),
            tr(
                "The players at the far end would be less than 30 pixels tall: 720p at least, 1080p advised.",
                "Les joueurs au fond feraient moins de 30 pixels : 720p minimum, 1080p conseillé.",
            ),
        )
    elif short < 1080:
        add(
            OK,
            f"{w} × {h} (720p)",
            tr(
                "Enough for the players on a small pitch; the ball is small at the far end and shirt numbers cannot "
                "be read. 1080p or more is recommended.",
                "Suffisant pour les joueurs sur un petit terrain ; le ballon est petit au fond et les numéros de "
                "maillot ne se lisent pas. 1080p ou plus est recommandé.",
            ),
        )
    elif short <= 1440:
        add(
            OK,
            f"{w} × {h}",
            tr(
                "Good definition. On a full-size pitch, shirt numbers are read within about 35 m only: 4K reads "
                "them twice as far.",
                "Bonne définition. Sur grand terrain, les numéros de maillot ne se lisent qu’à 35 m environ : la 4K "
                "les lit deux fois plus loin.",
            ),
        )
    else:
        add(
            OK,
            tr(f"{w} × {h}: very large", f"{w} × {h} : très grand"),
            tr(
                "More pixels than the detection uses, so the analysis is slower, but shirt numbers are read on the "
                "full picture: keep it for a full-size pitch. On a small one a 1080p copy is enough (step "
                "`prepare`).",
                "Plus de pixels que la détection n’en utilise, donc une analyse plus lente, mais les numéros de "
                "maillot sont lus sur l’image entière : à garder sur grand terrain. Sur un petit, une copie en "
                "1080p suffit (étape `prepare`).",
            ),
        )
    if fps < 24:
        add(
            ERROR,
            rate,
            tr(
                "Too few: the ball jumps from one frame to the next.",
                "Trop peu : le ballon saute d’une image à l’autre.",
            ),
        )
    elif fps < 48:
        add(
            OK,
            rate,
            tr(
                "Fine for the players. 60 frames/s is recommended: the ball and the shirt numbers stay "
                "sharp, and the players are lost less often.",
                "Bien pour les joueurs. 60 images/s est recommandé : le ballon et les numéros de maillot "
                "restent nets, et on perd moins souvent les joueurs.",
            ),
        )
    else:
        add(OK, rate, tr("Very good for the ball.", "Très bien pour le ballon."))
    if info.get("avg_fps") and abs(info["avg_fps"] - fps) > 0.5:
        add(
            WARN,
            tr("Variable frame rate", "Cadence variable"),
            tr(
                f"{info['avg_fps']:.1f} frames/s on average: a copy at a fixed rate is advised (step `prepare`, "
                f"--fps {round(fps)}).",
                f"{info['avg_fps']:.1f} images/s en moyenne : une copie à cadence fixe est conseillée (étape "
                f"`prepare`, --fps {round(fps)}).",
            ),
        )
    elif slipped(info) >= SLIPPED_FRAMES:
        add(
            WARN,
            tr("Frame times that slip", "Des temps d’image qui glissent"),
            tr(
                f"The file says {info['avg_fps']:.3f} frames/s on average for frames {fps:g} a second apart: by the "
                f"end the boxes would be {slipped(info):.0f} frames late on the picture. A copy at a fixed rate is "
                f"advised (step `prepare`, --fps {round(fps)}).",
                f"Le fichier annonce {info['avg_fps']:.3f} images/s en moyenne pour des images espacées de "
                f"1/{fps:g} s : à la fin, les cadres auraient {slipped(info):.0f} images de retard sur la vidéo. "
                f"Une copie à cadence fixe est conseillée (étape `prepare`, --fps {round(fps)}).",
            ),
        )
    if info.get("bitrate") and fps:
        mbps = f"{info['bitrate'] / 1e6:.1f}"
        if info["bitrate"] / (w * h * fps) < 0.05:
            add(
                WARN,
                tr(f"{mbps} Mbit/s: heavily compressed", f"{mbps.replace('.', ',')} Mbit/s : très compressée"),
                tr(
                    "A fast ball melts into the grass; keep the original if you have it in better quality.",
                    "Un ballon rapide se fond dans le gazon ; garde l’original si tu l’as en meilleure qualité.",
                ),
            )
        else:
            add(OK, tr(f"{mbps} Mbit/s", f"{mbps.replace('.', ',')} Mbit/s"), tr("Enough detail.", "Assez de détails."))
    if info.get("has_audio") is False:
        add(
            OK,
            tr("No sound", "Pas de son"),
            tr(
                "The cameras will be synced on the clock burnt into the picture if there is one; otherwise their "
                "offset has to be given by hand.",
                "Les caméras se caleront sur le chrono incrusté s’il y en a un ; sinon il faudra leur décalage à "
                "la main.",
            ),
        )
    if info.get("hdr"):
        add(
            WARN,
            tr("HDR picture", "Image HDR"),
            tr(
                "Filmed with a phone in high dynamic range? Read as it is, the picture is pale and the shirt "
                "colours change with the light, so the teams are told apart less well. A copy in ordinary colours "
                "is advised (step `prepare`).",
                "Filmée au téléphone en HDR ? Lue telle quelle, l’image est délavée et la couleur des maillots "
                "change avec la lumière : les équipes se distinguent moins bien. Une copie en couleurs normales "
                "est conseillée (étape `prepare`).",
            ),
        )
    if info.get("rotation"):
        add(
            WARN,
            tr(f"Rotated by {info['rotation']}°", f"Tournée de {info['rotation']}°"),
            tr(
                "Filmed with a phone? A copy put upright is advised (step `prepare`).",
                "Filmée au téléphone ? Une copie remise droite est conseillée (étape `prepare`).",
            ),
        )
    levels = {i["level"] for i in items}
    verdict = ERROR if ERROR in levels else WARN if WARN in levels else OK
    minutes = estimate_minutes(info["duration"], fps) if fps else {}
    return {
        "verdict": verdict,
        "items": items,
        "duration_s": round(info["duration"], 1),
        "width": w,
        "height": h,
        "fps": round(fps, 2),
        "has_audio": info.get("has_audio"),
        "size_mb": round(info.get("size_bytes", 0) / 1e6, 1),
        "detect_minutes": round(minutes[profile], 1) if profile in minutes else None,
    }
