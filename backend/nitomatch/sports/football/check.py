"""Is a video good enough to analyse? Turns the filming guidelines (docs/football.md) into checks."""
from .i18n import tr
from .hardware import PROFILES

OK, WARN, ERROR = "ok", "warn", "error"
FULL_MATCH_S = 50 * 60


def assess(info: dict) -> list[tuple[str, str]]:
    """(level, message) findings for one video, from video.parse_probe() facts."""
    found = []
    w, h, fps = info["width"], info["height"], info["fps"]
    short = min(w, h)

    if short < 720:
        found.append((ERROR, f"{w}x{h}: too small, far players get under ~30 px tall (720p minimum)"))
    elif short < 1080:
        found.append((OK, f"{w}x{h}: fine for players; the ball is tiny on the far side, 1080p is better"))
    elif short <= 1440:
        found.append((OK, f"{w}x{h}: good"))
    else:
        found.append((WARN, f"{w}x{h}: more pixels than the analysis uses, make a 1080p working copy "
                            f"(football prepare)"))

    if fps < 24:
        found.append((ERROR, f"{fps:g} fps: too few images per second, the ball jumps between frames"))
    elif fps < 48:
        found.append((OK, f"{fps:g} fps: fine for players; 50 fps keeps the ball sharper"))
    else:
        found.append((OK, f"{fps:g} fps: good for the ball (the analysis can skip every other frame)"))
    if info.get("avg_fps") and abs(info["avg_fps"] - fps) > 0.5:
        found.append((WARN, f"variable frame rate ({info['avg_fps']:.2f} on average): make a working copy "
                            f"with a fixed rate (football prepare --fps {round(fps)})"))

    if info.get("bitrate") and fps:
        bpp = info["bitrate"] / (w * h * fps)
        mbps = info["bitrate"] / 1e6
        if bpp < 0.05:
            found.append((WARN, f"{mbps:.1f} Mbit/s: heavily compressed, a fast ball smears into the grass"))
        else:
            found.append((OK, f"{mbps:.1f} Mbit/s: enough detail"))
        gb_per_match = info["bitrate"] * FULL_MATCH_S / 8 / 1e9
        if gb_per_match > 6:
            found.append((WARN, f"about {gb_per_match:.0f} GB per 50-minute match: keep the original, analyse a "
                                f"lighter working copy (football prepare)"))

    if not info.get("has_audio"):
        found.append((WARN, "no sound: cameras cannot be synced by the clap; set offset_s by hand in match.yaml"))
    if info.get("rotation"):
        found.append((WARN, f"rotated {info['rotation']} degrees (phone?): make a working copy (football prepare)"))
    if info.get("codec") not in (None, "h264"):
        found.append((OK, f"{info['codec']}: decodes slower than H.264 on a small PC, a working copy helps"))
    return found


def estimate_minutes(duration_s: float, fps: float) -> dict[str, float]:
    """Rough detection time per profile, in minutes, for one camera."""
    return {name: duration_s * fps / p.stride / p.expected_fps / 60 for name, p in PROFILES.items()}


def report(name: str, info: dict) -> str:
    lines = [f"{name}  ({info['duration'] / 60:.1f} min, {info['size_bytes'] / 1e6:.0f} MB)"]
    marks = {OK: "  ok  ", WARN: "  !!  ", ERROR: "  XX  "}
    lines += [marks[level] + message for level, message in assess(info)]
    times = estimate_minutes(info["duration"], info["fps"])
    lines.append("  detection time: " + ", ".join(f"{p} " + (f"~{m:.0f} min" if m >= 1 else "<1 min")
                                                    for p, m in times.items()))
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
        add(ERROR, tr(f"{w} × {h}: too small", f"{w} × {h} : trop petit"),
            tr("The players at the far end would be less than 30 pixels tall: 720p at least, 1080p advised.",
               "Les joueurs au fond feraient moins de 30 pixels : 720p minimum, 1080p conseillé."))
    elif short < 1080:
        add(OK, f"{w} × {h} (720p)",
            tr("Enough for the players; the ball is small at the far end, 1080p would be better.",
               "Suffisant pour les joueurs ; le ballon est petit au fond, 1080p serait mieux."))
    elif short <= 1440:
        add(OK, f"{w} × {h}", tr("Good definition.", "Bonne définition."))
    else:
        add(WARN, tr(f"{w} × {h}: very large", f"{w} × {h} : très grand"),
            tr("More pixels than the analysis uses: it will be slower. A 1080p copy is enough (step `prepare`).",
               "Plus de pixels que l’analyse n’en utilise : elle sera plus lente. Une copie en 1080p suffit "
               "(étape `prepare`)."))
    if fps < 24:
        add(ERROR, rate, tr("Too few: the ball jumps from one frame to the next.",
                            "Trop peu : le ballon saute d’une image à l’autre."))
    elif fps < 48:
        add(OK, rate, tr("Fine for the players; 50 frames/s would keep the ball sharper.",
                         "Bien pour les joueurs ; 50 images/s garderait le ballon plus net."))
    else:
        add(OK, rate, tr("Very good for the ball.", "Très bien pour le ballon."))
    if info.get("avg_fps") and abs(info["avg_fps"] - fps) > 0.5:
        add(WARN, tr("Variable frame rate", "Cadence variable"),
            tr(f"{info['avg_fps']:.1f} frames/s on average: a copy at a fixed rate is advised (step `prepare`, "
               f"--fps {round(fps)}).",
               f"{info['avg_fps']:.1f} images/s en moyenne : une copie à cadence fixe est conseillée (étape "
               f"`prepare`, --fps {round(fps)})."))
    if info.get("bitrate") and fps:
        mbps = f"{info['bitrate'] / 1e6:.1f}"
        if info["bitrate"] / (w * h * fps) < 0.05:
            add(WARN, tr(f"{mbps} Mbit/s: heavily compressed", f"{mbps.replace('.', ',')} Mbit/s : très compressée"),
                tr("A fast ball melts into the grass; keep the original if you have it in better quality.",
                   "Un ballon rapide se fond dans le gazon ; garde l’original si tu l’as en meilleure qualité."))
        else:
            add(OK, tr(f"{mbps} Mbit/s", f"{mbps.replace('.', ',')} Mbit/s"), tr("Enough detail.", "Assez de détails."))
    if info.get("has_audio") is False:
        add(OK, tr("No sound", "Pas de son"),
            tr("The cameras will be synced on the clock burnt into the picture if there is one; otherwise their "
               "offset has to be given by hand.",
               "Les caméras se caleront sur le chrono incrusté s’il y en a un ; sinon il faudra leur décalage à "
               "la main."))
    if info.get("rotation"):
        add(WARN, tr(f"Rotated by {info['rotation']}°", f"Tournée de {info['rotation']}°"),
            tr("Filmed with a phone? A copy put upright is advised (step `prepare`).",
               "Filmée au téléphone ? Une copie remise droite est conseillée (étape `prepare`)."))
    levels = {i["level"] for i in items}
    verdict = ERROR if ERROR in levels else WARN if WARN in levels else OK
    minutes = estimate_minutes(info["duration"], fps) if fps else {}
    return {"verdict": verdict, "items": items, "duration_s": round(info["duration"], 1), "width": w, "height": h,
            "fps": round(fps, 2), "has_audio": info.get("has_audio"),
            "size_mb": round(info.get("size_bytes", 0) / 1e6, 1),
            "detect_minutes": round(minutes[profile], 1) if profile in minutes else None}
