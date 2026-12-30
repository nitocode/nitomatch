"""Phase 3 — coaching: why each point was won or lost, and feedback on
strokes, positioning, movement and posture for every player and pair.

Rule based and explainable, like the rest of the analysis: every measure is
compared with a threshold of knowledge/coaching.yaml (built from
positioning.yaml and shots.yaml) and explained with its FR / EN templates.
Each feedback item lists the moments of the video it is based on, so it can
be checked.

Measures (court metres, seconds):
  * strokes: depth at which the opponents intercept a lift, height over the
    net of net shots and short serves, overhead contact height (3D flights),
    share of lifted shuttles;
  * points: winner / forced / unforced error, uncovered area, formation of the
    defending pair, short lift or loose net shot before the attack, late start;
  * movement: first step after the opponent's hit, distance to the base
    (singles), rotations and partner spacing (doubles);
  * posture, from the pose keypoints around the opponent's hit: hip lowering
    against the player's own standing height (in metres through the 3D camera,
    so the 2D perspective does not bias it, unlike a 2D knee angle), distance
    between the ankles on the floor, split-step (rise of the feet just before
    the hit), racket up at the net;
  * tactics (tactics.py): return of serve, who lifts first, what is done with a
    high shuttle, where the pair stands to serve, receive, attack and defend.

On top of the items: a game plan per side (the opponents' weaknesses turned into
what to play against them) and a level per player (beginner / intermediate /
advanced), estimated from the measures, which picks the advice that fits. The
advice of the other levels is kept in the report, so the app can switch.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field

import numpy as np
import yaml
from scipy.ndimage import median_filter

from .analysis import Analysis, fill_gaps
from .camera import Camera
from .config import KNOWLEDGE_DIR
from .court import COURT_LENGTH, COURT_WIDTH, NET_Y, SINGLES_INSET
from .detect import L_ANK, L_HIP, L_SHO, R_ANK, R_HIP, R_SHO
from .events import Hit, Rally
from .i18n import shot_label
from .tactics import LEVELS, Tactics

LANGS = ("fr", "en")
L_WRI, R_WRI = 9, 10
LIFTS = {"lift", "clear"}  # lifted in the rally (serves are judged apart)
DEFENCE_TRIGGER = LIFTS | {"serve_long"}
ATTACKS = {"smash", "drop", "net_kill"}
NET_PLAY = {"net_shot", "push", "block"}
SPEED_SHOTS = {"smash", "drive", "net_kill", "clear"}
CONF_FACTOR = {"high": 1.0, "medium": 0.8, "low": 0.4}
FRONT_NET_M = 2.2  # closer than this to the net: at the net, whatever the formation


def load_knowledge() -> dict:
    """Read at every analysis, so edits of the YAML apply without a restart."""
    with open(KNOWLEDGE_DIR / "coaching.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ------------------------------------------------------------------ texts
@dataclass
class Num:
    """A number formatted per language: 0,45 m / 0.45 m, 45 % / 45%."""

    v: float
    unit: str = "m"
    nd: int = 2

    def fmt(self, lang: str) -> str:
        if self.unit == "%":
            return f"{round(self.v * 100)} %" if lang == "fr" else f"{round(self.v * 100)}%"
        if self.unit == "cm":
            if self.v < 0.05:  # within the measurement error
                return "moins de 5 cm" if lang == "fr" else "less than 5 cm"
            return f"{round(self.v * 100)} cm"
        s = f"{self.v:.{self.nd}f}"
        if lang == "fr":
            s = s.replace(".", ",")
        return f"{s} {self.unit}" if self.unit else s


class _Fmt(string.Formatter):
    def get_value(self, key, args, kwargs):
        return kwargs.get(key, "{" + str(key) + "}")


_FMT = _Fmt()


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


_ELISION = re.compile(r"\b([Dd])e (?=[AEIOUYÀÂÉÈÊÎÔÛ])")


def _elide(s: str) -> str:
    """French elision before a name starting with a vowel: « de Arjun » -> « d'Arjun »."""
    return _ELISION.sub(lambda m: m.group(1) + "’", s)


@dataclass
class Item:
    """One piece of feedback for a player (pid) or a pair (side)."""

    id: str
    kind: str  # tip | good
    side: int
    pid: int = -1
    title: dict = field(default_factory=dict)
    text: dict = field(default_factory=dict)
    advice: dict | None = None
    confidence: str = "medium"
    score: float = 0.0
    value: float | None = None
    evidence: list[float] = field(default_factory=list)  # moments (s)
    rule: str = ""  # key in the knowledge base (the id may be more specific)
    variant: str | None = None  # which of the rule's cases (close / deep, front / rear...)
    params: dict = field(default_factory=dict)  # what filled the text, for the advice and the game plan
    advice_levels: dict | None = None  # the advice per level, when it differs

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "side": self.side,
            "pid": self.pid,
            "title": self.title,
            "text": self.text,
            "advice": self.advice,
            "advice_levels": self.advice_levels,
            "confidence": self.confidence,
            "score": round(self.score, 2),
            "value": None if self.value is None else round(float(self.value), 3),
            "evidence": [round(float(t), 2) for t in sorted(set(self.evidence))[:8]],
        }


def _nanmed(v) -> float:
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else float("nan")


# ------------------------------------------------------------------ coach
class Coach(Tactics):
    def __init__(
        self, analysis: Analysis, rallies: list[Rally] | None, camera: Camera | None = None, kb: dict | None = None
    ):
        self.a = analysis
        self.rallies = [r for r in (rallies or [])]
        self.kb = kb or load_knowledge()
        self.th = self.kb["thresholds"]
        self.fps = analysis.fps
        self.n = analysis.n_frames
        self.doubles = analysis.mode == "doubles"
        self.cam = camera or analysis.camera or Camera.calibrate(analysis.court, analysis.width, analysis.height)
        self.players = {p.pid: p for p in analysis.players}
        # playing time: inside rallies (the whole video when the shuttle is not tracked)
        self.in_rally = np.zeros(self.n, bool) if rallies is not None else np.ones(self.n, bool)
        for r in self.rallies:
            self.in_rally[r.start : min(self.n, r.end + 1)] = True
        self._posture()

    # ----------------------------------------------------------- helpers
    def say(self, node: dict, **params) -> dict:
        out = {}
        for lang in LANGS:
            vals = {}
            for k, v in params.items():
                if isinstance(v, Num):
                    vals[k] = v.fmt(lang)
                elif isinstance(v, dict):
                    vals[k] = v.get(lang, "")
                else:
                    vals[k] = str(v)
            txt = _cap(_FMT.format(node[lang], **vals))
            out[lang] = _elide(txt) if lang == "fr" else txt
        return out

    def word(self, *path) -> dict:
        node = self.kb["words"]
        for k in path:
            node = node[k]
        return node

    def shot(self, s: str, upper: bool = False) -> dict:
        if not s or s == "unknown":
            w = self.word("unknown_shot")
            return {k: v.upper() for k, v in w.items()} if upper else w
        return {lang: (shot_label(s, lang) if upper else shot_label(s, lang).lower()) for lang in LANGS}

    def speed_suffix(self, kmh: float) -> dict:
        if kmh <= 0:
            return {lang: "" for lang in LANGS}
        return {lang: self.word("speed")[lang].replace("{v}", str(round(kmh))) for lang in LANGS}

    def name(self, pid: int) -> str:
        return self.players[pid].name if pid in self.players else "?"

    def t(self, f: float) -> float:
        return float(f) / self.fps

    def depth(self, pid: int, f: int) -> float:
        return float(abs(self.players[pid].pos[min(f, self.n - 1), 1] - NET_Y))

    def side_players(self, side: int) -> list[int]:
        return [p.pid for p in self.a.players if p.side == side]

    def formation(self, side: int, f: int) -> int:
        if self.a.formations is None:
            return -1
        return int(self.a.formations[side, min(max(f, 0), self.n - 1)])

    @staticmethod
    def _win(arr: np.ndarray, f0: int, f1: int) -> np.ndarray:
        return arr[max(0, f0) : max(0, f1)]

    # ----------------------------------------------------------- posture
    def _posture(self) -> None:
        """Per-frame posture signals of every player (NaN when not measurable)."""
        n, fps = self.n, self.fps
        self.flex, self.stance, self.rise, self.racket = {}, {}, {}, {}
        for p in self.a.players:
            K = p.kpts.astype(np.float64)
            c = np.nan_to_num(K[:, :, 2])
            ground = np.c_[p.pos, np.zeros(n)]
            head = ground.copy()
            head[:, 2] = 1.0
            ppm = np.linalg.norm(self.cam.project(head) - self.cam.project(ground), axis=1)  # px per vertical metre
            legs = p.observed & (c[:, [L_HIP, R_HIP, L_ANK, R_ANK]] > 0.3).all(1)
            ank_y = K[:, [L_ANK, R_ANK], 1].mean(1)
            hip_y = K[:, [L_HIP, R_HIP], 1].mean(1)
            hip_h = np.where(legs, (ank_y - hip_y) / np.maximum(ppm, 1e-6), np.nan)
            ok = np.isfinite(hip_h)
            ref = float(np.percentile(hip_h[ok], 90)) if ok.sum() > 30 else np.nan
            self.flex[p.pid] = 1.0 - hip_h / ref
            # ankles lie on the floor: the homography gives their true distance
            ank = p.observed & (c[:, [L_ANK, R_ANK]] > 0.3).all(1)
            la = self.a.court.to_court(np.nan_to_num(K[:, L_ANK, :2]))
            ra = self.a.court.to_court(np.nan_to_num(K[:, R_ANK, :2]))
            st = np.linalg.norm(la - ra, axis=1)
            st[~ank] = np.nan
            self.stance[p.pid] = st
            # split-step: the lower foot rises above its rolling baseline
            lower = np.where(ank, np.nan_to_num(K[:, [L_ANK, R_ANK], 1]).max(1), np.nan)
            rise = np.full(n, np.nan)
            if ank.sum() > 30:
                filled = fill_gaps(lower[:, None])[:, 0]
                base = median_filter(filled, size=int(fps) | 1, mode="nearest")
                rise = (base - filled) / np.maximum(p.height_px, 1.0)
                rise[~ank] = np.nan
            self.rise[p.pid] = rise
            # racket up: the highest wrist above the upper third of the torso
            torso = p.observed & (c[:, [L_SHO, R_SHO, L_HIP, R_HIP]] > 0.3).all(1)
            wy = np.where(c[:, [L_WRI, R_WRI]] > 0.3, K[:, [L_WRI, R_WRI], 1], np.nan)
            any_w = np.isfinite(wy).any(1)
            wrist = np.where(any_w, np.where(np.isfinite(wy), wy, np.inf).min(1), np.nan)
            sho_y = K[:, [L_SHO, R_SHO], 1].mean(1)
            thr = sho_y + 0.35 * (hip_y - sho_y)
            up = np.where(torso & any_w, (wrist < thr).astype(np.float64), np.nan)
            self.racket[p.pid] = up

    def _ready(self, pid: int, f: int) -> tuple[float, float, float]:
        """(hip lowering, ankle distance, racket up) just before frame f."""
        w0, w1 = f - max(2, int(0.15 * self.fps)), f + 1
        return (
            _nanmed(self._win(self.flex[pid], w0, w1)),
            _nanmed(self._win(self.stance[pid], w0, w1)),
            _nanmed(self._win(self.racket[pid], w0, w1)),
        )

    def _split(self, pid: int, f: int) -> float:
        """Highest rise of the feet in the split-step window before frame f."""
        w = self._win(self.rise[pid], f - int(0.35 * self.fps), f + int(0.05 * self.fps) + 1)
        w = w[np.isfinite(w)]
        return float(w.max()) if len(w) >= 3 else float("nan")

    def first_step(self, pid: int, f: int, f_end: int) -> float | None:
        """Seconds to move `first_step_m` after frame f, or None (already moving / no move)."""
        p = self.players[pid]
        if p.motion[f] > 1.5:
            return None
        f_end = min(f_end, self.n - 1)
        if f_end <= f + 1:
            return None
        d = np.linalg.norm(p.pos[f + 1 : f_end + 1] - p.pos[f], axis=1)
        idx = np.nonzero(d >= self.th["first_step_m"])[0]
        return None if not len(idx) else float(idx[0] + 1) / self.fps

    # ------------------------------------------------------------ points
    def _out_detail(self, land) -> tuple[str, float]:
        x, y = land
        x0, x1 = (0.0, COURT_WIDTH) if self.doubles else (SINGLES_INSET, COURT_WIDTH - SINGLES_INSET)
        long_ = max(-y, y - COURT_LENGTH, 0.0)
        wide = max(x0 - x, x - x1, 0.0)
        return ("out_long", long_) if long_ >= wide else ("out_side", wide)

    def _pressure(self, hits: list[Hit], k: int) -> list[dict]:
        """Why hits[k] was played under pressure (empty list: no pressure)."""
        th, h = self.th, hits[k]
        out = []
        prev = hits[k - 1] if k > 0 else None
        C = self.kb["points"]["causes"]
        if prev is not None and not prev.inferred:
            if prev.shot in ("smash", "net_kill") or prev.speed_kmh >= th["pressure_kmh"]:
                out.append(
                    self._cause(
                        "pressure_attack",
                        C,
                        -1,
                        prev.pid,
                        prev.frame,
                        shot=self.shot(prev.label),
                        speed=self.speed_suffix(prev.speed_kmh),
                        player=self.name(prev.pid),
                    )
                )
            gap = (h.frame - prev.frame) / self.fps
            if gap < th["pressure_gap_s"] and not h.inferred:
                out.append(self._cause("pressure_rushed", C, -1, h.pid, h.frame, time=Num(gap, "s", 2)))
        if not h.inferred:
            v = float(self.players[h.pid].motion[h.frame])
            if v >= th["pressure_speed_ms"]:
                out.append(
                    self._cause(
                        "pressure_stretched", C, -1, h.pid, h.frame, player=self.name(h.pid), speed=Num(v, "m/s", 1)
                    )
                )
        return out

    def _cause(self, cid: str, C: dict, against: int, pid: int, f: int, **params) -> dict:
        node = C[cid]
        d = {"id": cid, "against": against, "pid": pid, "t": round(self.t(f), 2), "text": self.say(node, **params)}
        if "hud" in node:
            d["hud"] = self.say(node["hud"], **params)
        return d

    def _attack_context(self, r: Rally, k_atk: int, W: int, L: int) -> list[dict]:
        """Causes on the losing side around the winning side's attack hits[k_atk]."""
        th, C = self.th, self.kb["points"]["causes"]
        hits = r.hits
        atk = hits[k_atk]
        out = []
        setup = hits[k_atk - 1] if k_atk > 0 else None
        if setup is not None and setup.side == L and not setup.inferred:
            if setup.shot in LIFTS and 0 <= setup.target_depth < th["lift_short_m"] and atk.shot in ATTACKS:
                out.append(
                    self._cause(
                        "short_lift",
                        C,
                        L,
                        setup.pid,
                        setup.frame,
                        player=self.name(setup.pid),
                        dist=Num(setup.target_depth, "m", 1),
                    )
                )
            if (
                (setup.shot in NET_PLAY or setup.shot == "serve_short")
                and setup.net_clear_m is not None
                and setup.net_clear_m > th["net_high_m"]
                and atk.shot in ATTACKS | {"push", "drive"}
            ):
                out.append(
                    self._cause(
                        "high_net",
                        C,
                        L,
                        setup.pid,
                        setup.frame,
                        shot=self.shot(setup.label),
                        player=self.name(setup.pid),
                        dist=Num(setup.net_clear_m, "cm"),
                    )
                )
        if self.doubles and atk.shot == "smash" and self.formation(L, atk.frame) == 1:
            out.append(
                self._cause(
                    "wrong_formation",
                    C,
                    L,
                    -1,
                    atk.frame,
                    team=self.a.team_names[L],
                    formation=self.word("formation", "front_back"),
                )
            )
        return out

    def explain(self, r: Rally) -> dict | None:
        if r.winner_side < 0 or not r.hits:
            return None
        th = self.th
        P, C = self.kb["points"]["outcome"], self.kb["points"]["causes"]
        hits = r.hits
        W, L = r.winner_side, 1 - r.winner_side
        last = hits[-1]
        k_last = len(hits) - 1
        causes: list[dict] = []
        hud_cause = None
        team = self.a.team_names
        reason = r.reason
        conf = "high" if r.confident and not last.inferred else "medium"
        if reason == "manual" and r.auto_winner == W and r.auto_reason in ("winner", "out", "net"):
            reason = r.auto_reason  # the correction confirms the detection: keep its explanation
        params = dict(player=self.name(last.pid), shot=self.shot(last.label), team=team[W], speed="", error="")
        if reason in ("out", "net"):
            params["error"] = self.word(reason)
        if reason == "winner" and last.side == W:
            # an inferred last hit: who hit it and when are guesses
            outcome = "winner_unseen" if last.inferred else "winner"
            if last.shot in SPEED_SHOTS and last.speed_kmh >= 100:
                params["speed"] = self.speed_suffix(last.speed_kmh)
            causes += self._attack_context(r, k_last, W, L)
            if r.landing_court is not None:
                land = np.array(r.landing_court)
                lf = min(max(r.landing_frame, last.frame), self.n - 1)
                defenders = self.side_players(L)
                dists = {pid: float(np.linalg.norm(self.players[pid].pos[lf] - land)) for pid in defenders}
                near = min(dists, key=dists.get)
                d = dists[near]
                between = self._between(defenders, land, lf) if d >= th["open_court_m"] else None
                if between is not None:
                    causes.append(
                        self._cause(
                            "between",
                            C,
                            L,
                            -1,
                            last.frame,
                            a=self.name(between[0]),
                            b=self.name(between[1]),
                            dist=Num(between[2], "m", 1),
                        )
                    )
                elif d >= th["open_court_m"]:
                    causes.append(
                        self._cause("open_court", C, L, near, last.frame, dist=Num(d, "m", 1), player=self.name(near))
                    )
                else:
                    causes.append(
                        self._cause(
                            "defender_beaten",
                            C,
                            -1,
                            near,
                            last.frame,
                            dist=Num(d, "m", 1),
                            player=self.name(near),
                            speed=self.speed_suffix(last.speed_kmh) if last.speed_kmh >= th["pressure_kmh"] else "",
                        )
                    )
                # front court left open against a drop / net shot
                if (
                    self.doubles
                    and abs(land[1] - NET_Y) < 2.5
                    and min(self.depth(pid, last.frame) for pid in defenders) > 3.0
                ):
                    causes.append(self._cause("empty_front", C, L, -1, last.frame, team=team[L], dist=Num(3.0, "m", 0)))
                if (lf - last.frame) / self.fps >= 0.6 and not last.inferred:
                    fs = self.first_step(near, last.frame, lf)
                    if fs is not None and fs > th["first_step_late_s"]:
                        causes.append(
                            self._cause(
                                "late_start", C, L, near, last.frame, player=self.name(near), time=Num(fs, "s", 2)
                            )
                        )
                flex = self._ready(near, last.frame)[0] if not last.inferred else np.nan
                if np.isfinite(flex) and flex < th["flex_low"]:
                    causes.append(
                        self._cause(
                            "upright", C, L, near, last.frame, player=self.name(near), pct=Num(max(flex, 0.0), "%")
                        )
                    )
                if (
                    self.doubles
                    and last.shot == "smash"
                    and not last.inferred
                    and self.depth(near, last.frame) < th["defence_close_m"]
                ):
                    causes.append(
                        self._cause(
                            "defence_close",
                            C,
                            L,
                            near,
                            last.frame,
                            player=self.name(near),
                            dist=Num(self.depth(near, last.frame), "m", 1),
                        )
                    )
        elif reason in ("out", "net") and last.side == L:
            if len(hits) == 1:
                outcome = "service_fault"
            else:
                press = self._pressure(hits, k_last)
                outcome = "forced_error" if press else "unforced_error"
                if hits[-2].inferred and conf == "high":
                    conf = "medium"  # the previous shot was not seen: the pressure is unknown
                causes += press
                if not press:
                    causes.append(self._cause("unforced", C, L, last.pid, last.frame))
                # the winning side's attack before the error, and what set it up
                if len(hits) >= 2 and hits[-2].side == W and not hits[-2].inferred:
                    causes += self._attack_context(r, k_last - 1, W, L)
            if reason == "out" and r.landing_court is not None:
                cid, d = self._out_detail(r.landing_court)
                if d > 0:
                    causes.append(self._cause(cid, C, L, last.pid, last.frame, dist=Num(d, "m", 2)))
            elif reason == "net" and last.net_clear_m is not None and last.net_clear_m < 0:
                causes.append(self._cause("net_low", C, L, last.pid, last.frame, dist=Num(-last.net_clear_m, "cm")))
        elif reason == "manual":
            outcome, conf = "manual", "medium"
            if last.side == L and len(hits) >= 2:
                causes += self._pressure(hits, k_last)
                if hits[-2].side == W and not hits[-2].inferred:
                    causes += self._attack_context(r, k_last - 1, W, L)
            elif last.side == W:
                causes += self._attack_context(r, k_last, W, L)
        elif reason == "serve":  # end not seen; the winner is the side serving next
            outcome, conf = "serve", "medium"
            if last.side == W:
                causes += self._attack_context(r, k_last, W, L)
        else:  # undetermined: the end of the rally was not seen
            outcome, conf = "unknown", "low"
            if last.side == W:
                causes += self._attack_context(r, k_last, W, L)
        if last.inferred and outcome != "winner_unseen":
            conf = "low"
        # how the rally started and where the attack changed hands, before the end itself
        start = self._start_causes(r, W, L)
        if any(c["id"] == "return_fault" for c in start):
            causes = [c for c in causes if c["id"] != "unforced"]
        causes = start + self._attack_given_up(r, W, L) + causes
        if len(hits) >= 12:
            causes.append(self._cause("long_rally", C, -1, -1, r.start, shots=len(hits)))
        node = P[outcome if outcome in P else "unknown"]
        headline = self.say(node, **params)
        hud = None
        if "hud" in node:
            hparams = dict(params, shot=self.shot(last.label, upper=True))
            hud = self.say(node["hud"], **hparams)
            hud_cause = next((c for c in causes if "hud" in c and c["against"] == L), None)
            if hud_cause is not None:
                hud = {lang: f"{hud[lang]}  ·  {hud_cause['hud'][lang]}" for lang in LANGS}
        return {
            "rally": r.index,
            "key": str(r.start),
            "t": round(self.t(r.end), 2),
            "start_t": round(self.t(r.start), 2),
            "winner_side": W,
            "loser_side": L,
            "outcome": outcome,
            "decider": last.pid,
            "confidence": conf,
            "headline": headline,
            "hud": hud,
            "causes": causes,
        }

    # ------------------------------------------------------------ items
    def _item(
        self,
        rid: str,
        kind: str,
        side: int,
        pid: int = -1,
        value=None,
        evidence=(),
        samples: int = 0,
        severity: float = 1.0,
        variant: str | None = None,
        **params,
    ) -> Item:
        """`samples` = number of measures behind a median (0 for a count of events): few
        samples lower the confidence. `variant` picks one of the rule's cases."""
        rule = self.kb["rules"][rid]
        conf = rule.get("confidence", "high")
        if samples and samples < self.th["min_samples"]:
            conf = "low"
        elif samples and samples < 2 * self.th["min_samples"] and conf == "high":
            conf = "medium"
        node = (rule.get(f"{kind}_{variant}") if variant else None) or rule[kind]
        params = dict(params, value=value)
        # the advice is chosen in report(), once the player's level is known
        it = Item(
            id=rid,
            kind=kind,
            side=side,
            pid=pid,
            title=rule["title"],
            text=self.say(node, **params),
            confidence=conf,
            evidence=list(evidence),
            rule=rid,
            variant=variant,
            params=params,
        )
        it.value = value.v if isinstance(value, Num) else (float(value) if isinstance(value, (int, float)) else None)
        it.score = float(rule.get("weight", 1)) * CONF_FACTOR[conf] * float(np.clip(severity, 0.5, 2.0))
        return it

    def _theme(self, it: Item) -> str:
        """Items of the same theme say similar things: a summary keeps the strongest one."""
        rule = self.kb["rules"][it.rule]
        if it.rule == "loss_pattern":
            return rule.get("themes", {}).get(it.id.split(".", 1)[-1], it.id)
        return rule.get("theme", it.id)

    def _judge(
        self,
        rid: str,
        side: int,
        pid: int,
        v: float,
        lo_bad: float | None,
        hi_bad: float | None,
        good_lo: float | None,
        good_hi: float | None,
        unit: str,
        nd: int,
        evidence,
        samples: int,
        **params,
    ) -> Item | None:
        """tip when v is beyond a bad threshold, good when inside the good range."""
        if not np.isfinite(v):
            return None
        val = Num(v, unit, nd)
        rule = self.kb["rules"][rid]
        if "tip" in rule and ((hi_bad is not None and v > hi_bad) or (lo_bad is not None and v < lo_bad)):
            ref = hi_bad if hi_bad is not None and v > hi_bad else lo_bad
            sev = 1.0 + abs(v - ref) / max(abs(ref), 1e-6)
            return self._item(rid, "tip", side, pid, val, evidence, samples, sev, **params)
        if "good" in rule and (good_lo is None or v >= good_lo) and (good_hi is None or v <= good_hi):
            return self._item(rid, "good", side, pid, val, (), samples, **params)
        return None

    def _player(self, pid: int, points: list[dict]) -> tuple[dict, list[Item]]:
        th = self.th
        p = self.players[pid]
        side = p.side
        items: list[Item] = []
        m: dict = {}
        all_hits = [h for r in self.rallies for h in r.hits]
        mine = [h for h in all_hits if h.pid == pid and not h.inferred]
        ms = th["min_samples"]
        # ---- strokes
        lifts = [h for h in mine if h.shot in LIFTS and h.target_depth >= 0]
        if len(lifts) >= 3:
            v = _nanmed([h.target_depth for h in lifts])
            bad = [h for h in lifts if h.target_depth < th["lift_short_m"]]
            m["lift_depth_m"] = round(v, 2)
            share = len(bad) / len(lifts)
            if v < th["lift_short_m"] or share >= 0.4:
                items.append(
                    self._item(
                        "lift_depth",
                        "tip",
                        side,
                        pid,
                        Num(v, "m", 1),
                        [self.t(h.frame) for h in bad],
                        len(lifts),
                        1 + share,
                        bad=len(bad),
                        n=len(lifts),
                    )
                )
            elif v >= th["lift_good_m"] and share < 0.2:
                items.append(
                    self._item(
                        "lift_depth", "good", side, pid, Num(v, "m", 1), (), len(lifts), bad=len(bad), n=len(lifts)
                    )
                )
        net = [h for h in mine if h.shot in NET_PLAY and h.flight_ok and h.net_clear_m is not None]
        if len(net) >= 2:
            v = _nanmed([h.net_clear_m for h in net])
            m["net_clear_m"] = round(v, 2)
            it = self._judge(
                "net_tight",
                side,
                pid,
                v,
                None,
                th["net_high_m"],
                None,
                th["net_tight_m"],
                "cm",
                0,
                [self.t(h.frame) for h in net if h.net_clear_m > th["net_high_m"]],
                len(net),
            )
            items += [it] if it else []
        serves = [h for h in mine if h.shot == "serve_short" and h.flight_ok and h.net_clear_m is not None]
        if len(serves) >= 2:
            v = _nanmed([h.net_clear_m for h in serves])
            m["serve_clear_m"] = round(v, 2)
            it = self._judge(
                "serve_tight",
                side,
                pid,
                v,
                None,
                th["serve_high_m"],
                None,
                th["serve_tight_m"],
                "cm",
                0,
                [self.t(h.frame) for h in serves if h.net_clear_m > th["serve_high_m"]],
                len(serves),
            )
            items += [it] if it else []
        over = [h for h in mine if h.contact == "overhead" and h.flight_ok and h.contact_z > 0]
        if len(over) >= 2:
            v = _nanmed([h.contact_z for h in over])
            m["overhead_contact_m"] = round(v, 2)
            it = self._judge(
                "overhead_height",
                side,
                pid,
                v,
                th["overhead_low_m"],
                None,
                th["overhead_good_m"],
                None,
                "m",
                2,
                [self.t(h.frame) for h in over if h.contact_z < th["overhead_low_m"]],
                len(over),
            )
            items += [it] if it else []
        rally_shots = [h for h in mine if not h.serve and h.shot != "unknown"]
        if len(rally_shots) >= 6:
            up = [h for h in rally_shots if h.shot in LIFTS]
            v = len(up) / len(rally_shots)
            m["lifts_share"] = round(v, 2)
            it = self._judge(
                "lifts_share",
                side,
                pid,
                v,
                None,
                th["lifts_share_high"],
                None,
                th["lifts_share_good"],
                "%",
                0,
                [self.t(h.frame) for h in up],
                len(rally_shots),
            )
            items += [it] if it else []
        smashes = [h.speed_kmh for h in mine if h.shot == "smash" and h.speed_kmh > 0]
        if smashes:
            m["smash_max_kmh"] = round(max(smashes), 0)
            if len(smashes) >= 2 and max(smashes) >= 200:
                items.append(
                    self._item(
                        "smash_power", "good", side, pid, Num(max(smashes), "km/h", 0), (), len(smashes), n=len(smashes)
                    )
                )
        # ---- points ended by this player
        ended = [pt for pt in points if pt["decider"] == pid and pt["outcome"] != "unknown"]
        winners = [pt for pt in ended if pt["outcome"] == "winner"]
        unforced = [pt for pt in ended if pt["outcome"] in ("unforced_error", "service_fault")]
        forced = [pt for pt in ended if pt["outcome"] == "forced_error"]
        m.update(winners=len(winners), unforced=len(unforced), forced=len(forced))
        if len(mine) >= 8:
            m["error_rate"] = round(len(unforced) / len(mine), 3)
        if len(unforced) >= 2 and len(unforced) >= th["errors_share_high"] * len(ended):
            reasons = {r.index: r.reason for r in self.rallies}
            how = [reasons.get(pt["rally"]) for pt in unforced]
            detail = {lang: "" for lang in LANGS}
            for reason in ("net", "out"):  # most of them the same way: say which
                if 2 * how.count(reason) > len(unforced):
                    detail = {
                        lang: self.word("including")[lang].replace(
                            "{v}", f"{how.count(reason)} {self.word(reason)[lang]}"
                        )
                        for lang in LANGS
                    }
            items.append(
                self._item(
                    "errors",
                    "tip",
                    side,
                    pid,
                    len(unforced),
                    [pt["t"] for pt in unforced],
                    0,
                    1 + len(unforced) / 4,
                    n=len(ended),
                    detail=detail,
                )
            )
        if len(winners) >= 2:
            kinds: dict[str, int] = {}
            for pt in winners:
                s = next(h.label for r in self.rallies if r.index == pt["rally"] for h in r.hits[-1:])
                kinds[s] = kinds.get(s, 0) + 1
            kinds.pop("unknown", None)
            detail = {lang: "" for lang in LANGS}
            if kinds:
                top = max(kinds, key=kinds.get)
                detail = {
                    lang: self.word("including")[lang].replace("{v}", f"{kinds[top]} × {self.shot(top)[lang]}")
                    for lang in LANGS
                }
            items.append(self._item("winners", "good", side, pid, len(winners), (), 0, detail=detail))
        # ---- posture and movement at the opponent's hits
        opp = [h for h in all_hits if h.side != side and not h.inferred and p.observed[h.frame]]
        ready = np.array([self._ready(pid, h.frame) for h in opp]) if opp else np.zeros((0, 3))
        if len(opp) >= ms:
            flex = ready[:, 0]
            v = _nanmed(flex)
            if np.isfinite(v):
                m["hip_lowering"] = round(v, 3)
                worst = [
                    self.t(opp[i].frame)
                    for i in np.argsort(np.nan_to_num(flex, nan=9))[:5]
                    if np.isfinite(flex[i]) and flex[i] < th["flex_low"]
                ]
                it = self._judge(
                    "ready_stance",
                    side,
                    pid,
                    v,
                    th["flex_low"],
                    None,
                    th["flex_good"],
                    None,
                    "%",
                    0,
                    worst,
                    int(np.isfinite(flex).sum()),
                )
                items += [it] if it else []
            st = ready[:, 1]
            v = _nanmed(st)
            if np.isfinite(v):
                m["stance_m"] = round(v, 2)
                it = self._judge(
                    "stance_width",
                    side,
                    pid,
                    v,
                    th["stance_narrow_m"],
                    None,
                    th["stance_good_m"],
                    None,
                    "m",
                    2,
                    [self.t(opp[i].frame) for i in range(len(opp)) if st[i] < th["stance_narrow_m"]],
                    int(np.isfinite(st).sum()),
                )
                items += [it] if it else []
            hop = np.array([self._split(pid, h.frame) for h in opp])
            ok = np.isfinite(hop)
            if ok.sum() >= ms:
                v = float(np.mean(hop[ok] >= th["split_hop"]))
                m["split_step_rate"] = round(v, 2)
                it = self._judge(
                    "split_step", side, pid, v, th["split_low"], None, 0.5, None, "%", 0, (), int(ok.sum())
                )
                items += [it] if it else []
            if self.doubles:
                # in side-by-side defence the racket is low on purpose: only the front player
                # of a front / back pair, or a player right at the net, is expected to hold it up
                mate = next(q for q in self.side_players(side) if q != pid)

                def in_front(f: int) -> bool:
                    d = self.depth(pid, f)
                    return d < FRONT_NET_M or (d < 3.0 and self.formation(side, f) == 1 and d < self.depth(mate, f))

                front = [i for i, h in enumerate(opp) if in_front(h.frame) and np.isfinite(ready[i, 2])]
                if len(front) >= 3:
                    v = float(np.mean(ready[front, 2]))
                    m["racket_up_rate"] = round(v, 2)
                    it = self._judge(
                        "racket_up",
                        side,
                        pid,
                        v,
                        th["racket_low"],
                        None,
                        th["racket_good"],
                        None,
                        "%",
                        0,
                        [self.t(opp[i].frame) for i in front if ready[i, 2] < 0.5],
                        len(front),
                        low=Num(1 - v, "%"),
                    )
                    items += [it] if it else []
            else:
                # the base of the half the player is in (they change ends between games)
                base = [np.array([COURT_WIDTH / 2, NET_Y + (-3.3 if p.pos[h.frame][1] < NET_Y else 3.3)]) for h in opp]
                dist = [float(np.linalg.norm(p.pos[h.frame] - b)) for h, b in zip(opp, base)]
                v = _nanmed(dist)
                m["base_dist_m"] = round(v, 2)
                it = self._judge(
                    "base_recovery",
                    side,
                    pid,
                    v,
                    None,
                    th["base_far_m"],
                    None,
                    th["base_good_m"],
                    "m",
                    1,
                    [self.t(opp[i].frame) for i in range(len(opp)) if dist[i] > th["base_far_m"]],
                    len(opp),
                )
                items += [it] if it else []
        # first step: only when this player plays the next shot
        steps, step_t = [], []
        for r in self.rallies:
            for h, nx in zip(r.hits, r.hits[1:]):
                # a high shuttle leaves time to wait: only shots that do not go up, and
                # only when the player had to move to reach it
                if (
                    nx.pid == pid
                    and not nx.inferred
                    and not h.inferred
                    and h.side != side
                    and h.direction != "up"
                    and h.shot not in DEFENCE_TRIGGER
                    and np.linalg.norm(p.pos[nx.frame] - p.pos[h.frame]) >= 0.8
                ):
                    fs = self.first_step(pid, h.frame, nx.frame)
                    if fs is not None:
                        steps.append(fs)
                        step_t.append(self.t(h.frame))
        if len(steps) >= 3:
            v = _nanmed(steps)
            m["first_step_s"] = round(v, 2)
            it = self._judge(
                "first_step",
                side,
                pid,
                v,
                None,
                th["first_step_late_s"],
                None,
                th["first_step_good_s"],
                "s",
                2,
                [t for t, s in zip(step_t, steps) if s > th["first_step_late_s"]],
                len(steps),
            )
            items += [it] if it else []
        tm, titems = self._tactics_player(pid)
        m.update(tm)
        return m, items + titems

    def _team(self, side: int, points: list[dict]) -> tuple[dict, list[Item]]:
        th, fps = self.th, self.fps
        items: list[Item] = []
        m: dict = {}
        ms = th["min_samples"]
        if self.doubles and self.a.formations is not None:
            f_ok = self.a.formations[side]
            # after lifting: side by side when the opponents hit
            ok_n, bad_t, n = 0, [], 0
            att_ok, att_bad, att_n = 0, [], 0
            for r in self.rallies:
                for h, nx in zip(r.hits, r.hits[1:] + [None]):
                    if h.side != side or h.inferred:
                        continue
                    if (
                        h.shot in DEFENCE_TRIGGER
                        and nx is not None
                        and not nx.inferred
                        and (nx.frame - h.frame) / fps >= 0.6
                    ):
                        n += 1
                        w = self._win(f_ok, nx.frame - int(0.2 * fps), nx.frame + int(0.1 * fps) + 1)
                        if (w == 2).any():
                            ok_n += 1
                        else:
                            bad_t.append(self.t(nx.frame))
                    if h.shot in ("smash", "drop") and (r.end - h.frame) / fps >= 1.2:
                        att_n += 1
                        w = self._win(f_ok, h.frame, h.frame + int(1.2 * fps) + 1)
                        if (w == 1).any():
                            att_ok += 1
                        else:
                            att_bad.append(self.t(h.frame))
            if n >= ms:
                v = ok_n / n
                m["rotation_defence"] = round(v, 2)
                it = self._judge(
                    "rotation_defence",
                    side,
                    -1,
                    v,
                    th["rotation_low"],
                    None,
                    th["rotation_good"],
                    None,
                    "%",
                    0,
                    bad_t,
                    n,
                    bad=n - ok_n,
                    n=n,
                )
                items += [it] if it else []
            if att_n >= ms:
                v = att_ok / att_n
                m["rotation_attack"] = round(v, 2)
                it = self._judge(
                    "rotation_attack",
                    side,
                    -1,
                    v,
                    th["rotation_low"],
                    None,
                    th["rotation_good"],
                    None,
                    "%",
                    0,
                    att_bad,
                    att_n,
                    bad=att_n - att_ok,
                    n=att_n,
                )
                items += [it] if it else []
            a, b = [self.players[pid] for pid in self.side_players(side)]
            dist = np.linalg.norm(a.pos - b.pos, axis=1)
            live = self.in_rally
            if live.sum() > 3 * fps:
                close = (dist < th["overlap_m"]) & live
                v = float(close.sum() / live.sum())
                m["overlap_share"] = round(v, 3)
                starts = np.nonzero(np.diff(close.astype(np.int8)) == 1)[0]
                ev = [self.t(f) for f in starts if close[f + 1 : f + 1 + int(0.5 * fps)].all()]
                it = self._judge(
                    "partner_overlap",
                    side,
                    -1,
                    v,
                    None,
                    th["overlap_high"],
                    None,
                    th["overlap_good"],
                    "%",
                    0,
                    ev,
                    int(live.sum() / fps),
                )
                items += [it] if it else []
                sbs = (f_ok == 2) & live
                if sbs.sum() > 2 * fps:
                    gap = (dist > th["middle_gap_m"]) & sbs
                    v = float(gap.sum() / sbs.sum())
                    m["middle_gap_share"] = round(v, 3)
                    if v > th["middle_gap_high"]:
                        starts = np.nonzero(np.diff(gap.astype(np.int8)) == 1)[0]
                        items.append(
                            self._item(
                                "middle_gap",
                                "tip",
                                side,
                                -1,
                                Num(v, "%"),
                                [self.t(f) for f in starts],
                                int(sbs.sum() / fps),
                                1 + v,
                            )
                        )
        # recurring reasons of lost points
        counts: dict[str, list[float]] = {}
        for pt in points:
            if pt["loser_side"] != side:
                continue
            for c in pt["causes"]:
                if c["against"] == side and c["id"] in self.kb["rules"]["loss_pattern"]["causes"]:
                    counts.setdefault(c["id"], []).append(pt["t"])
        rule = self.kb["rules"]["loss_pattern"]
        for cid, ts in counts.items():
            if len(ts) >= 2:
                items.append(
                    self._item(
                        "loss_pattern",
                        "tip",
                        side,
                        -1,
                        len(ts),
                        ts,
                        0,
                        len(ts) / 2,
                        variant=cid,
                        cause=rule["causes"][cid],
                    )
                )
                items[-1].id = f"loss_pattern.{cid}"
        tm, titems = self._tactics_team(side, points)
        m.update(tm)
        return m, items + titems

    # ------------------------------------------------------------ report
    def report(self) -> dict:
        points = [pt for pt in (self.explain(r) for r in self.rallies) if pt is not None]
        rules, cfg = self.kb["rules"], self.kb["levels"]
        players, all_items, levels = {}, [], {}
        for p in self.a.players:
            metrics, items = self._player(p.pid, points)
            levels[p.pid] = self._level(metrics)
            players[p.pid] = {"metrics": metrics, "items": items}
            all_items += items
        team_items = {}
        for side in (0, 1):
            team_items[side] = self._team(side, points)
            all_items += team_items[side][1]
        # the advice that fits: the player's level, or the pair's for what concerns both
        lo, hi = cfg["cut"]
        team_level = {}
        for side in (0, 1):
            scores = [levels[pid]["score"] for pid in self.side_players(side) if levels[pid]]
            mean = float(np.mean(scores)) if scores else None
            team_level[side] = cfg["default"] if mean is None else LEVELS[0 if mean < lo else 1 if mean < hi else 2]
        for it in all_items:
            if it.kind == "tip":
                lv = levels.get(it.pid)
                level = lv["value"] if lv else team_level[it.side] if it.pid < 0 else cfg["default"]
                it.advice, it.advice_levels = self._advice(rules[it.rule], level, it.variant, it.params)
        for p in self.a.players:
            lv = levels[p.pid]
            players[p.pid] = {
                "metrics": players[p.pid]["metrics"],
                # estimated: measured on this video; otherwise the default level (too few measures)
                "level": {
                    "value": lv["value"] if lv else cfg["default"],
                    "estimated": lv is not None,
                    "score": lv["score"] if lv else None,
                },
                "items": [it.to_json() for it in players[p.pid]["items"]],
            }
        teams = []
        for side in (0, 1):
            metrics, items = team_items[side]
            mine = [it for it in all_items if it.side == side]

            def top(kind: str) -> list[Item]:
                out, seen = [], set()
                # fragile measures stay in the player cards, not in the pair's summary;
                # one item per theme, so the three priorities are three different things
                cands = [it for it in mine if it.kind == kind and it.confidence != "low"]
                # a counted loss pattern gives way to the rule that says the same about a player
                ruled = {self._theme(it) for it in cands if it.rule != "loss_pattern"}
                for it in sorted(cands, key=lambda it: -it.score):
                    theme = self._theme(it)
                    if theme not in seen and not (it.rule == "loss_pattern" and theme in ruled):
                        out.append(it)
                        seen.add(theme)
                return out[:3]

            tips, goods = top("tip"), top("good")
            won = [pt for pt in points if pt["winner_side"] == side]
            lost = [pt for pt in points if pt["loser_side"] == side]

            def tally(pts):
                out = {"winner": 0, "forced_error": 0, "unforced_error": 0, "unknown": 0}
                for pt in pts:
                    o = pt["outcome"]
                    o = {"service_fault": "unforced_error", "winner_unseen": "winner"}.get(o, o)
                    o = o if o in out else "unknown"
                    out[o] += 1
                return out

            teams.append(
                {
                    "side": side,
                    "name": self.a.team_names[side],
                    "metrics": metrics,
                    "level": team_level[side],
                    "items": [it.to_json() for it in items],
                    "priorities": [it.to_json() for it in tips],
                    "strengths": [it.to_json() for it in goods],
                    "plan": self._plan(side, all_items),
                    "won": tally(won),
                    "lost": tally(lost),
                }
            )
        return {"version": 2, "points": points, "teams": teams, "players": players}


def coach_report(analysis: Analysis, rallies: list[Rally] | None, camera: Camera | None = None) -> dict:
    return Coach(analysis, rallies, camera).report()
