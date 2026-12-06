"""Tactics for the coaching engine: the choices, not the execution.

coach.py judges how a shot was played (depth, height, posture). The rules here judge
what was played, when and from where, the way a coach talks between two points:

  * start of the rally: where the server and the receiver stand (doubles), what is done
    with the return of a low serve, who wins the points on serve, points lost within
    the first four shots;
  * initiative: which side lifts first, what a player does with a high shuttle;
  * placement: drops that travel too far, cross-court smashes, how early the shuttle
    is taken in the front court;
  * doubles positions: depth of the defenders facing a smash, depth of the front
    player while the partner attacks, shuttles landing between the two partners;
  * a game plan: the opponents' weaknesses, turned into what to play against them;
  * a level per player (beginner / intermediate / advanced), estimated from the
    measures, which picks the advice that fits.

Thresholds and texts are in knowledge/coaching.yaml, like the other rules. Most of
these rules count events (two lifted returns out of three), so they speak on short
videos too; their confidence says how much the shot labels they rely on can be trusted.
"""

from __future__ import annotations

import numpy as np

from .court import NET_Y
from .events import Hit, Rally

LEVELS = ("beginner", "intermediate", "advanced")
LIFTS = {"lift", "clear"}
SHORT_LINE_M = 1.98  # short service line, from the net
FRONT_ZONE_M, REAR_ZONE_M = 2.2, 4.6


def _med(v) -> float:
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else float("nan")


class Tactics:
    """Mixin of coach.Coach: uses its helpers (_item, _judge, _cause, say, depth...)."""

    # ----------------------------------------------------------- helpers
    @staticmethod
    def _low_serve(serve: Hit, ret: Hit) -> bool:
        """A serve to the front: said short, or of unknown length but taken near the net."""
        return serve.shot == "serve_short" or (serve.shot != "serve_long" and ret.hitter_depth < 3.5)

    def _returns(self, pid: int) -> list[tuple[Rally, Hit, Hit]]:
        """(rally, serve, return) for the returns of serve this player was seen playing."""
        return [
            (r, r.hits[0], r.hits[1])
            for r in self.rallies
            if len(r.hits) >= 2
            and r.hits[0].serve
            and r.hits[1].pid == pid
            and r.hits[1].side != r.hits[0].side
            and not r.hits[1].inferred
        ]

    def _target_xy(self, r: Rally, k: int) -> np.ndarray | None:
        """Where hits[k] went: where the next player took it, or where it landed."""
        if k + 1 < len(r.hits):
            nx = r.hits[k + 1]
            if nx.inferred:
                return None
            return self.players[nx.pid].pos[min(nx.frame, self.n - 1)]
        return None if r.landing_court is None else np.asarray(r.landing_court, dtype=np.float64)

    def _before_serve(self, serve: Hit) -> int:
        """A frame where server and receiver still stand in position (the time of a serve
        that was not seen is only known to a few tenths of a second)."""
        return max(0, serve.frame - int(0.2 * self.fps))

    # ------------------------------------------------------------ points
    def _between(self, defenders: list[int], land: np.ndarray, f: int) -> tuple[int, int, float] | None:
        """The shuttle fell between the two partners, about as far from each: (a, b, nearest distance)."""
        if len(defenders) != 2:
            return None
        a, b = (self.players[pid].pos[f] for pid in defenders)
        da, db = float(np.linalg.norm(a - land)), float(np.linalg.norm(b - land))
        ab = b - a
        span = float(ab @ ab)
        if span < 1.0:
            return None
        u = float((land - a) @ ab) / span  # 0 at a, 1 at b
        if 0.2 <= u <= 0.8 and abs(da - db) <= self.th["between_m"]:
            return defenders[0], defenders[1], min(da, db)
        return None

    def _start_causes(self, r: Rally, W: int, L: int) -> list[dict]:
        """What the losing side did with the first shots of the rally."""
        C = self.kb["points"]["causes"]
        hits = r.hits
        out: list[dict] = []
        if len(hits) < 2 or not hits[0].serve:
            return out
        serve, ret = hits[0], hits[1]
        if ret.side != L or ret.inferred or ret.side == serve.side:
            return out
        if len(hits) == 2 and r.reason in ("out", "net"):
            out.append(self._cause("return_fault", C, L, ret.pid, ret.frame, player=self.name(ret.pid)))
        elif ret.shot in LIFTS and self._low_serve(serve, ret):
            out.append(self._cause("lifted_return", C, L, ret.pid, ret.frame, player=self.name(ret.pid)))
        return out

    def _attack_given_up(self, r: Rally, W: int, L: int) -> list[dict]:
        """Doubles: in the last shots, the losing side cleared a high shuttle it could attack,
        and the winning side attacked next."""
        if not self.doubles:
            return []
        C = self.kb["points"]["causes"]
        hits = r.hits
        for k in range(max(1, len(hits) - 5), len(hits) - 1):
            prev, h, nx = hits[k - 1], hits[k], hits[k + 1]
            if (
                h.side == L
                and not h.inferred
                and not prev.inferred
                and prev.shot in LIFTS
                and h.contact == "overhead"
                and h.shot in LIFTS
                and nx.side == W
                and nx.shot in ("smash", "drop", "net_kill")
            ):
                return [self._cause("attack_given_up", C, L, h.pid, h.frame, player=self.name(h.pid))]
        return []

    # ----------------------------------------------------------- players
    def _tactics_player(self, pid: int) -> tuple[dict, list]:
        from .coach import Num  # late import: coach.py imports this module

        th = self.th
        p = self.players[pid]
        side = p.side
        m: dict = {}
        items: list = []
        all_hits = [h for r in self.rallies for h in r.hits]
        mine = [h for h in all_hits if h.pid == pid and not h.inferred]

        # ---- return of a low serve: lifted, or played flat / to the net
        returns = self._returns(pid)
        low = [(r, s, h) for r, s, h in returns if self._low_serve(s, h)]
        if len(low) >= 2:
            bad = [h for _, _, h in low if h.shot in LIFTS]
            v = len(bad) / len(low)
            m["return_lift_share"] = round(v, 2)
            if len(bad) >= 2 and v >= th["return_lift_high"]:
                items.append(
                    self._item(
                        "serve_return",
                        "tip",
                        side,
                        pid,
                        Num(v, "%"),
                        [self.t(h.frame) for h in bad],
                        0,
                        1 + v,
                        bad=len(bad),
                        n=len(low),
                    )
                )
            elif len(low) >= 3 and v <= th["return_lift_good"]:
                items.append(
                    self._item("serve_return", "good", side, pid, Num(1 - v, "%"), (), 0, bad=len(bad), n=len(low))
                )
        faults = [
            r for r, _, _ in returns if len(r.hits) == 2 and r.reason in ("out", "net") and r.winner_side == 1 - side
        ]
        if len(faults) >= 2:
            items.append(
                self._item(
                    "return_errors",
                    "tip",
                    side,
                    pid,
                    len(faults),
                    [self.t(r.hits[1].frame) for r in faults],
                    0,
                    1 + len(faults) / 3,
                    n=len(returns),
                )
            )

        # ---- doubles: where the receiver and the server stand
        if self.doubles:
            recv = [
                (self.depth(pid, self._before_serve(s)), self.t(s.frame))
                for _, s, _ in returns
                if p.observed[self._before_serve(s)]
            ]
            if len(recv) >= 2:
                v = _med([d for d, _ in recv])
                m["receive_depth_m"] = round(v, 2)
                it = self._judge(
                    "receive_position",
                    side,
                    pid,
                    v,
                    None,
                    th["receive_far_m"],
                    None,
                    th["receive_good_m"],
                    "m",
                    1,
                    [t for d, t in recv if d > th["receive_far_m"]],
                    0,
                    gap=Num(max(v - SHORT_LINE_M, 0.0), "m", 1),
                )
                items += [it] if it else []
            serves = [r.hits[0] for r in self.rallies if r.hits and r.hits[0].serve and r.hits[0].pid == pid]
            srv = [
                (self.depth(pid, self._before_serve(s)), self.t(s.frame))
                for s in serves
                if p.observed[self._before_serve(s)]
            ]
            if len(srv) >= 2:
                v = _med([d for d, _ in srv])
                m["serve_depth_m"] = round(v, 2)
                it = self._judge(
                    "serve_position",
                    side,
                    pid,
                    v,
                    None,
                    th["serve_far_m"],
                    None,
                    th["serve_good_m"],
                    "m",
                    1,
                    [t for d, t in srv if d > th["serve_far_m"]],
                    0,
                    gap=Num(max(v - SHORT_LINE_M, 0.0), "m", 1),
                )
                items += [it] if it else []

        # ---- a high shuttle: attacked (smash, drop) or cleared back
        high = [
            h
            for r in self.rallies
            for prev, h in zip(r.hits, r.hits[1:])
            if h.pid == pid
            and not h.inferred
            and not prev.inferred
            and prev.side != side
            and prev.shot in LIFTS | {"serve_long"}
            and h.contact == "overhead"
            and h.shot != "unknown"
        ]
        if len(high) >= 2:
            bad = [h for h in high if h.shot in LIFTS]
            v = len(bad) / len(high)
            m["high_attack_share"] = round(1 - v, 2)
            hi, good = (
                (th["clear_share_high"], th["clear_share_good"])
                if self.doubles
                else (th["clear_share_high_singles"], th["clear_share_good_singles"])
            )
            # in singles the clear also builds the rally: a few of them say nothing
            if len(bad) >= 2 and v >= hi and (self.doubles or len(high) >= 5):
                items.append(
                    self._item(
                        "attack_choice",
                        "tip",
                        side,
                        pid,
                        Num(v, "%"),
                        [self.t(h.frame) for h in bad],
                        0,
                        1 + v,
                        bad=len(bad),
                        n=len(high),
                    )
                )
            elif len(high) >= 3 and v <= good:
                items.append(
                    self._item("attack_choice", "good", side, pid, Num(1 - v, "%"), (), 0, bad=len(bad), n=len(high))
                )

        # ---- smashes: straight / middle, or cross-court
        sm = []
        for r in self.rallies:
            for k, h in enumerate(r.hits):
                if h.pid == pid and not h.inferred and h.shot == "smash":
                    tgt = self._target_xy(r, k)
                    if tgt is not None and np.isfinite(tgt).all():
                        sm.append((abs(float(tgt[0]) - float(p.pos[h.frame, 0])), self.t(h.frame)))
        if len(sm) >= 3:
            cross = [t for dx, t in sm if dx >= th["cross_dx_m"]]
            v = len(cross) / len(sm)
            m["smash_cross_share"] = round(v, 2)
            if v >= th["smash_cross_high"]:
                items.append(
                    self._item("smash_cross", "tip", side, pid, Num(v, "%"), cross, 0, 1 + v, bad=len(cross), n=len(sm))
                )

        # ---- drops: how far from the net the opponent takes them
        drops = [
            h
            for r in self.rallies
            for h, nx in zip(r.hits, r.hits[1:])
            if h.pid == pid and not h.inferred and not nx.inferred and h.shot == "drop" and h.target_depth >= 0
        ]
        if len(drops) >= 2:
            v = _med([h.target_depth for h in drops])
            m["drop_depth_m"] = round(v, 2)
            it = self._judge(
                "drop_tight",
                side,
                pid,
                v,
                None,
                th["drop_long_m"],
                None,
                th["drop_good_m"],
                "m",
                1,
                [self.t(h.frame) for h in drops if h.target_depth > th["drop_long_m"]],
                0,
            )
            items += [it] if it else []

        # ---- front court: how high the shuttle is taken (the earlier, the more choices)
        front = [
            h
            for h in mine
            if not h.serve
            and h.flight_ok
            and h.contact_z > 0
            and h.hitter_depth < th["front_zone_m"]
            and h.contact != "overhead"
        ]
        if len(front) >= 3:
            v = _med([h.contact_z for h in front])
            m["front_contact_m"] = round(v, 2)
            it = self._judge(
                "front_contact",
                side,
                pid,
                v,
                th["front_contact_low_m"],
                None,
                th["front_contact_good_m"],
                None,
                "m",
                2,
                [self.t(h.frame) for h in front if h.contact_z < th["front_contact_low_m"]],
                0,
            )
            items += [it] if it else []

        if self.doubles:
            # ---- depth of the defender when the opponents smash (not counted when the pair
            # was caught front / back: that is the rotation rule's business)
            faced = [
                h
                for h in all_hits
                if h.side != side
                and not h.inferred
                and h.shot == "smash"
                and p.observed[h.frame]
                and self.formation(side, h.frame) != 1
            ]
            if len(faced) >= 2:
                d = [self.depth(pid, h.frame) for h in faced]
                v = _med(d)
                m["defence_depth_m"] = round(v, 2)
                lo, hi = th["defence_close_m"], th["defence_deep_m"]
                if v < lo:
                    items.append(
                        self._item(
                            "defence_depth",
                            "tip",
                            side,
                            pid,
                            Num(v, "m", 1),
                            [self.t(h.frame) for h, x in zip(faced, d) if x < lo],
                            0,
                            1 + (lo - v) / lo,
                            variant="close",
                        )
                    )
                elif v > hi:
                    items.append(
                        self._item(
                            "defence_depth",
                            "tip",
                            side,
                            pid,
                            Num(v, "m", 1),
                            [self.t(h.frame) for h, x in zip(faced, d) if x > hi],
                            0,
                            1 + (v - hi) / hi,
                            variant="deep",
                        )
                    )
                elif th["defence_good_m"][0] <= v <= th["defence_good_m"][1]:
                    items.append(self._item("defence_depth", "good", side, pid, Num(v, "m", 1), (), 0))
            # ---- depth of the front player while the partner attacks from the rear court
            fr = []
            for h in all_hits:
                if (
                    h.side == side
                    and h.pid != pid
                    and not h.inferred
                    and h.shot in ("smash", "drop")
                    and h.hitter_depth >= 4.0
                    and p.observed[h.frame]
                    and self.formation(side, h.frame) in (1, -1)
                ):
                    d = self.depth(pid, h.frame)
                    if d < h.hitter_depth - 1.0:
                        fr.append((d, self.t(h.frame)))
            if len(fr) >= 3:
                v = _med([d for d, _ in fr])
                m["front_depth_m"] = round(v, 2)
                lo, hi = th["front_close_m"], th["front_far_m"]
                if v < lo:
                    items.append(
                        self._item(
                            "front_position",
                            "tip",
                            side,
                            pid,
                            Num(v, "m", 1),
                            [t for d, t in fr if d < lo],
                            0,
                            1 + (lo - v) / lo,
                            variant="close",
                        )
                    )
                elif v > hi:
                    items.append(
                        self._item(
                            "front_position",
                            "tip",
                            side,
                            pid,
                            Num(v, "m", 1),
                            [t for d, t in fr if d > hi],
                            0,
                            1 + (v - hi) / hi,
                            variant="deep",
                        )
                    )
                elif th["front_pos_good_m"][0] <= v <= th["front_pos_good_m"][1]:
                    items.append(self._item("front_position", "good", side, pid, Num(v, "m", 1), (), 0))
        return m, items

    # ------------------------------------------------------------- teams
    def _server_side(self, r: Rally) -> int:
        if r.server_side >= 0:
            return r.server_side
        return r.hits[0].side if r.hits and r.hits[0].serve else -1

    def _tactics_team(self, side: int, points: list[dict]) -> tuple[dict, list]:
        from .coach import Num

        th = self.th
        opp = 1 - side
        m: dict = {}
        items: list = []
        decided = [r for r in self.rallies if r.winner_side >= 0 and r.hits]

        # ---- who gives the attack away: the first side to lift in each rally
        firsts = []
        for r in decided:
            if len(r.hits) >= 3:
                h = next((h for h in r.hits[1:] if not h.inferred and h.shot in LIFTS), None)
                if h is not None:
                    firsts.append((r, h))
        if len(firsts) >= 3:
            mine = [(r, h) for r, h in firsts if h.side == side]
            lost = [r for r, _ in mine if r.winner_side != side]
            v = len(mine) / len(firsts)
            m["first_lift_share"] = round(v, 2)
            if len(mine) >= 2 and v >= th["first_lift_high"] and 2 * len(lost) >= len(mine):
                items.append(
                    self._item(
                        "first_lift",
                        "tip",
                        side,
                        -1,
                        Num(v, "%"),
                        [self.t(h.frame) for _, h in mine],
                        0,
                        1 + v,
                        mine=len(mine),
                        n=len(firsts),
                        lost=len(lost),
                    )
                )
            elif v <= th["first_lift_good"]:
                items.append(
                    self._item(
                        "first_lift",
                        "good",
                        side,
                        -1,
                        Num(1 - v, "%"),
                        (),
                        0,
                        opp=len(firsts) - len(mine),
                        n=len(firsts),
                    )
                )
        shots = [
            h
            for r in self.rallies
            for h in r.hits
            if h.side == side and not h.inferred and not h.serve and h.shot != "unknown"
        ]
        if len(shots) >= 6:
            m["lifts_share"] = round(sum(h.shot in LIFTS for h in shots) / len(shots), 2)

        # ---- points won on one's own serve
        served = [r for r in decided if self._server_side(r) == side]
        if len(served) >= th["serve_points_min"]:
            won = sum(r.winner_side == side for r in served)
            v = won / len(served)
            m["serve_win_share"] = round(v, 2)
            if v <= th["serve_win_low"]:
                items.append(
                    self._item(
                        "serve_points",
                        "tip",
                        side,
                        -1,
                        Num(v, "%"),
                        [self.t(r.start) for r in served if r.winner_side != side],
                        0,
                        1 + (th["serve_win_low"] - v),
                        won=won,
                        n=len(served),
                    )
                )
            elif v >= th["serve_win_good"]:
                items.append(self._item("serve_points", "good", side, -1, Num(v, "%"), (), 0, won=won, n=len(served)))

        # ---- points lost within the first four shots (serve, return, third shot)
        lost = [r for r in decided if r.winner_side == opp]
        short = [r for r in lost if len(r.hits) <= 4]
        short_won = [r for r in decided if r.winner_side == side and len(r.hits) <= 4]
        if lost:
            m["short_lost_share"] = round(len(short) / len(lost), 2)
        if (
            len(lost) >= 4
            and len(short) >= 3
            and len(short) >= th["short_lost_high"] * len(lost)
            and len(short) - len(short_won) >= 2
        ):
            items.append(
                self._item(
                    "short_rallies",
                    "tip",
                    side,
                    -1,
                    len(short),
                    [self.t(r.start) for r in short],
                    0,
                    1 + len(short) / len(lost),
                    n=len(lost),
                    won=len(short_won),
                )
            )

        # ---- where the placed winners fall (smashes are the defence's business)
        by_index = {r.index: r for r in self.rallies}
        zones: dict[str, list[float]] = {}
        for pt in points:
            r = by_index.get(pt["rally"])
            if (
                pt["loser_side"] != side
                or pt["outcome"] not in ("winner", "winner_unseen")
                or r is None
                or r.landing_court is None
                or not r.hits
                or r.hits[-1].shot in ("smash", "net_kill")
            ):
                continue
            d = abs(r.landing_court[1] - NET_Y)
            zone = "front" if d < FRONT_ZONE_M else "rear" if d > REAR_ZONE_M else "mid"
            zones.setdefault(zone, []).append(pt["start_t"])
        total = sum(len(ts) for ts in zones.values())
        for zone, ts in zones.items():
            if len(ts) >= 2 and 2 * len(ts) >= total:
                items.append(
                    self._item(
                        "loss_zone",
                        "tip",
                        side,
                        -1,
                        len(ts),
                        ts,
                        0,
                        len(ts) / 2,
                        variant=zone,
                        zone=self.word("zone", zone),
                    )
                )
                items[-1].id = f"loss_zone.{zone}"

        # ---- doubles: one player receives most of the opponents' shots
        if self.doubles:
            recv: dict[int, int] = {}
            for r in self.rallies:
                for h, nx in zip(r.hits, r.hits[1:]):
                    if h.side == opp and nx.side == side and not nx.inferred and not h.serve:
                        recv[nx.pid] = recv.get(nx.pid, 0) + 1
            total = sum(recv.values())
            if total >= th["targeted_min"]:
                pid = max(recv, key=recv.get)
                v = recv[pid] / total
                m["targeted_share"] = round(v, 2)
                if v >= th["targeted_high"]:
                    items.append(
                        self._item(
                            "targeted", "tip", side, -1, Num(v, "%"), (), 0, 1 + v, player=self.name(pid), n=total
                        )
                    )
        return m, items

    # -------------------------------------------------------------- level
    def _level(self, metrics: dict) -> dict | None:
        """Level of a player from the measures that tell levels apart (None: too few)."""
        cfg = self.kb["levels"]
        marks = []
        for key, (a, b) in cfg["marks"].items():
            v = metrics.get(key)
            if v is None:
                continue
            if a < b:  # the higher the better
                marks.append(0 if v < a else 1 if v < b else 2)
            else:  # the lower the better
                marks.append(0 if v > a else 1 if v > b else 2)
        if len(marks) < cfg["min_marks"]:
            return None
        score = float(np.mean(marks))
        lo, hi = cfg["cut"]
        return {
            "value": LEVELS[0 if score < lo else 1 if score < hi else 2],
            "score": round(score, 2),
            "marks": len(marks),
        }

    def _advice(self, rule: dict, level: str, variant: str | None, params: dict) -> tuple[dict | None, dict | None]:
        """(advice for this level, advice of every level or None when the rule has one for all)."""
        node = rule.get(f"advice_{variant}") if variant else None
        if node is None and variant and variant in rule.get("advice_from", {}):
            # this case is another rule's subject: its advice ("rule" or "rule.case")
            rid, _, case = rule["advice_from"][variant].partition(".")
            return self._advice(self.kb["rules"][rid], level, case or None, params)
        node = node or rule.get("advice")
        if not node:
            return None, None
        if "fr" in node:
            return self.say(node, **params), None
        levels = {k: self.say(node[k], **params) for k in LEVELS if k in node}
        return levels.get(level) or next(iter(levels.values())), levels

    # --------------------------------------------------------------- plan
    def _plan(self, side: int, items: list) -> list[dict]:
        """What to play against the other side: its weaknesses seen from across the net,
        then one of this side's own weapons."""
        rules = self.kb["rules"]
        out: list[dict] = []
        seen: set[str] = set()

        def add(it, key: str) -> bool:
            rule = rules[it.rule]
            node = (rule.get(f"{key}_{it.variant}") if it.variant else None) or rule.get(key)
            theme = self._theme(it)
            if node is None or theme in seen:
                return False
            seen.add(theme)
            who = self.name(it.pid) if it.pid >= 0 else it.params.get("player", self.a.team_names[it.side])
            params = {**it.params, "player": who, "team": self.a.team_names[it.side]}
            out.append(
                {
                    "id": it.id,
                    "kind": key,
                    "pid": it.pid,
                    "text": self.say(node, **params),
                    "confidence": it.confidence,
                    "evidence": [round(float(t), 2) for t in sorted(set(it.evidence))[:5]],
                }
            )
            return True

        for it in sorted([it for it in items if it.side == 1 - side and it.kind == "tip"], key=lambda it: -it.score):
            if add(it, "exploit") and len(out) == 3:
                break
        seen.clear()
        for it in sorted([it for it in items if it.side == side and it.kind == "good"], key=lambda it: -it.score):
            if add(it, "use"):
                break
        return out
