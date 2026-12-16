"""Volleyball events for the tests, written as they are in match.json: a rally told touch by touch, the eight
points of the official test clip, and longer matches where one team is weak on purpose."""

TEAMS = ("A", "B")


def play(number, t, serving, winner, reason, script, by=None, gap=1.0, **more) -> list[dict]:
    """One rally and its touches. `script`: the touches in order, (player, kind) or (player, kind, zone), one
    every `gap` seconds from the serve at `t`; the ball is down one `gap` after the last one."""
    touches = []
    for index, (player, kind, *zone) in enumerate(script):
        touches.append(
            {
                "type": "touch",
                "t": round(t + index * gap, 2),
                "rally": number,
                "player": player,
                "team": player[0],
                "kind": kind,
                "x": 4.5,
                "y": 4.0 if player[0] == "A" else 14.0,
                "z": 1.0,
                "to": None,
                "speed_kmh": None,
                "jump_height_m": None,
                "zone": zone[0] if zone else None,
                "result": None,
            }
        )
    end = round(t + max(1, len(script)) * gap, 2)
    crossings = sum(a["team"] != b["team"] for a, b in zip(touches, touches[1:]))
    rally = {
        "type": "rally",
        "id": number,
        "t": float(t),
        "end_t": end,
        "duration_s": round(end - t, 2),
        "set": 1,
        "view": 0,
        "serving": serving,
        "server": None,
        "winner": winner,
        "reason": reason,
        "by": by,
        "score_after": None,
        "touches": len(touches),
        "crossings": crossings,
        "landing": None,
        "confident": True,
        "reviewed": False,
        "source": "auto",
        **more,
    }
    return [rally, *touches]


def story() -> list[dict]:
    """The eight points of the official clip: A, B (A misses its serve), A (the block does not stop the attack),
    A (B attacks out), A (an attack that goes out off the block, after a dig), B, A, A (an ace)."""

    def first_ball(team, zone, hitter):
        return [(f"{team}2", "reception"), (f"{team}3", "set", zone), (f"{team}{hitter}", "attack", zone)]

    events = play(1, 10, "B", "A", "kill", [("B1", "serve"), *first_ball("A", "left", 4)], by="A4")
    events += play(2, 30, "A", "B", "serve_error", [("A1", "serve")], by="A1")
    events += play(3, 45, "B", "A", "kill", [("B1", "serve"), *first_ball("A", "middle", 5), ("B6", "block")], by="A5")
    events += play(4, 60, "A", "A", "attack_error", [("A1", "serve"), *first_ball("B", "right", 4)], by="B4")
    events += play(
        5,
        75,
        "A",
        "A",
        "blocked_out",
        [
            ("A1", "serve"),
            *first_ball("B", "left", 4),
            ("A2", "dig"),
            ("A3", "set", "left"),
            ("A4", "attack", "left"),
            ("B6", "block"),
        ],
        by="A4",
    )
    events += play(6, 95, "A", "B", "kill", [("A1", "serve"), *first_ball("B", "left", 5)], by="B5")
    events += play(7, 110, "B", "A", "kill", [("B5", "serve"), *first_ball("A", "right", 6)], by="A6")
    events += play(8, 125, "A", "A", "ace", [("A6", "serve"), ("B2", "reception")])
    return events


def match(groups) -> list[dict]:
    """A long match: `groups` is [(how many times, serving, winner, reason, script, gap)], played in that order,
    one rally every 30 seconds."""
    events, number = [], 0
    for times, serving, winner, reason, script, gap in groups:
        for _ in range(times):
            number += 1
            events += play(number, 30.0 * number, serving, winner, reason, script, gap=gap)
    return events


def _attack(team, zone, hitter=4):
    return [(f"{team}3", "set", zone), (f"{team}{hitter}", "attack", zone)]


def weak_against_strong() -> list[dict]:
    """54 rallies where A misses its serves, is aced, gives free balls, hits out or into the block on the left
    wing and never blocks, against a B that scores on almost everything."""
    a_serve, b_serve = ("A1", "serve"), ("B1", "serve")
    a_pass, b_pass = ("A2", "reception"), ("B2", "reception")
    return match(
        [
            (8, "A", "B", "serve_error", [a_serve], 1.0),
            (12, "A", "B", "kill", [a_serve, b_pass, *_attack("B", "left")], 1.0),
            (6, "B", "B", "ace", [b_serve, a_pass], 1.0),
            (6, "B", "B", "kill", [b_serve, a_pass, ("A5", "free_ball"), ("B2", "dig"), *_attack("B", "middle")], 1.0),
            (5, "B", "B", "block", [b_serve, a_pass, *_attack("A", "left"), ("B6", "block")], 1.0),
            (5, "B", "B", "attack_error", [b_serve, a_pass, *_attack("A", "left")], 1.0),
            (6, "B", "A", "kill", [b_serve, a_pass, *_attack("A", "right", 6)], 1.0),
            (
                6,
                "A",
                "B",
                "kill",
                [
                    a_serve,
                    b_pass,
                    *_attack("B", "right", 5),
                    ("A2", "dig"),
                    *_attack("A", "left"),
                    ("B2", "dig"),
                    *_attack("B", "left"),
                ],
                1.2,
            ),
        ]
    )


def two_touches() -> list[dict]:
    """10 rallies of beginners: A's serve always gets in and never scores, and A sends the ball back in two
    touches, without a point."""
    start = [("A1", "serve"), ("B2", "reception"), *_attack("B", "left"), ("A2", "dig"), ("A4", "attack", "left")]
    return match(
        [
            (9, "A", "B", "kill", [*start, ("B2", "dig"), *_attack("B", "left")], 1.0),
            (1, "A", "B", "attack_error", start, 1.0),
        ]
    )


def given_away() -> list[dict]:
    """15 rallies where half of B's points are A's missed serves, and A never sets its middle."""
    b_serve, a_pass = ("B1", "serve"), ("A2", "reception")
    return match(
        [
            (5, "A", "B", "serve_error", [("A1", "serve")], 1.0),
            (5, "B", "B", "kill", [b_serve, a_pass, *_attack("A", "left"), ("B2", "dig"), *_attack("B", "left")], 1.0),
            (5, "B", "A", "kill", [b_serve, a_pass, *_attack("A", "right", 6)], 1.0),
        ]
    )
