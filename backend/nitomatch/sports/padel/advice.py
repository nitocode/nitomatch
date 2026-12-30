"""Pair-level coaching based on observed patterns, independent of tennis benchmarks."""

from nitomatch.sports.tennis.advice import LEVELS as LEVELS


def for_pair(stats, level):
    net = stats["at_net"]
    if net["n"] < 6:
        return []
    n, total = net["num"], net["n"]
    if n * 2 >= total:
        return []
    drill = 5 if level in ("beginner", "club") else 10
    return [
        {
            "id": "net_pair",
            "kind": "work",
            "weight": 1 - n / total,
            "fr": {
                "finding": f"Sur {total} points, votre paire a frappé à moins de 5 m du filet sur {n} points.",
                "advice": "Après un lob qui dépasse les deux adversaires, avancez ensemble et couvrez le centre.",
                "drill": f"Jouez {drill} points en partant derrière la ligne de service. Comptez les montées à deux suivies d’une volée.",
            },
            "en": {
                "finding": f"Your pair hit within 5 m of the net on {n} of {total} points.",
                "advice": "When a lob clears both opponents, move forward together and cover the middle.",
                "drill": f"Start {drill} points behind the service line. Count paired approaches followed by a volley.",
            },
        }
    ]


def advise(stats, level="club"):
    return {side: for_pair(stats[side], level) for side in ("0", "1")}
