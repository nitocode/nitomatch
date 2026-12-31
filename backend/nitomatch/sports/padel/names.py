"""The four players' names, two per pair, and what each pair is called from them."""

from __future__ import annotations


def pair_names(names=None, players=None) -> list[str]:
    """["Guichard / Leygue", "Raichman / Seurin"]: from the players when they are named, else the pairs' own names
    (matches prepared before the four could be given), else A and B."""
    out = []
    for side, letter in enumerate("AB"):
        two = players[side] if players and side < len(players) else ()
        given = " / ".join(filter(None, (str(p or "").strip() for p in two)))
        out.append(given or (str(names[side] or "").strip() if names and side < len(names) else "") or letter)
    return out
