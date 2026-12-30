"""User labels are applied after detection, before statistics and HUD."""

VARIANTS = {
    "bandeja": "smash",
    "vibora": "smash",
    "double_glass": "groundstroke",
    "glass": "groundstroke",
    "bajada": "groundstroke",
}


def relabel(hits, corrections, sps):
    from .shots import KINDS

    for hit in hits:
        name = corrections.get(f"{hit.f / sps:.2f}")
        if not isinstance(name, str) or name not in (*KINDS, *VARIANTS):
            continue
        hit.kind = VARIANTS.get(name, name)
        for key in ("variant", "wall", "wall_t", "wall_times", "stroke", "stroke_sure", "two_handed"):
            hit.detail.pop(key, None)
        if name in VARIANTS:
            hit.detail["variant"] = name
        hit.detail["relabelled"] = True
