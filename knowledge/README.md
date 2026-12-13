# Badminton knowledge base

These files are **loaded by the project** (not by an LLM): they describe, as structured
data, what the analysis engine must recognise and check. User-facing texts inside them
exist in French and English.

| File | Content | Used by |
|---|---|---|
| `shots.yaml` | Shot taxonomy (serve, clear, drop, smash, drive, push, lift, net shot, kill, block) and the six kinds shown, measurable cues (hitter zone, path, speed, landing zone), how a point ends | HUD labels and shot classification (`backend/nitobad/events.py`) |
| `positioning.yaml` | BWF dimensions, zones, singles base, doubles formations and rotations, split-step, ready posture, numeric rules and FR/EN explanation templates | Zones and formations (stats), coaching |
| `coaching.yaml` | Thresholds of the coaching engine (short lift, net shot too high, knee bend, footwork, first step, rotations, return of serve, who lifts first, positions...) and all FR/EN texts: point explanations, tips, advice per level (beginner / intermediate / advanced), what the other side should play against each weakness (game plan), how a player's level is estimated | `backend/nitobad/coach.py` and `tactics.py`, read again on every analysis |

The goalkeeper's analysis (a part of football) has its own base in
[`goalkeeper/`](goalkeeper/README.md): what a goalkeeper coach looks at, the thresholds and the
FR/EN texts of its advice.

## Principles

- **Singles**: central base, recover after every hit, split-step at the opponent's hit.
- **Doubles**: front / back when attacking (hitting down), side by side when defending
  (after lifting); the rotation follows the shot, not the other way round.
- **Posture**: knees bent, weight on the balls of the feet, racket in front; racket up at
  the net in doubles.
- **Explaining a point**: winner, forced or unforced error, then the tactical cause (base
  not recovered, gap in the middle, lift too short, wrong formation, return of serve
  lifted...).
- **Start of the rally** (doubles): serve from the T and receive close to the short
  service line; keep the return low (push, net shot, drive) rather than lift it; the side
  that lifts first usually loses the rally.
- **Attack and defence** (doubles): a high shuttle is attacked (smash, drop) rather than
  cleared; smash straight or down the middle; defend 3.5–4.5 m from the net, shifted to
  the side the pair lifted to; the front player stands around the short service line.

## Sources

- BWF, *Laws of Badminton* (court and net dimensions).
- Badminton Bible — doubles tactics: <https://www.badmintonbible.com/tactics/doubles/positions>
- Jake Downey, *Winning Badminton Doubles* (attacking and defensive formations, rotations).
- BWF Coach Education, *Coaches' Manual Level 1* (base position, split step).
- Club coaching guides on the return of serve, doubles rotation and base position, checked
  against one another: Badminton Insight (<https://badminton-insight.com/how-to-return-the-serve-in-doubles/>),
  Badminton HQ (<https://badmintonhq.co.uk/pages/how-to-play-badminton-doubles-positioning-rotation-and-winning-tactics>),
  Badminton House (<https://badmintonhouse.ca/blogs/news/badminton-doubles-return-of-serve>,
  <https://badmintonhouse.ca/blogs/news/badminton-base-position>), Badminton Fanatiker
  (<https://badmintonfanatiker.com/positioning-and-formations-in-doubles/>), Decathlon Conseil
  Sport (<https://conseilsport.decathlon.fr/le-jeu-en-double-au-badminton>).
- Wang et al., *ShuttleSet: A Human-Annotated Stroke-Level Singles Dataset for Badminton
  Tactical Analysis*, KDD 2023 — <https://arxiv.org/abs/2306.04948> (shot taxonomy).
- Chen et al., *TrackNetV3* (shuttle tracking) — <https://github.com/qaz812345/TrackNetV3>
