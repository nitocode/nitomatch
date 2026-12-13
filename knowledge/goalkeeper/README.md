# Goalkeeper knowledge base

Loaded by the goalkeeper analysis (`backend/nitomatch/sports/football/goalkeeper/advice.py`),
not by an LLM: `coaching.yaml` holds the thresholds a measure is judged against and the
FR / EN texts that explain it. Edit it freely: the next analysis uses the new values.

## What a goalkeeper coach looks at

The four families of the German (DFB) and UEFA goalkeeper curricula: **defending the
goal** (set position, footwork, catching, diving, blocking), **defending the space**
(crosses, through balls), **playing in possession** (distribution by hand and foot) and
**set pieces**. This first version measures the first family and the release of the
ball; what one camera in or behind the goal cannot see (crosses at the far post, the
back four) is left to the coach.

| Measured | How it is judged | Reference |
|---|---|---|
| Set at the strike | Still, on both feet, in the instants before the ball is struck | FIFA post-tournament analysis, Women's World Cup 2023: goalkeepers set on 87 % of attempts, and more than 20 % more saves when set |
| Angle | Distance from the bisector of the angle the two posts make seen from the ball | The bisector rule of every curriculum; coaches approximate it by the line from the ball to the middle of the goal |
| Depth | Distance off the goal line when the ball is struck, against where it is struck from | FIFA WWC 2023: under 1 m off the line on long-range shots; coaching guides: a step out narrows the angle on close shots |
| Dive | Side, time from the first move to landing, how far the body and the hand went | Ibrahim et al. 2019 (*Frontiers in Sports and Active Living*): elite dives take about 1.0 s from signal to ball contact |
| Reaction | Time from the strike to the first move, when the strike is seen or marked | Decision times of about 0.25 to 0.3 s are reported for goalkeepers (small studies: a working value) |
| Recovery | Time from landing to standing again | The bands wearable trackers report (0–1 s, 1–1.5 s, over 1.5 s) |
| Outcome | Save (caught, parried), goal, off target; by side, by height, by part of the goal | Shots on target faced, save percentage as the data providers define them |
| Distribution | Thrown or kicked, how long the ball was held, to which side | IFAB Laws of the Game 2025/26, Law 12: 8 seconds with the ball in hand (4 seconds in futsal) |

## Words (French / English)

| English | Français |
|---|---|
| set position | position d'attente |
| dive | plongeon |
| block (one-on-one) | duel, parade en croix |
| catch | prise de balle |
| parry | déviation, ballon repoussé |
| tip over | claquette |
| punch | boxer le ballon |
| high ball | ballon haut, sortie aérienne |
| distribution | relance (à la main, au pied) |
| goal kick | coup de pied de but (« six mètres ») |
| goal line, post, crossbar | ligne de but, poteau, barre transversale |
| bisector | bissectrice |

## Sources

- FIFA Training Centre, post-tournament analyses: goal preventions at the Women's World
  Cup 2023 (<https://fifatrainingcentre.com/en/game/tournaments/fifa-womens-world-cup/2023/post-tournament-analysis/goal-preventions.php>),
  goalkeeper height at the World Cup 2022, close-range saves at the Club World Cup 2025,
  the X-block (<https://www.fifatrainingcentre.com/en/game/individual-qualities/goalkeeping/understanding-the-x-block-with-pascal-zuberbuhler.php>).
- UEFA, *Goalkeeper coaching* (<https://editorial.uefa.com/resources/0285-190a81f7e091-323e8bfbc968-1000/uefa_goalkeeper_coaching_en.pdf>).
- DFB, analysis of the goals of the World Cup 2018 (<https://www.bdfl.de/images/ITK/2018/Ziegler_2018.pdf>):
  53 % unsaveable, 14 % goalkeeper errors, 33 % where a better position or depth would have helped.
- Ibrahim et al., "Kinematic and kinetic analysis of the goalkeeper's diving save in
  football" (*Journal of Sports Sciences*, 2019) and "The effect of preparatory posture
  on goalkeeper's diving save performance in football" (*Frontiers in Sports and Active
  Living*, 2019, <https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2019.00015/full>).
- IFAB, *Laws of the Game* (<https://www.theifab.com/laws/latest/fouls-and-misconduct/>) and
  *Futsal Laws of the Game*: goal sizes, 8 and 4 seconds.
- StatsBomb open-data event specification (goalkeeper events: set / moving / prone,
  outcomes) and Opta's definitions of shots on target faced and saves.
