# Volleyball knowledge

`coaching.yaml` holds what the volleyball analysis compares a team with, and what it says when a
figure stands out: benchmarks by level, thresholds, the advice texts (French and English) and how
a rally is rated as a highlight. It is read on every analysis: edit it and correct a point (or
analyse again) to see the change.

## How the statistics are defined

The statistics follow the official sheets, so a coach reads them as they read a match report.

| Statistic | Definition | Source |
|---|---|---|
| Attack efficiency | (kills − errors − blocked) / attacks | FIVB VNL technical report 2024 |
| Kill, attack error, ace, service error, dig, block | As in the NCAA statisticians' manual: a kill is an attack that is the direct cause of the point; a reception error is counted only on an ace; a dig is an attacked ball kept in play | NCAA Volleyball Statisticians' Manual |
| Side-out % | Rallies won when the opponent serves / rallies received | M. Lebedew, "Major volleyball statistics explanations" |
| Break-point % | Rallies won on one's own serve / rallies served | same |
| First ball / transition | The attack that follows the reception / an attack that follows a dig | Smarter Volley, "First ball data dump" |
| Zones | Front row 4 (left), 3 (middle), 2 (right); back row 5, 6, 1 (FIVB rule 7.4.1). The analysis says left, middle, right and back | FIVB Official Rules 2025-2028 |

What a camera cannot judge is not invented: the quality of a reception is told by what follows it
(an attack or not), not by a grade; a referee's call (net touch, rotation, double contact) is
unknown unless the owner corrects the point.

## Where the benchmarks come from

| Figure | Value | Source |
|---|---|---|
| Side-out, elite men | 67.4% (break point 32.6%) | 2010 World Championship + World League, 5,438 rallies: https://www.redalyc.org/journal/710/71055532005/71055532005.pdf |
| Side-out, NCAA women | 58-64% | https://www.jhse.es/index.php/jhse/article/download/timeouts-psychological-momentum-volleyball/150/6879 ; https://coachesinsider.com/volleyball/thinking-critically-about-calling-a-time-out-article |
| Side-out, 18U / 13U | 54% / 46% | Coaches Insider, same article |
| Serve errors, VNL | men 19-20%, women 10-11% of serves | FIVB VNL technical and data reports 2024 and 2025 |
| Aces, VNL | 5-6% of serves; ace-to-error ratio of the best teams 0.37-0.41 (men), 0.60-0.68 (women) | same |
| Serve errors, NCAA women | 8-11%; "about 2 misses a set, 3 acceptable" | https://goldmedalsquared.com/post/how-many-serves-should-a-volleyball-team-miss |
| Attack efficiency, VNL 2024 | men 26-42%, women 17-34% | FIVB VNL technical report 2024 |
| Unforced attack errors, blocked attacks | about 6-7% and 6-8% of attacks at the top | https://smartervolley.substack.com/p/sideout-by-pass-quality-pt3 |
| No attack after a bad pass, U-14 | up to 50% | same |
| Kill blocks per set, VNL 2024 | about 2.1 (men), 2.3 (women) | FIVB VNL technical report 2024 |
| How rallies end, elite men | attack 57.7%, block 10.7%, ace 4.3%, serve error 16.6%, attack error 9.5%, other faults 1.3% | redalyc paper above |
| Rally length | elite men 5.0 ± 4.3 s; beyond 10 s the receiving side's advantage is gone | https://econpapers.repec.org/RePEc:taf:rpanxx:v:15:y:2015:i:2:p:620-631 ; redalyc paper above |
| Contacts and crossings per rally, VNL | 5.2-5.4 contacts and 1.9 crossings (men), 6.4-6.5 and 2.4 (women) | FIVB VNL reports |
| Serve speed, VNL 2025 | average 88 km/h (men), about 69 km/h (women) | FIVB VNL report 2025 |
| Runs | medal teams' longest run averages 4.5-5.5 points; most coaches call a time-out after 3-4 lost rallies | FIVB VNL report 2025 |
| Time-outs | work best within 3 points and early in a run | JHSE paper above ; https://www.frontiersin.org/articles/10.3389/fpsyg.2019.02437/full |
| "Crunch time" | after 20 (10 in the fifth set) with 2 points or less between the teams | FIVB VNL report 2024 |
| Jumps per set | setters 18-22, outside hitters 12-18, middles 18-23 | https://pmc.ncbi.nlm.nih.gov/articles/PMC6714353 (secondary) |

The advice itself follows published coaching notes: USA Volleyball's serving and defence keys
(usavolleyball.org/resource), Mark Lebedew's eye sequences for block and defence
(marklebedew.com), Joe Trinsey's error hierarchy for young hitters (smartervolley.substack.com),
Hudl's wash drills, FFVolley's Prim'Anim sheets for beginners ("continuité", three contacts) and
John Kessel's notes for novice players.

Values marked "ours" in the file have no published source (attack efficiency below the elite, the
share of sets to one zone, the highlight weights): they are working values, to refine on real
matches. Vocabulary follows the FIVB trilingual terminology and the French text of the rules
(service, réception, passe, attaque, contre, défense, libéro, temps mort).
