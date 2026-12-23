# Chess mate-conversion fix: tiny non-search aids on the 769 byte student

Date: 2026-12-23. No retraining. Frozen weights untouched. No em dashes.

## Simple words verdict

Yes bro, it can be fixed, and the fix is not more training. The student was
already winning the games. It just could not finish. We added three small
rules on top of its move choice, no search tree, no new weights:

1. If a move checkmates right now, play it.
2. Do not repeat positions when you are winning. Heavy penalty when up
   material, mild when level, none when losing, because a draw is good then.
3. When up big material (500cp or more), play mop-up: drive the enemy king
   to the edge, bring your own king close, shrink the box of squares the
   enemy king can still reach, give checks only when they push the king
   into the edge or your king is close, never hang the moved piece to do
   it, and never stalemate a won game.

Result: against greedy it went from 83.8 percent (27 wins, 13 draws,
0 losses) to 100 percent (40 wins, 0 draws, 0 losses), every win by
checkmate. Against PST it went from 73.8 percent (20-19-1) to 100 percent
(40-0-0), every win by checkmate. All 32 baseline draws are gone.

Against the searching teacher at 5 ms per move, nothing really changed:
7.5 percent before (0-6-34), 6.2 percent after (1-3-36). The aids fix
finishing won games. They do not make the student stronger against an
opponent it is not already beating. That part still needs search.

## Method

Same protocol as the original bench: 40 games per pairing, 20 ladder
openings, colours swapped, same seeds, 300 ply cap, threefold and
fifty-move claims on. The plain student was rerun through the new harness
first and reproduced the original numbers exactly in all three pairings
(27-13-0 vs greedy, 20-19-1 vs PST, 0-6-34 vs teacher 5 ms, tactics
18 of 21), so the before and after numbers are directly comparable.

Implementation: a copy of student.c with one added mode that prints every
legal move and its student score (the original prints only the best move).
The aids then adjust those scores in Python (bench_aid.py, aided_move).
Student scores and weights are unchanged. Honest label: the student is
still zero-lookahead, but the aids do look at the resulting position one
ply deep for terminal and confinement checks (is it mate, is it stalemate,
how big is the enemy king box). There is no search tree and no opponent
reply search. The aids also need game history state, a counter of position
hashes seen so far, which the plain student did not carry.

Aid details, in student score units (typical top scores run about 0 to 2):

- Mate in 1: hard override, best-scored mating move.
- Anti-repetition: minus 1.5 per previous occurrence of the resulting
  position when up 200cp or more, minus 0.3 when within 200cp of level,
  no penalty when down more than 200cp.
- Stalemate or insufficient-material moves: minus 10 when up 300cp or more.
- Conversion, only when up 500cp or more: enemy king edge bonus
  0.20 per step toward the edge plus 0.10 per step away from centre,
  own king closeness 0.08 per step, enemy king escape squares
  0.08 per square denied, confinement box minus 0.02 per reachable square,
  safe push-check plus 0.15 (king on edge or kings within distance 3),
  other checks minus 0.05, hang guard minus piece value over 250 if the
  moved piece lands attacked and undefended, pawn progress plus 0.05
  when the halfmove clock passes 40.

The conversion weights were set from synthetic endgame sanity tests only
(KQ vs K, KR vs K, KRR vs K, both colours, far and near, KQ vs KP: plain
drew all of them by threefold, aided mated all 8), then frozen before the
bench matches. A first weaker version failed those synthetic mates: small
bonuses plus a general check bonus made the queen check forever and
release the king. The confinement box term is what made KR vs K mate.
No weights were tuned on the bench pairings.

## Results (40 games each, W-D-L from the student's side)

| Pairing | Before (plain) | After (aided) | Draws before to after | Mate wins after |
|---|---|---|---|---|
| vs greedy | 83.8% (27-13-0) | 100% (40-0-0) | 13 to 0 | 40 of 40 |
| vs PST | 73.8% (20-19-1) | 100% (40-0-0) | 19 to 0 | 40 of 40 |
| vs teacher 5 ms | 7.5% (0-6-34) | 6.2% (1-3-36) | 6 to 3 | 1 |
| Tactics | 18 of 21 | 18 of 21 | n/a | n/a |

Draw diagnosis, measured this time: every plain baseline draw was
threefold repetition (13 of 13 vs greedy, 19 of 19 vs PST), with the
student ahead by 900 to 3170cp in the greedy draws and 520 to 2860cp in
the PST draws at the moment the draw was claimed. Average game length
barely moved (about 42 plies both ways), because plain games ended early
by repetition claim instead of by mate.

Ablations (mate-in-1 included in both, 40 games each):

| Variant | vs greedy | vs PST |
|---|---|---|
| Mate-in-1 plus anti-repetition only | 91.2% (33-7-0) | 91.2% (34-5-1) |
| Mate-in-1 plus conversion only | 100% (40-0-0) | 92.5% (34-6-0) |
| All three aids | 100% (40-0-0) | 100% (40-0-0) |

So neither half alone is the whole story against PST. Anti-repetition
stops the shuffling but then some games drift to the fifty-move draw.
Conversion mates most games but the student still repeats its way out of
a few. Together they close the hole completely, at least against these
two no-search baselines.

Vs teacher read: the aided student converted one game to a mate win and
held fewer draws (3 instead of 6), losing 36 instead of 34. At 40 games
that is noise, not a real change. The honest claim is conversion fixed,
strength vs search unchanged.

## Size accounting

- Student weights: still exactly 769 bytes, untouched.
- The whole thing is not 769 bytes. The aids are extra logic: 76 lines of
  Python code, 3,543 bytes of code (4,420 bytes with comments), plus a
  14 line, 622 byte diff to student.c for the dump-all-scores mode, plus
  runtime state for position history. This is a Python prototype, so
  3.5 KB is source size, not a compiled size claim. A C version of the
  same rules would be far smaller than the Python source, but that was
  not built or measured here, so no number is claimed for it.

## Files

- bench_aid.py: harness plus aids (aided_move), plain mode replicates bench.py.
- student.c, studentall: copy of the original with the studentall mode added.
- results_baselines.json, results_teacher.json, results_ablation.json: raw numbers.
- Original reports in tiny-reapply-all/chess were not edited.
