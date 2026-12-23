# Reapply zero-lookahead lesson: Othello

Date: 2026-12-23. No em dashes anywhere, per standing rule.

## Simple words summary for Aamir

Bro, the Hex lesson transfers to Othello, but only part way. We taught
tiny students to copy the strong pattern teacher's search judgment in
one instant look, no thinking ahead. The smallest student is 759 bytes.
It beats the simple depth-6 search engine 24-1-15 and crushes the old
greedy zero-lookahead baseline 36-1-3. Before this, just using the
teacher's own evaluator greedily with no search lost 16-24 to that same
depth-6 engine. So the teaching worked: rich features, soft targets
from search, 31,000 positions, and a DAgger correction round turned a
weak greedy evaluator into a student that beats a searching engine.

The honest limit: search is worth a huge amount in Othello. Against the
simple engine given 50 ms per move, which searches about depth 8, our
students score only 20 to 30 percent. Against the teacher itself at
50 ms, they win 0 or 1 game out of 40. The teacher beats that simple
50 ms engine 39-1. So no search keeps maybe the first slice of the
teacher's strength, enough to beat weak search, nowhere near enough to
touch the teacher.

Size verdict: 759 bytes is already the sweet spot against depth-6.
Going to 2 KB and 8 KB helps a little against the stronger 50 ms
opponent and improves teacher agreement from 49.2 to 51.3 percent.
Going to 62 KB helps nothing. It overfits the training positions and
plays no better than the 759 byte student. In Othello the bottleneck
is not table size. It is that one instant judgment cannot replace
looking ahead, especially in the endgame where the student has no
exact solve.

## Protocol

Same match protocol as Step 1: 20 random 6-ply openings, seed 12345,
each opening played twice with colours swapped, 40 games per pairing.
A fresh-seed check against simple depth-6 used seed 999331, another
40 games per student.

Zero lookahead definition: for each legal move, one forward evaluation
(pattern table sum on the board after the move plus an MLP over 44 rich
per-move features), argmax. No search tree, no rollouts, no endgame
solve at play. Mobility and corner access features read the legal move
sets of the resulting position, the same kind of term the teacher
evaluator itself uses. No opponent reply values are searched.

Opponents: simple depth-6 with solve at 8 empties (the Step 1 simple
baseline), simple at 50 ms per move with solve at 14 (the Step 1
equal-clock baseline), the pattern teacher at 50 ms with solve at 14,
and a greedy zero-lookahead baseline (positional table plus mobility,
depth 1, no solve). The 50 ms opponents ran on a shared CPU with wall
clock budgets, so their effective search was somewhat weaker than in
Step 1. Solve moves are exempt from the time budget in this engine.

## Ladder (full students, INT8, 40 games each)

| Engine | Param bytes | vs simple depth-6 | vs simple 50 ms | vs teacher 50 ms | vs greedy | Teacher agreement |
|---|---:|---:|---:|---:|---:|---:|
| greedy baseline | 64 table | 4-1-35 | n/a | n/a | n/a | n/a |
| teacher eval greedy, no search | 62,435 | 16-0-24 | 1-1-38 | 0-1-39 | n/a | n/a |
| student s765 | 759 | 24-1-15 | 8-0-32 | 0-0-40 | 36-1-3 | 49.2% |
| student s2k | 2,045 | 24-0-16 | 11-1-28 | 0-0-40 | 33-0-7 | 50.5% |
| student s8k | 8,165 | 21-0-19 | 11-2-27 | 0-0-40 | 37-0-3 | 51.3% |
| student s62k | 62,412 | 18-1-21 | 11-1-28 | 1-0-39 | 32-0-8 | 50.8% |
| teacher with search, reference | 62,435 | 40-0-0 | 39-0-1 | n/a | n/a | 100% |

Teacher agreement is argmax match with the depth-6 teacher on 2,000
held-out positions. Teacher reference rows against simple engines are
from Step 1. Teacher eval greedy rows were run today with the Step 1
binary at depth 1, solve 0.

Fresh-seed check against simple depth-6, 40 more games each: s765
22-1-17, s2k 19-0-21, s8k 22-0-18, s62k 21-2-17. Combined over 80
games the students score 58.8, 53.8, 53.8 and 50.6 percent. The size
ordering against depth-6 is inside 40-game noise, but there is no sign
that bigger is better there. Against the stronger 50 ms simple engine
the ordering flips: 2 KB and up score about 29 to 30 percent against
20 percent for 759 bytes, and average margin improves from minus 23.6
to about minus 17 to minus 20 discs.

Student move time was 0.01 to 0.09 ms per move on the shared CPU,
against 50 ms budgets for the searching opponents.

## How the students were built

Architecture: pattern table subset plus MLP, the same shape as the Hex
student. s765 uses diag5, diag4 and a custom corner 6-cell pattern in
2 phase groups with a 4-wide MLP. s2k uses edge6, corner6, diag6 and
diag5 with a 17-wide MLP. s8k uses edge8, corner6, diag7 and diag6 in
3 phase groups with a 9-wide MLP. s62k uses the teacher pattern types
except diag4 in the 5 teacher stages with a 2-wide MLP. Parameter
bytes are exact INT8 counts including 4 scale bytes. Code size is not
counted, same accounting as Step 1 and the Hex student.

Pattern weights for teacher types start from the pruned teacher
weights, averaged over the stages in each group. Custom corner6 and
edge6 tables start at zero. All weights are then trained on teacher
search scores. This is compression plus distillation, disclosed as
such. The starting point alone was weak: initial teacher agreement was
23.4, 19.6, 29.7 and 28.4 percent for the four sizes, and greedy use
of the full teacher evaluator lost to depth-6 search. Training is what
made the students strong.

Rich per-move features, 44 of them: phase and disc counts, flips,
mobility and potential mobility both sides, frontier discs, corner
occupancy, corner access both sides, double corner threats, forced
pass and forced reply indicators, X-square and C-square danger when
the corner is empty, edge discs, stable disc approximation from
corner-connected edge runs, positional sums, corner zone discs, move
square type, and empty region parity. Full list in FEATURES.md.

Training data: 26,000 initial positions from mixed self-play
(pattern depth-3 with epsilon, simple depth-4, and high-epsilon play),
split into 24,000 train and 2,000 validation. Then a DAgger round: the
2 KB student trained on initial data only played 568 games against
simple depth-6, pattern depth-4, the greedy baseline and itself, with
5 percent random moves, and 7,000 of its visited positions were
labelled by the teacher. Final students train on 31,000 positions.
Another 7,000 initial-distribution positions were labelled as an
equal-data control for the DAgger ablation.

Teacher labels: pattern teacher at depth 6, exact solve at 12 or fewer
empties. Root alpha-beta gives the exact best score and upper bounds
for other moves; moves with a bound within 4 discs of best are
re-searched exactly. 96.5 percent of move scores are exact. Loss is
centered MSE on exact scores, a hinge penalty when the student rates a
bounded move above its bound plus half a disc, and softmax cross
entropy to teacher scores at temperature 4 discs. That is the soft
target lesson from Hex, adapted to alpha-beta bounds.

## Ablations

All at 2 KB unless stated, 40 games against simple depth-6, agreement
on the same 2,000 held-out positions.

| Variant | Train positions | Agreement | vs simple depth-6 |
|---|---:|---:|---:|
| no DAgger | 24,000 | 49.7% | 21-2-17 |
| control, extra non-DAgger data | 31,000 | 50.1% | 22-0-18 |
| full, with DAgger | 31,000 | 50.5% | 24-0-16 |
| weak features only | 31,000 | 45.1% | 16-3-21 |
| full, float weights | 31,000 | 50.5% | 23-0-17 |
| full, INT8 weights | 31,000 | 50.4% | 24-0-16 |

Reading: DAgger helps a little beyond equal extra data, same direction
as Hex but smaller. Rich features help a lot: keeping only disc diff,
flips, mobility diff and move positional weight in the MLP input, with
the pattern table unchanged, drops agreement by 5.4 points and flips
the depth-6 match from winning to losing. INT8 is effectively free:
agreement moves by at most 0.25 points at any size and game results do
not degrade.

No-DAgger students at the other sizes, against simple depth-6: s765
24-0-16 with 49.5 percent agreement, s8k 21-0-19 with 51.0 percent,
s62k 16-1-23 with 50.2 percent. Full training matched or improved the
game record at every size.

## Honest verdict

How much strength survives no search? Enough to beat a depth-6 simple
search and to score 80 to 93 percent against the greedy baseline, from
759 bytes up. That is a large gain over the greedy teacher evaluator,
which lost to depth-6 and scored under 4 percent against the 50 ms
simple engine where the students score 20 to 30 percent. It is not
close to the teacher: 1 win in 160 student games against the teacher
at 50 ms, with average margins of minus 42 to minus 47 discs.

Compared with Hex, where the 2 KB student won about 80 percent against
strong RAVE, Othello search is harder to replace. The teacher here is
also far stronger relative to its baselines than RAVE was. The recipe
still works in the same direction at every step: rich features matter
most, soft targets from search matter, 31k positions beat 24k, DAgger
beats equal non-DAgger data, INT8 is free, and the sweet spot is at or
below 2 KB for weak opponents and around 2 to 8 KB for stronger ones.
62 KB buys nothing without search.

Limits: 40 games per pairing is noisy and random 6-ply openings are
often unbalanced, which inflates margins. Teacher labels came from
depth-6 search, weaker than the 50 ms teacher at about depth 7.6, so
the student ceiling was set below the benchmark teacher. The student
has no endgame solve, which costs real games against opponents that
solve at 8 to 14 empties. Pattern weights started from the pruned
teacher, so this is not training from scratch. Next steps if wanted:
deeper teacher labels, more DAgger rounds with the 8 KB student,
endgame-specific training data, and a second seed for the 50 ms
pairings.

## Files

- student.c: student engine, feature extraction, teacher labelling,
  DAgger generation, match runner. Reuses the Step 1 teacher code by
  inclusion. Build: gcc -O3 -march=native -o student student.c -lm -lpthread
- train.py: distillation training, quantization, weight export.
- bench.py, make_results.py: match runner and results assembly.
- FEATURES.md: architecture and feature list. CHECKPOINT.md: progress log.
- data/init.bin, data/extra.bin, data/dagger.bin: labelled datasets
  with generation logs.
- weights/: float and INT8 student weights for all configs and
  ablations, with per-run json metadata and logs. The raw INT8
  parameter files are weights/*_int8.raw.
- results/: one json per pairing. results.json: assembled ladder with
  Wilson intervals.
