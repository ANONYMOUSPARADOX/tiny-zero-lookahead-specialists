# Reapply zero-lookahead lesson: Chess

Date: 2026-12-23. No em dashes anywhere, per standing rule.

## Simple words summary for Aamir

Bro, honest answer first: chess is the hardest of these games for zero
lookahead, and it shows. We taught tiny students to copy a searching
teacher's judgment in one instant look, no thinking ahead at all. The
teaching worked in one clear way. The old no-search baselines solve only
5 of 21 tactics puzzles. Every real student solves 17 or 18 of 21, close
to the teacher's 19 to 20. Against those same baselines the students
almost never lose: the 769 byte student beats greedy 27-13-0 and beats
PST 20-19-1 over 40 games each. Teacher agreement on unseen positions
rose from 38.6 percent (PST) and 42.6 percent (greedy) to about 47
percent, and the average cost of the student's pick fell from 79 to 88
centipawns to about 20 centipawns.

But here is the hard part. The students win material, often end up 14 to
24 pawns ahead, and still draw about half their games by repetition
because without search they cannot finish a mate. That caps them near
75 percent against a baseline they completely outplay. And against the
teacher itself, even handicapped to 1 millisecond per move, the 2 KB
student scores only 20 percent. At 5 ms it scores 12.5 percent, at 50 ms
7.5 percent. The teacher at fixed depth 3 beats PST 40-0-0. So in chess,
search is not a small extra. Search is most of the strength. One instant
judgment learns the tactics patterns, grabs everything hanging, and then
cannot convert. Hex had a smooth positional truth a tiny net could hold.
Chess truth is sharp, forced, and mate-shaped, and that does not fit in
one look.

Size verdict: 769 bytes is already the sweet spot. Going to 2 KB, 8 KB
and 62 KB does not buy real strength. Agreement stays stuck near 47
percent at every size, tactics stay at 17 to 18 of 21, and match scores
against the baselines move only by draw noise. The bottleneck is not
table size. It is the missing search, above all mate conversion and
forced lines. The 62 KB student does convert a little better against the weak baselines (86.2 percent vs greedy, 80.0 percent vs PST, undefeated) but its agreement (46.71 percent), tactics (17 of 21) and score against the 5 ms teacher (5.0 percent, the worst of the four sizes) show no real strength gain. With 40 games per pairing that baseline edge is within draw noise. Its best validation epoch was epoch 0 of 7, after which agreement dipped and only partly recovered, a plain overfitting sign.

What did transfer from Hex: rich per-move features matter hugely (the
weak-features student collapses to 34 percent agreement and 11 of 21
tactics), soft targets from search work, and INT8 quantization is free.
What did not transfer: DAgger. In Hex the correction round fixed drift.
In chess the no-DAgger student is just as good (47.44 percent agreement,
72.5 percent vs PST) and the equal-total DAgger control is a bit worse
in matches (66.2 percent), all within draw noise. The student's problem
is not visiting strange positions. Its problem is finishing won games,
and more labeled positions of the same kind do not teach that.

## Protocol

Teacher: TinyChess hand evaluation with fixed depth 3 alpha-beta plus
quiescence, giving a root score for every legal move. Scores within 400
centipawns of the best move are exact; worse moves get a capped upper
bound from a null-window test, which is enough for soft targets. The cap
is clamped at 1200 centipawns so mate scores do not cap every move.

Student: zero lookahead. For each legal move, one forward evaluation:
a tanh MLP over 44 rich per-move features plus a learned piece-to-square
table (384 entries), then argmax over legal moves only, so the illegal
move rate is zero by construction. Features include material, PST and
eval delta, SEE-lite, hanging risk, escaping a hang, capturing
undefended pieces, fork sum, valuable attacks, threats created and
blocked, pinned enemy delta, discovered check and attack, enemy king
zone, own king shelter, mobility delta, pawn structure, passed pawns,
centrality and king distance.

Data: 32,000 initial positions (703,414 move rows) from 1,500 mixture
self-play games (PST-softmax, greedy-epsilon, capture-biased random)
from 20 ladder openings plus random openings, sampled every 3 plies,
plus a DAgger round of 8,000 positions (225,201 rows) from student play.
Total 40,000 labeled positions. Train 36,840, validation 3,160
(game_id mod 10 equals 9, held out from initial only). Training loss:
cross-entropy to soft targets softmax(score/90) plus value MSE to
tanh(score/400), blowout positions downweighted to 0.25.

Matches: 40 games per pairing, 20 ladder openings, colours swapped.
Tactics: the 21 kept puzzles from the TinyChess tactics suite, one move
each, solved if the played move equals the best move or gives checkmate.
Teacher handicaps are wall-clock milliseconds per move for the hand
search teacher. Exact INT8 bytes are the weight file size: parameters
plus 16 bytes of float32 group scales.

## Ladder (INT8 students, 40 games each)

| Engine | INT8 bytes | Tactics /21 | vs greedy | vs PST | vs teacher handicap | Teacher agreement (val) |
|---|---:|---:|---:|---:|---:|---:|
| PST baseline (no search) | hand table | 5 | 50.0% (2-36-2) | n/a | 2.5% vs 5 ms (0-2-38) | 38.64%, regret 78.7cp |
| greedy baseline (no search) | hand eval | 5 | n/a | 50.0% (2-36-2) | 0.0% vs 5 ms (0-0-40) | 42.56%, regret 88.0cp |
| stu765 (H=8) | 769 | 18 | 83.8% (27-13-0) | 73.8% (20-19-1) | 7.5% vs 5 ms (0-6-34) | 46.68%, regret 21.2cp |
| stu2k (H=35) | 2,011 | 17 | 73.8% (19-21-0) | 73.8% (19-21-0) | 20.0% vs 1 ms, 12.5% vs 5 ms, 7.5% vs 50 ms | 47.03%, regret 19.6cp |
| stu8k (H=169) | 8,175 | 17 | 77.5% (22-18-0) | 75.0% (21-18-1) | 6.2% vs 5 ms (0-5-35) | 46.36%, regret 19.0cp |
| stu62k (H=1339) | 61,995 | 17 | 86.2% (29-11-0) | 80.0% (24-16-0) | 5.0% vs 5 ms (1-2-37) | 46.71%, regret 20.5cp |
| teacher depth 3 (search) | hand eval | 19 | n/a | 100% (40-0-0) | n/a | 100% by definition |
| teacher 50 ms (search) | hand eval | 20 | n/a | n/a | n/a | n/a |

Exact INT8 bytes per budget: budget 769 gives 769 bytes (753 params),
budget 2,048 gives 2,011 bytes (1,995 params), budget 8,192 gives 8,175
bytes (8,159 params), budget 62,000 gives 61,995 bytes (61,979
params). The weak-features 2 KB class student is 2,041 bytes (2,025
params, no piece-to-square table). Float versions are 4 bytes per param
with no scale bytes.

## Ablations (2 KB class, vs PST, 40 games)

| Variant | INT8 bytes | Tactics /21 | vs PST | Agreement (val) | Read |
|---|---:|---:|---:|---:|---|
| stu2k full (initial + DAgger) | 2,011 | 17 | 73.8% (19-21-0) | 47.03%, regret 19.6cp | headline |
| no DAgger (initial only) | 2,011 | 17 | 72.5% (19-20-1) | 47.44%, regret 19.4cp | DAgger not needed here |
| equal-total DAgger (same total train positions) | 2,011 | 17 | 66.2% (14-25-1) | 47.06%, regret 19.7cp | same agreement, worse draw luck |
| weak features (6 basic features, no table) | 2,041 | 11 | 47.5% (1-36-3) | 34.21%, regret 83.5cp | rich features are the lesson |
| float32 instead of INT8 | 7,980 float | 17 | 68.8% (16-23-1) | 47.28% float, regret 19.2cp | INT8 is free, diff is draw noise |

## Why the scores cap where they cap

Draw diagnosis from sampled PST games: the student ends up 14 to 24
pawns of material ahead and the draws are threefold repetition. It
captures everything the baseline hangs, then shuffles instead of mating.
Without search there is no mate net, no forced conversion, and no way to
avoid repeating a won position. That is why a student that loses almost
never (2 losses in 320 baseline games across all four sizes)
still scores only about 74 to 84 percent against baselines, and why the
teacher, which searches, beats PST 40-0-0 and crushes the student even
at 1 ms per move.

Agreement also saturates near 47 percent at every size from 769 bytes to
62 KB, with regret near 19 to 21 centipawns. The remaining disagreement
is mostly positions where several moves are close, plus sharp forced
lines the features cannot see. More parameters do not move it. In Hex,
size and DAgger bought real strength. In chess, features buy the tactics
jump (5 to 17 or 18 of 21) and then the wall is search itself.

## Files

- NOTES.md: checkpoint notes from the interrupted run.
- student.c, features.inc, student: student engine and feature code.
- train.py, bench.py, bench_all.py, make_results.py: training, matches,
  tactics, results assembly.
- data/: initial and DAgger labeled positions.
- weights/: float and INT8 weights plus per-student JSON for every size
  and ablation.
- logs/: training logs, bench_all.json, tactics and baseline matches.
- results.json: all weights metadata, matches, tactics and val baselines
  in one file.
