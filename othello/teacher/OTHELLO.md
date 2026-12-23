# Pattern Othello engine at Cirno scale

Run 2026-12-23. All numbers below are from actual runs in this directory.
No Egaroucid games were run. See the Egaroucid section.

## Headline

- Parameter bytes: 62,435 int8 weights. Params file: 62,437 bytes
  (2 byte header with scale). Target was about 64 KB to mirror the
  claimed 63.8 KB.
- Training: 64,000 games, 3,194,498 labelled positions, 778 seconds
  of round wall time (13.0 minutes) on this shared CPU box, 4 threads
  on about 1.5 effective CPUs. No GPU.
- Main engine: pattern evaluator, 50 ms per move budget (about 38 ms
  per move actual, opening moves excluded), exact solve at 14 or
  fewer empties.
- Vs tonight's tiny engine (64 byte table, depth 5): 40W 0D 0L,
  score 100%, average margin +42.7 discs.
- Vs deeper simple search (disc plus mobility, depth 6): 40W 0D 0L,
  score 100%, average margin +42.6.
- Equal clock vs simple search, both 50 ms per move and solve at 14:
  39W 0D 1L, score 97.5%, average margin +32.1. The simple engine
  searched deeper (average depth 8.33 vs 7.90, more nodes) and still
  lost heavily. The evaluator is doing the work.
- Pattern at 50 ms vs simple at 200 ms (4x clock for simple):
  33W 0D 7L, score 82.5%, average margin +25.3.
- Ceiling reference, same evaluator at 200 ms and solve at 16 vs main
  at 50 ms and solve at 14: ceiling scored 67.5% (26W 2D 12L),
  average margin +6.9. Our engine is nowhere near saturated against
  itself with more time.

## Evaluator design

Logistello style pattern evaluator, 5 stages by empties
(45+, 35-44, 25-34, 15-24, 14 or fewer). Per stage, pattern types:

| Pattern | Instances | Stored weights |
|---|---:|---:|
| Edge row/column length 8 | 4 | 1,640 |
| Second row/column length 8 | 4 | 1,640 |
| Inner rows/columns length 8 (rows and cols 2-5 shared) | 8 | 1,640 |
| Diagonal length 8 | 2 | 1,640 |
| Diagonal length 7 | 4 | 560 |
| Diagonal length 6 | 4 | 182 |
| Diagonal length 5 | 4 | 65 |
| Diagonal length 4 | 4 | 20 |
| Corner 3x3 | 4 | 5,096 |
| Total per stage | 38 | 12,483 |

Weights are tied under reversal or transpose symmetry and under
colour swap antisymmetry, w(swap(c)) = -w(c). That tying is what
makes 62 KB cover this pattern set: the expanded configuration space
is 49,167 entries per stage, stored as 12,483 canonical weights.
Plus 4 feature weights per stage (mobility difference, potential
mobility difference, disc difference, side to move bias), 20 bytes.
Total 5 x 12,483 + 20 = 62,435 parameter bytes.

Quantization is int8 with scale 13 (one unit is 1/13 disc), chosen
by holdout RMSE over scales 1 to 32. Four weights clipped at 127,
max absolute float weight 11.04 discs. Quantized holdout RMSE 20.76
vs float 20.82, so quantization cost nothing measurable here. A
Q1.15 style int16 version of the same weights would be about
124.9 KB, double the budget, unless the pattern set were halved.

Honest size caveat: 62,435 is parameter bytes, not runtime memory.
At startup the engine expands weights to an int16 table of
5 x 49,167 x 2 = 491,670 bytes, builds pattern extraction tables of
about 2.3 MB, and uses a 16 MB transposition table per engine.
Source is 66 KB of C, binary 76 KB. If a size claim counts total
runtime memory or code, ours is larger than 63.8 KB. If it counts
learned parameters, ours matches the claim's scale.

## Training

Self play in C, positions labelled by final disc difference from the
side to move perspective, clipped to plus or minus 48, fit by Adam
on squared error, one update per pattern instance occurrence.
Games start with 6 to 14 random opening plies, then epsilon greedy
play, exact solve at 10 or fewer empties during generation.
Four threads train local copies per round and weights are averaged
each round (model averaging). Rounds of 4,000 games:

- Rounds 0-2: teacher is tonight's tiny evaluator at depth 4,
  epsilon 0.15 down to 0.116, 12,000 games.
- Rounds 3-15: pattern self play at depth 4, epsilon 0.102 down to
  0.03, 52,000 games. Learning rate 0.01 decaying by 0.93 per round
  to 0.0034.
- A runtime restart interrupted the first run after round 2.
  Training resumed from the round 2 checkpoint with optimizer state
  reset. This is recorded in train_main.log.

Final round training RMSE 18.35 discs (pre-update, on self play
labels). Holdout is 49,881 positions from 1,000 games of tiny depth
4 with epsilon 0.1, never trained on. Final float weights on
holdout: MAE 16.41, RMSE 20.82, correlation 0.564, sign accuracy
70.1%. Label standard deviation is 24.5 discs and a zero predictor
has MAE 20.43, so the evaluator explains a real but modest share of
final margin variance. By stage, correlation rises from 0.22 in the
earliest stage to 0.83 in the last. Holdout metrics got worse during
self play rounds while playing strength rose (final weights beat the
12,000 game checkpoint 77.5% at equal depth 6), because self play
positions and margins drift away from the tiny teacher distribution
the holdout came from. Playing strength, not holdout margin
prediction, is the metric that improved.

## Search

Negamax alpha-beta with principal variation search, hash
transposition table (2^20 entries per engine), history plus static
positional move ordering, opponent mobility ordering at 16 or fewer
empties, iterative deepening under a ms per move budget or fixed
depth, exact disc difference solve at the stated empties threshold.
Pass does not consume depth, matching tonight's Python baselines.

Correctness checks: perft depth 6 = 8,200 and depth 8 = 390,216,
matching known values. Search values at depth 8 matched a plain
alpha-beta reference on 20 pattern positions and 20 tiny positions
with zero mismatches, after fixing two real bugs the self test
found: weak transposition table hash keys with structural
collisions, and fail-soft bound storage. C replicas of tonight's
baselines match the Python evaluators exactly on 30 of 30 sampled
positions, with move agreement 29 of 30 for both tiny depth 5 and
simple depth 6 (tie breaking differs).

Speed on a 48 empty bench position: depth 8 in 175,318 nodes and
53.9 ms, about 3.25 million nodes per second. Pattern extraction
uses BMI2 PEXT when compiled with it, with a portable loop fallback
in source.

## Benchmarks

Every pairing: 20 random 6 ply openings, seed 12345, each opening
played twice with colours swapped, 40 games, single threaded so
time budgets are honest. Same openings across pairings, so pairings
are correlated with each other. Random 6 ply openings are often
unbalanced, which inflates margins. Score intervals are Wilson 95%
on score. Elo differences are score based estimates against that
opponent only, not absolute ratings.

| Pairing (A vs B) | W-D-L for A | Score A | Margin A | ms/move A | ms/move B |
|---|---:|---:|---:|---:|---:|
| Pattern 50 ms solve14 vs tiny depth5 | 40-0-0 | 100% | +42.7 | 37.2 | 0.5 |
| Pattern 50 ms solve14 vs simple depth6 | 40-0-0 | 100% | +42.6 | 38.2 | 2.2 |
| Pattern 50 ms vs simple 50 ms, equal clock, both solve14 | 39-0-1 | 97.5% | +32.1 | 38.8 | 39.6 |
| Pattern 50 ms vs simple 200 ms, both solve14 | 33-0-7 | 82.5% | +25.3 | 38.6 | 152.4 |
| Pattern depth6 solve12 vs tiny depth5 | 39-0-1 | 97.5% | +38.4 | 2.0 | 0.4 |
| Pattern depth6 solve12 vs simple depth6 | 39-0-1 | 97.5% | +38.1 | 2.5 | 2.2 |
| Pattern depth6 solve12 vs simple depth8 solve12 | 39-0-1 | 97.5% | +28.5 | 2.8 | 25.8 |
| Pattern 50 ms vs pattern 25 ms, both solve14 | 30-2-8 | 77.5% | +8.5 | 38.4 | 20.1 |
| Ceiling pattern 200 ms solve16 vs main 50 ms solve14 | 26-2-12 | 67.5% | +6.9 | 149.1 | 38.9 |
| Final weights vs 12k game checkpoint, both depth6 solve12 | 30-2-8 | 77.5% | +17.7 | 2.6 | 2.7 |

The first two pairings give our engine a large time advantage over
tonight's baselines as specified. The equal clock, depth matched,
and 4x clock handicap pairings are the fairer evidence that the
pattern evaluator itself is worth a great deal: about 636 Elo by
score estimate against disc plus mobility at equal clock in this
40 game sample, with the interval capped by sample size.

## Ablations

Each ablation is the ablated engine against the full main engine,
both 50 ms per move, solve14 unless stated, 40 paired games.
Reported from the full engine side.

| Ablation | Full W-D-L | Full score | Full margin | Reading |
|---|---:|---:|---:|---|
| No pattern weights, features only | 40-0-0 | 100% | +29.0 | Patterns are almost all of the strength. The ablated engine searched deeper and still lost every game. |
| Single phase, middle stage weights everywhere | 30-2-8 | 77.5% | +8.8 | Stage weights are worth a large chunk. Note the ablated engine uses only one fifth of the parameters. |
| Halved time, 25 ms vs 50 ms | 30-2-8 | 77.5% | +8.5 | Doubling time is worth about 215 Elo by score estimate here. |
| No endgame solve, solve0 vs solve14 | 19-2-19 | 50.0% | +0.3 | No measurable gain from exact solve at 14 in this sample. At 50 ms the no-solve engine already searches deep enough in the endgame that exact solving adds little. Timing jitter also makes the two sides diverge before the endgame. |

## Egaroucid

Checked the official source only. git ls-remote to
github.com/Nyanyan/Egaroucid works, so network and git are
available. GitHub API: repository size 2,432,698 KB (about 2.4 GB),
C++, GPL-3.0, latest release v7.8.4 published 2026-10-30. Release
assets are Windows only: a 220,458,437 byte installer and portable
zips of about 88.9 MB each. There is no Linux binary in the
official release. Building the full C++ engine plus its evaluation
data from a 2.4 GB repo was not reasonable in this VM with about
8 GB RAM mostly used. Egaroucid was not obtained, not built, and
not run. No Egaroucid result is claimed anywhere in this report.

## Verdict

What this gets toward Cirno territory:

- Size and training time scale are believable. A 62.4 KB int8
  pattern evaluator trained in 13 minutes on a shared CPU, with no
  GPU, crushes naive evaluators: 100% against tonight's tiny engine
  and against depth 6 simple search, 97.5% at equal clock against
  simple search, 82.5% giving simple search 4x the clock. Pattern
  structure plus symmetry tying is extremely parameter efficient,
  exactly as the claim's spirit suggests.
- The evaluator, not search depth, is the main asset. Depth 6
  pattern beat depth 8 simple 97.5% while using about one tenth of
  the time per move.

What it does not show:

- Anything about beating a world class engine. Our strongest
  available opponent is our own engine with 4x time, and it beat the
  main engine 67.5%. More training also still helps a lot: final
  weights beat the 12k checkpoint 77.5%. An engine still gaining
  this much from time and training is far from a plateau where it
  could dominate the best existing engine.
- 100% over 2,176 paired games against Egaroucid Level 20 implies a
  per game win probability above roughly 99.8%, an Elo gap of about
  1,000 points over the strongest available engine. Nothing here
  touches that. Our 40 game samples cannot even resolve gaps that
  large, and our opponents are weak by design.

What the claim would require beyond this build: much stronger
training than 64,000 depth 4 self play games (more games, deeper
self play, a win probability objective, or training on strong game
records), a richer pattern set squeezed into the same bytes or
finer quantization used well, far deeper and more selective search
than depth 8 at 50 ms, earlier exact endgame solving, and clarity
on what the 63.8 KB counts (parameters only, or code and runtime
tables too) and on match conditions. Those are all engineering
possibilities, not impossibilities. But on tonight's evidence, a
62 KB pattern engine being very strong is demonstrated, while
100% against Egaroucid Level 20 remains extraordinary and
unverified until the engine or game records are released for an
independent rerun at a fixed time control.

## Limits

- 40 games per pairing, same 20 openings reused across pairings,
  random 6 ply openings that inflate margins. Treat scores as
  directional, intervals are in results.json.
- Time budgets are wall clock on a shared CPU. Actual ms per move
  is reported per pairing. Solve moves are exempt from the budget
  and are included in actual ms per move.
- No external strong engine was available. Absolute Elo is unknown.
- Training labels are final margins under epsilon greedy depth 4
  play, which rewards margin chasing against blunders. A win
  probability objective would likely calibrate better for strong
  play.
- Pattern set omits 2x5 corner patterns and shares inner line
  weights across rows and columns 2 to 5 to fit the size budget.

## Files

- othello.c: engine, training, quantization, match runner, self tests.
- params.bin: 62,437 byte quantized parameter file (scale 13).
- weights_main_latest.bin and weights_main_r0.bin to r15.bin: float
  checkpoints per round.
- train_main.log: per round training log with games, positions,
  RMSE, holdout metrics, feature weights.
- holdout.bin: 49,881 holdout positions.
- info.json, validate.json, quantize.json: pattern counts, holdout
  validation, quantization result.
- results/*.json: one file per pairing with margins per game.
- results.json: assembled results with Wilson intervals and Elo
  estimates.
- run_benchmarks.sh, make_results.py: benchmark runner and assembly.
- probe_params.bin, probe_self_latest.bin, smoke_params.bin,
  smoke_latest.bin: earlier checkpoints used for progression checks.

Rebuild: gcc -O3 -march=native -o othello othello.c -lm -lpthread
