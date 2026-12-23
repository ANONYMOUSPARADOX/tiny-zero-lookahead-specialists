# PUSH HEX: stronger tiny engine vs MCTS-RAVE

Run 2026-12-23. All numbers below are from actual runs in this directory
(`benchmark.log`, `results.json`). No em dashes were used, per standing rule.

## Protocol

Color-swapped pairs. Each pair uses one random 4-ply opening (seed 12345 plus
pair index, the same openings for every pairing); in game 1 engine A plays
Black, in game 2 engine A plays White with the same opening cells. Black
connects top to bottom, White connects left to right. Neighbours of (r,c):
(-1,0), (1,0), (0,-1), (0,1), (-1,1), (1,-1). Main pairings are 20 pairs
(40 games), including at 2000 rollouts. Ablations are 10 pairs (20 games)
against RAVE at 750 rollouts, using the first 10 openings, so ablation
numbers are not directly paired with the full 40-game baselines.
Timing is per side, measured inside the harness on a shared and throttled
CPU, so ms/game is order-of-magnitude only.

## What was built

MCTS-RAVE (`hex2.c`): AMAF statistics for every child whose move was played
later in the simulation by the player to move at that node, RAVE bias
beta = sqrt(k / (3*n_child + k)) with k = 100, value =
(1-beta)*Q + beta*Q_rave + C*sqrt(ln N_parent / n_child) with C = 0.7,
uniform random playouts (fill the board, check connection). Plain UCT is the
identical code with beta forced to 0.

Tiny engine, structural evaluation, zero learned parameters in the final
version:

- Connection distance d: minimum empty cells needed to connect (0-1 BFS,
  own stones cost 0, empty cost 1, opponent stones are walls). This is the
  primary term, as an integer difference. An earlier nonlinear distance
  weighting plus large potential and virtual-connection terms was tested and
  was catastrophic (0/20 against tonight's engine at full width depth 2);
  the final design keeps every secondary term smaller than one distance
  unit, except a completed virtual connection.
- Virtual connections (H-search lite): own-stone components plus the two
  edge supernodes merge when they share at least two common empty neighbours
  (a bridge: opponent takes one carrier, we take the other). Distance is
  then recomputed over merged components, giving dv. A completed virtual
  connection (dv = 0) gets a large bonus because it is a proven eventual
  connection. Bridge merge count is a small extra term.
- Soft distance: Dijkstra where entering an empty cell costs 10, minus 2 per
  adjacent own stone, plus 2 per adjacent opponent stone (clamped 4 to 18).
  Bridge carriers are cheap, contested cells are expensive.
- Critical-cell term (zero-lookahead variant only): if the opponent has
  exactly one cell whose occupation raises their connection distance, the
  side to move can block it, so the evaluation credits that. This
  approximates the reply that 1-ply play cannot see, and it is the main
  reason tiny0 is much slower per game than its nocrit ablation.

Variants:

- tiny0, zero lookahead: 1-ply argmax over the evaluation of the resulting
  position, like the claimed format.
- tinyS, search variant: candidate-pruned alpha-beta, depth 4 (root 16
  candidates, then 11, 9, 8; candidates ranked by shortest-path membership,
  blocking value, adjacency, bridge creation, centrality).

Learned weights were trained and measured, then rejected for the final
engine because they reduced playing strength:

- Move-pattern table: 6-neighbourhood own/opp/empty pattern of a candidate
  move, canonicalised under 180-degree rotation, 378 distinct patterns,
  378 INT8 parameter bytes. Structured perceptron imitating depth-4 search
  on 3000 self-play positions raised teacher agreement from 49.4%
  (structural 1-ply) to 52.3% (validation, quantized), but in play
  tiny0_pat scored 5-15 against RAVE750 where tiny0 scored 15-25 over
  40 games (ablation subset 20 games).
- Learned value: logistic regression over pattern-count difference
  (378 INT8 bytes) plus a positional table (81 INT8 bytes), 459 parameter
  bytes total, on 15473 positions from 600 self-play games. Validation
  accuracy was 56.8% for the full model against 65.6% for structural
  features only; the pattern-count features overfit the self-play games.
  In play tiny0_learnadd also scored 5-15 against RAVE750.

Size accounting, honest and separate:

- Final engine parameter bytes: 0. Hand-set scalar constants live in code.
- Learned variants, for comparison: 378 bytes (move pattern) and 459 bytes
  (learned value), both INT8, both worse in play.
- Code bytes: `hex2.c` is 54411 bytes of source in total, which includes
  RAVE, UCT, tonight's engine port, the benchmark harness and both training
  routines. The core before the MCTS section (board, evaluation, virtual
  connections, candidate generation, both tiny variants, tonight's engine)
  is 29453 bytes. Compiled text section is 36451 bytes. Nobody should call
  this a sub-kilobyte engine; only the parameter count is sub-kilobyte, and
  it is zero because structure is doing the work.

## Sanity checks: is the RAVE opponent real?

| Pairing (A vs B) | A-B wins | Games | A win rate | Wilson 95% | ms/game A | ms/game B |
|---|---|---|---|---|---|---|
| rave250 vs uct250 | 40-0 | 40 | 100.0% | 91.2 to 100.0 | 84 | 51 |
| rave750 vs uct750 | 40-0 | 40 | 100.0% | 91.2 to 100.0 | 110 | 65 |
| rave250 vs random | 20-0 | 20 | 100.0% | 83.9 to 100.0 | 35 | 0 |
| uct250 vs random | 20-0 | 20 | 100.0% | 83.9 to 100.0 | 36 | 0 |
| old vs rave750 | 7-13 | 20 | 35.0% | 18.1 to 56.7 | 277 | 158 |
| old vs rave2000 | 8-12 | 20 | 40.0% | 21.9 to 61.3 | 261 | 444 |

RAVE beat plain UCT 40-0 at both 250 and 750 rollouts, and both beat random
20-0. Tonight's engine, which beat plain UCT 16/20 at 2000 rollouts in the
earlier test, lost to RAVE at 750 (7-13) and at 2000 (8-12). So RAVE here is
a materially stronger opponent than the plain UCT from tonight, and the
sanity direction is correct with large margins.

## Main results

| Pairing (A vs B) | A-B wins | Games | A win rate | Wilson 95% | ms/game A | ms/game B |
|---|---|---|---|---|---|---|
| tiny0 vs rave250 | 35-5 | 40 | 87.5% | 73.9 to 94.5 | 238 | 44 |
| tiny0 vs rave750 | 15-25 | 40 | 37.5% | 24.2 to 53.0 | 97 | 85 |
| tiny0 vs rave2000 | 14-26 | 40 | 35.0% | 22.1 to 50.5 | 182 | 363 |
| tinyS vs rave250 | 39-1 | 40 | 97.5% | 87.1 to 99.6 | 399 | 28 |
| tinyS vs rave750 | 37-3 | 40 | 92.5% | 80.1 to 97.4 | 372 | 103 |
| tinyS vs rave2000 | 37-3 | 40 | 92.5% | 80.1 to 97.4 | 519 | 297 |
| tiny0 vs old | 17-23 | 40 | 42.5% | 28.5 to 57.8 | 104 | 185 |
| tinyS vs old | 39-1 | 40 | 97.5% | 87.1 to 99.6 | 491 | 254 |

Headline: the search variant beat RAVE 39-1 at 250, 37-3 at 750 and 37-3 at
2000 rollouts, and beat tonight's engine 39-1. The zero-lookahead variant
beat RAVE250 35-5 but lost at 750 (15-25) and 2000 (14-26), and lost to
tonight's 2-ply engine 17-23. Depth is doing most of the work: going from
1-ply to depth-4 candidate search moved the RAVE750 result from 37.5% to
92.5%.

## Ablations (20 games each vs RAVE750)

| Pairing (A vs B) | A-B wins | Games | A win rate | Wilson 95% | ms/game A | ms/game B |
|---|---|---|---|---|---|---|
| tinyS_novc vs rave750 | 17-3 | 20 | 85.0% | 64.0 to 94.8 | 610 | 267 |
| tinyS_nosd vs rave750 | 18-2 | 20 | 90.0% | 69.9 to 97.2 | 364 | 141 |
| tinyS_pat vs rave750 | 18-2 | 20 | 90.0% | 69.9 to 97.2 | 243 | 57 |
| tiny0_novc vs rave750 | 8-12 | 20 | 40.0% | 21.9 to 61.3 | 105 | 108 |
| tiny0_nocrit vs rave750 | 8-12 | 20 | 40.0% | 21.9 to 61.3 | 38 | 123 |
| tiny0_pat vs rave750 | 5-15 | 20 | 25.0% | 11.2 to 46.9 | 146 | 111 |
| tiny0_learnadd vs rave750 | 5-15 | 20 | 25.0% | 11.2 to 46.9 | 242 | 116 |

Baselines for comparison: tinyS 37-3 over 40 games (92.5%), tiny0 15-25 over
40 games (37.5%) against RAVE750. Removing virtual connections from the
search variant gave 17-3 (85.0%), removing soft distance 18-2 (90.0%),
adding the learned move-pattern bonus 18-2 (90.0%): all within noise of the
baseline at 20 games, with virtual-connection removal the largest drop.
For tiny0, removing virtual connections or the critical-cell term each gave
8-12 (40.0%), while adding either learned table dropped it to 5-15 (25.0%).
Removing search entirely is the tiny0 row of the main table: 37.5% against
RAVE750 instead of 92.5%. That is the largest single effect in the whole
experiment.

## Verdict against the Shaun claim

Claimed: 769-byte INT8 strategy layer, zero lookahead, 60-0 against
MCTS-RAVE at 250/750/2000 rollouts on 9x9.

What we reached:

- With search allowed, we are in the same territory on results: 39-1, 37-3,
  37-3 against a RAVE implementation that itself beat plain UCT 40-0. A
  heavy win against MCTS-RAVE on 9x9 Hex is clearly achievable with
  connection structure plus shallow search, at zero learned parameters.
- Without lookahead, we are not close: 35-5 at 250 rollouts, but 15-25 at
  750 and 14-26 at 2000. That is nowhere near 60-0 across rollout levels.
  Our learned tables at 378 and 459 INT8 bytes, which are the same size
  class as the claimed 769 bytes, made zero-lookahead play worse, not
  better. Whatever Shaun's layer is, if the claim is accurate it encodes
  something our hand evaluation and our two learned attempts do not: most
  plausibly a much better trained value or policy representation, a
  stronger virtual-connection solver inside the evaluation (full H-search
  rather than our bridge-only version), or a weaker RAVE opponent than
  ours (different k, exploration constant, playout policy, or rollout
  counting).

What remains unverified in his claim: everything artifact-level. No code,
no weights, no game records, no RAVE parameters, no opening protocol, no
color-swap statement. Our result shows the search version of the claim is
plausible in kind and the zero-lookahead 60-0 version is not reproduced by
a strong structural evaluation plus two honest learned attempts at similar
parameter size. That does not disprove his layer; it sets the bar his
artifacts would need to clear. Publish the 769 bytes and the 60 game
records with RAVE settings, and it becomes testable in an afternoon.

## Files

- `hex2.c`: tiny engine (both variants), MCTS-RAVE, plain UCT, tonight's
  engine port, pattern training, self-play data generation, benchmark mode.
- `weights.h`: learned move-pattern table, 378 INT8 bytes (rejected).
- `weights2.h`: learned value tables, 459 INT8 bytes (rejected).
- `train_value.py`: logistic regression training for the learned value.
- `benchmark.py`: pairing driver with checkpointing.
- `results.json`: all numbers, protocol, sizes, training summaries.
- `benchmark.log`: raw benchmark output.
- `value_data.bin`, `value_train.json`: self-play training data and metrics.

Build: `gcc -O2 -march=native -o hex2 hex2.c -lm`, then
`python3 benchmark.py`.
