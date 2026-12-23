# Pre-registered protocol (written before any curriculum training run)

Date: 2026-12-23. No em dashes.

## Claim being tested

Cirno post 2026-12-23 (x.com/cirnosad/status/2135617983863283944):
Variant A order training data easy to hard as a gradient before
crystallisation, Variant B hardest examples distributed throughout the
gradient, Variant C only hardest scenarios from the start, always with a
regular control, report findings.

His terms "stacked crystallisation" and "warm layer on top" are not
defined publicly. We do not claim his exact method. Operationalization:
crystallisation = final INT8 quantization of the trained student (no
training after it, benchmarks use the quantized weights). There is no
warm-layer equivalent in our student; we test only the data-ordering
claim, which is the part stated concretely enough to falsify.

## Setup (identical for every variant)

- Student: Hex zero-lookahead H9 + pattern table, 765 INT8 parameter
  bytes, same architecture as stu_h9pat (28-12 vs rave750, 21-19 vs
  rave2000 in the zero-lookahead report).
- Data: same 34,307 teacher-labeled positions (init1-4 + dagger1-2).
  Train 31,032 (game_id mod 10 != 9), validation 3,275 held out.
- Training: 7 epochs, batch 768 positions, Adam, lr 0.01 with the
  original decay, weight decay 1e-4, soft alpha 0.5, temperature 0.35.
  Same number of optimizer steps and same slot count per epoch for
  every variant. Only the order (and for C, the subset) differs.
- Seeds 1 to 5, paired: same weight initialization per seed across all
  four variants.

## Difficulty definition (fixed before training)

Teacher margin m = best candidate score minus second-best candidate
score (16 candidates per position, scores from depth-4 teacher).
Small margin means the teacher nearly tied its top moves: hard.
Tie-breaker: near = number of candidates within 0.35 of the best
(more near-tied moves is harder). Difficulty rank sorts by m ascending,
then near descending. Hardest decile and quartile are taken from this
rank over training positions only. Distribution check before training:
margin median 0.34, 28.6 percent of positions have margin under 0.05.

## Variants (order of the 31,032 slots each epoch)

- Control: random shuffle each epoch (the original recipe).
- A easy-to-hard: positions grouped in difficulty deciles, shuffled
  within each decile, deciles presented easiest first, every epoch.
  Every position seen once per epoch.
- B gradient plus hardest sprinkled: hardest decile held out, the
  remaining 90 percent presented easy-to-hard as in A, hardest-decile
  positions shuffled and inserted at evenly spaced slots throughout
  the epoch. Every position seen once per epoch.
- C hardest only: only the hardest quartile (7,758 unique positions),
  shuffled and cycled to fill the same 31,032 slots each epoch.
  Same steps and compute, one quarter the unique data. That diversity
  loss is inherent to variant C as stated.

## Evaluation

- Validation teacher agreement (float and INT8) on the 3,275 held-out
  positions.
- Play: quantized student vs MCTS-RAVE 750 and 2000 rollouts,
  40 color-swapped games each (20 pairs, 4-ply openings), headline
  seed 12345 (same openings as all prior Hex numbers), plus fresh
  seed 999331, 40 games each, as a robustness check. 160 games per
  trained model, 20 models, 3,200 games total.
- Analysis: per-variant mean wins across 5 seeds, paired difference
  versus control per seed, seed-to-seed standard deviation. An
  ordering effect is only claimed if it is consistent across seeds
  and larger than seed noise. 40-game rows alone swing about plus or
  minus 3 wins by binomial noise, so single-seed claims are banned.
