# Cirno curriculum variants test: report

Date: 2026-12-23. No em dashes anywhere, per standing rule.
Protocol was pre-registered in PROTOCOL.md before any training run.

## Simple words summary for Aamir

Bro, tested exactly as Cirno asked: A easy to hard, B hardest sprinkled
through the gradient, C only hardest, plus regular random control.
Same 765-byte Hex student, same data, same training steps, only the
order changed. Five seeds each, 160 games per model against strong
RAVE, 3,200 games total.

Verdict: ordering did not beat random. A and B landed a hair below
control, inside seed noise. C was a disaster, far below control on
every single seed. Random shuffle stays champion.

| Variant | Wins per 160 games, mean of 5 seeds | Win rate | Teacher agreement |
|---|---|---|---|
| Control random | 101.0 (sd 2.7) | 63.1% | 58.76% |
| A easy to hard | 99.6 (sd 1.8) | 62.2% | 58.50% |
| B gradient + hardest sprinkled | 99.6 (sd 1.5) | 62.2% | 58.16% |
| C hardest only | 70.2 (sd 8.3) | 43.9% | 56.66% |

Paired against control, same seed: A minus 1.4 wins per 160 (seeds
-2, -4, -4, +2, +1), B minus 1.4 (seeds +1, -4, -4, -2, +2),
C minus 30.8 (seeds -36, -31, -36, -17, -34). A and B differences are
smaller than seed noise (t about -1.1, 5 seeds). C is real harm
(t about -8.6, negative on all 5 seeds, agreement down 2.1 points).

## What we actually tested (honest operationalization)

Cirno terms "stacked crystallisation" and "warm layer on top" are not
defined publicly, so this is not claimed as his exact method. We
operationalized crystallisation as final INT8 quantization (benchmarks
used quantized weights, no training after). There is no warm-layer
equivalent in our student. The data-ordering claim is the concrete,
falsifiable part, and that is what was tested.

- Student: Hex zero-lookahead H9 + pattern, 765 INT8 bytes, identical
  to stu_h9pat. Sanity: control seed 1 reproduced 28-12 vs rave750 on
  headline openings, matching the earlier student exactly.
- Data: same 34,307 teacher-labeled positions, 31,032 train, 3,275
  validation. 7 epochs, batch 768, 287 optimizer steps every variant.
- Difficulty, fixed before training: teacher margin (best minus
  second-best candidate score). Small margin is hard. Tie-breaker:
  count of candidates within 0.35 of best. Hardest decile margin is
  0.0 with on average 14.5 of 16 candidates near-tied. Hardest
  quartile margin is at most 0.04.
- A: difficulty deciles easiest first, shuffled within decile, each
  epoch. B: hardest decile sprinkled evenly through an easy-to-hard
  gradient of the rest. C: hardest quartile only (7,758 unique
  positions) cycled to fill the same slots. Control: random shuffle.
- Play: vs RAVE 750 and 2000, 40 color-swapped games each on headline
  seed 12345 and fresh seed 999331. Per-cell means of 5 seeds, wins
  per 40: control 28.4 / 26.0 / 21.0 / 25.6; A 27.0 / 24.8 / 21.0 /
  26.8; B 27.2 / 24.2 / 21.8 / 26.4; C 15.2 / 17.6 / 16.6 / 20.8
  (rave750 headline, rave750 fresh, rave2000 headline, rave2000 fresh).

## Why C failed, and why A/B did nothing

Hardest by teacher margin means the teacher itself nearly ties its top
moves: 14.5 of 16 candidates near-tied in the hardest decile. Those
positions carry flat, ambiguous soft targets. Training only on them
also throws away three quarters of the position diversity, so the
student drifts off-distribution in real games. Agreement fell 2.1
points and play collapsed 19 win-rate points. Ambiguous is not the
same as instructive.

A and B saw every position every epoch, same as control, so after 7
epochs the ordering washed out. Agreement was slightly below control
for both (A minus 0.26 points, B minus 0.60, paired means), play was
statistically tied. If a curriculum effect exists in this setup, it
is smaller than about 2 wins per 160 games, under 1.5 win-rate points.

## Limits and what this does not settle

- Curriculum was within-epoch ordering repeated 7 times, not a
  progressive schedule that adds harder data over training and ends
  on the full mix. A progressive variant remains untested.
- Difficulty equals teacher ambiguity. A different difficulty notion,
  for example student error early in training, or game phase, could
  behave differently. Easiest decile positions are mostly forced wins
  (mean margin 17.9), so our gradient runs from forced to ambiguous.
- One architecture, one size, one game, 5 seeds. Chess secondary was
  not run: its pipeline selects the best epoch on validation, which
  would confound an ordering test, and its play numbers are dominated
  by mate-conversion draws. Hex was the clean primary.
- If Cirno crystallisation and warm layer change the training dynamics
  themselves, ordering could matter there and not here. That claim
  needs his definitions to test. On the plain ordering claim as
  stated, with a control as he asked: no gain, and hardest-only is
  actively harmful.

## Files

- PROTOCOL.md: pre-registered design, difficulty definition, analysis rule.
- train_curriculum.py, bench_all.py, analyze.py: full pipeline.
- results.json: summary. results/train_results.json: per-model
  agreement and history. results/bench_results.json: all 80 pairings.
- weights/: 20 trained students, float and INT8.
