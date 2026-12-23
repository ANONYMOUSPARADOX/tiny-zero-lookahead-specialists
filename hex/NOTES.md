# Distillation attack on zero-lookahead Hex

Work in progress. Numbers below are from actual runs in this directory.
No em dashes were used, per standing rule.

## Protocol

Benchmarks: color-swapped pairs, random 4-ply openings, seed 12345.
Note on openings: HEX.md text says seed 12345 plus pair index, but the
actual hex2.c harness uses make_opening(seed + 1000003 * pair). This run
uses the harness code as-is, so openings match the earlier tiny0/tinyS
numbers exactly. Headline pairings 20 pairs (40 games), secondary 10
pairs (20 games).

## Method

- Teacher: tinyS depth 4 (16 root candidates). Candidate scores: alpha
  window pass, then re-search with alpha = best - 1.2 for competitive
  candidates, so scores above best - 1.2 are exact.
- Student: zero lookahead. Per legal move, 40 structural features
  (before/after distance, virtual-connection distance, soft distance,
  excess, neighbour and bridge counts, win cells, critical cells,
  structural evaluate() score and delta, global features), scored by a
  1-hidden-layer MLP (tanh), argmax. Optional 378-entry pattern table.
  Same C feature code in data generation and in the student engine.
- Training: numpy only, Adam, cross-entropy over legal moves, mixture
  of hard teacher move and soft targets from teacher candidate scores.
- Data: games of tinyS vs tinyS, tinyS vs rave750, tiny0 vs rave750,
  tinyS vs tiny0, rave750 vs tiny0, random openings 0 to 8 plies,
  8 percent epsilon-random moves, every visited position with at least
  12 empties labeled by the teacher. Then one DAgger round: student
  rollouts vs rave750 and tinyS, visited positions labeled, retrain.
- Size accounting: INT8 parameter bytes = all weights and biases at
  1 byte each, plus pattern table if present, plus 4 float16 scales
  (8 bytes). Feature normalization scales are fixed constants in code,
  not learned parameters, same accounting as the structural engine.
  Float32 versions are 4 bytes per parameter.
- Speed work in distill.c only (hex2.c copy untouched): bitboard
  distance fields, circular Dial soft distance, cached bridge-merge
  counts, exact transposition caches. Verified identical: generated
  data file hash and tinyS/tiny0 bench results unchanged.

## Results

Data: 27307 initial positions plus 7000 DAgger positions, 34307 total,
2.16M legal-move feature vectors. The initial target was 30000 initial
positions; generation was stopped at 27307 because of CPU contention on
the shared machine, and the DAgger round brought the labeled total past
30000. Validation slice is game_id mod 10 == 9 (3275 positions).
Structural evaluate() argmax (tiny0-like) teacher agreement on that
slice is 42.7 percent. Students reach 58.8 to 63.1 percent.

Ladder, headline protocol seed 12345. Wins-losses from student side.

| Variant | INT8 bytes | vs rave750 | vs rave2000 | vs tiny0 | Val agree |
|---|---|---|---|---|---|
| stu_h9pat (H9+pat) | 765 | 28-12 /40 | 21-19 /40 | 17-3 /20 | 58.8% |
| stu_h18 (H18) | 765 | 7-13 /20 | not run | not run | 59.2% |
| stu_h39pat (H39+pat) | 2025 | 32-8 /40 | 29-11 /40 | 34-6 /40 | 61.5% |
| stu_h48 (H48) | 2025 | 13-7 /20 | not run | not run | 61.2% |
| stu_h186pat (H186+pat) | 8199 | 33-7 /40 | 26-14 /40 | 16-4 /20 | 63.1% |
| stu_h195 (H195) | 8199 | 13-7 /20 | not run | not run | 62.7% |

Baselines on the same openings: tiny0 vs rave750 re-run here gave
15-25 /40, exactly the HEX.md number, and tinyS (teacher) was 37-3
against both rave750 and rave2000 in HEX.md. So the 2025-byte student
recovers most of the depth-4 search advantage with zero lookahead:
32-8 and 29-11 where tiny0 scored 15-25 and 14-26. The 765-byte
pattern variant is also clearly winning against rave750 (28-12) and
about even against rave2000 (21-19). This is far stronger than the
earlier 378/459-byte learned tables, which made tiny0 worse (5-15 in
20 games). The difference here is rich after-move structural features,
soft targets from teacher candidate scores, 34k labeled positions, and
the DAgger round.

Selection protocol (seed 999, 20 games vs rave750, used only for
interim checks): interim student trained on 4841 positions already went
11-9 (H48) and 13-7 (H39+pat) where tiny0 went 5-15. Final variants
scored 12-8 to 14-6 there. Note stu_h18 scored 14-6 on selection
openings but 7-13 on the first 20 headline games, a reminder that
20-game numbers swing a lot; the 40-game rows are the ones to trust.

DAgger effect, same config (H39+pat), same epochs: trained on initial
data only, 28-12 /40 vs rave750 headline and 13-7 /20 selection;
with the 7000 DAgger positions added, 32-8 /40 and 14-6 /20.
Teacher agreement on held-out DAgger positions rose from 60.3 to
61.4 percent. Caveat: the DAgger model also saw 7000 more positions
in total, so part of the gain may be plain data volume, not only
distribution correction.

Quantization: INT8 stu_h39pat_q scored 32-8 /40 vs rave750, identical
record to float, and 16-4 /20 vs rave2000. Validation agreement moved
by at most 0.06 percentage points for every variant. Per-tensor INT8
with float16 scales is effectively free at these sizes.

Honest failures and limits:

- Not 60-0. Against rave2000 the best student is 29-11 (2025 bytes)
  and 26-14 (8199 bytes), well short of the teacher 37-3 and of any
  clean sweep claim. The 765-byte variant is only 21-19 vs rave2000.
- Pattern table on/off at equal bytes: pattern variants were better
  in play at 765 bytes (28-12 vs 7-13 in 20 games, noisy) and similar
  at 2025 and 8199 bytes by agreement. Agreement alone did not rank
  play strength perfectly (H18 agreement above H9+pat, play worse).
- Residual variant (score = eval_after + MLP) at interim scale gave
  11-9 selection, no better than plain MLP, and was not carried to
  final training.
- Teacher candidate scores for clearly losing moves are upper bounds,
  not exact; soft targets use them as-is. Competitive scores above
  best minus 1.2 are exact.
- Features are quantized to int8 (step 1/48) in the training dump;
  the student engine uses float features. The mismatch is small and
  quantization results suggest it does not matter, but it is there.
- One DAgger round only, from an interim student. A second round from
  the final student, more epochs, and a second seed for the headline
  pairing are the obvious next steps. Training was 7 epochs; val
  agreement was still rising slowly at the end for large variants.
- Student move time is similar to tiny0 (feature extraction evaluates
  every legal move structurally); zero lookahead here means no search
  tree, not cheap moves. Code size is not tiny: distill.c is about
  79KB of source including RAVE, harness, and training-data code.
  Only the parameter count is in the claimed size class.

## Files

- hex2.c, weights.h, weights2.h: unmodified copies of the base engine.
- student_block.c: distillation code (features, teacher, student,
  data generation, agreement check).
- patch.py: builds distill.c from hex2.c plus student_block.c, with
  exact speedups. Build: python3 patch.py, then
  gcc -O2 -march=native -o distill distill.c -lm.
- distill: built binary. Modes: bench, gen, agree, plus inherited
  train/gen_data/info. Student bench: STU_FILE=weights/stu_h39pat.bin
  ./distill bench stu rave750 20 12345 4.
- train.py, train_all.py, train_final.json: numpy training.
- data/final/*.bin: labeled positions (init1-4, dagger1-2).
- weights/*.bin float, weights/*_q.bin INT8, weights/*.json metrics.
- bench.py, results/*.json: benchmark driver and raw pairing results.
- results.json: everything assembled, with Wilson intervals.
- train_final.log: final training log.
