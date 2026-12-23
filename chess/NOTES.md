# Chess zero-lookahead distillation: checkpoint notes

No em dashes anywhere, per standing rule.

## Checkpoint 1 (setup)
- Teacher: TinyChess hand eval, fixed depth 3 alpha-beta plus quiescence root
  scores for every legal move. Scores within 400cp of best are exact; worse
  moves get a capped upper bound (null-window test), enough for soft targets.
  Cap clamped at 1200cp so mate scores do not cap every move at mate.
  Depth 3 teacher tactics 19/21, hand 50ms teacher 20/21, PST 5/21, greedy 5/21.
- Student: one forward eval per legal move, argmax over legal moves only
  (illegal rate zero by construction). Score = tanh MLP over 44 rich per-move
  features plus learned piece-to-square table (384 entries).
  Features: material/PST/eval delta, SEE-lite, hanging risk, escape hanging,
  captures undefended, fork sum, valuable attacks, threat created/blocked,
  pinned enemy delta, discovered check/attack, enemy king zone, own shelter,
  mobility delta, pawn structure, passed pawn, centrality, king distance.
- Data initial: 32000 unique positions, 1500 mixture self-play games
  (PST-softmax, greedy-epsilon, capture-biased random), 20 ladder openings
  plus random openings, sampled every 3 plies. Labeling depth 3 in progress.
- Budgets INT8 exact file bytes = params + 16 scale bytes:
  H8 about 761B, H36 about 2049B, H169 about 8167B, H1339 about 61987B.
- Baseline placement: PST vs greedy 40 games = 2-36-2, 50.0 percent.
  Both no-search baselines draw each other; conversion is the test.
- Training: soft targets softmax(score/90), value MSE tanh(score/400),
  blowout positions downweighted 0.25, val = game_id mod 10 == 9.
  PST argmax val agreement on first 500 labeled positions 33.8 percent,
  greedy 38.8 percent (regret 70 and 87cp). Student must beat these clearly.

## Checkpoint 2 (trained 769B/2KB/8KB, ablations except 62KB)
- Data: initial 32000 pos 703414 move rows, DAgger 8000 pos 225201 rows,
  total labeled 40000 positions, train 36840, val 3160.
- Val teacher agreement / regret: PST 38.64% / 78.7cp, greedy 42.56% / 88.0cp,
  stu765 46.68% / 21.2cp, stu2k 47.03% / 19.6cp, stu8k 46.36% / 19.0cp,
  noDAgger 47.44% / 19.4cp, eqtotal DAgger 47.06% / 19.7cp,
  weak features 33% class / 84cp class.
- Tactics 21: PST 5, greedy 5, teacher depth3 19, teacher 50ms 20,
  stu765 18, stu2k 17, stu2k float 17.
- Matches 40g colour swapped: stu765 vs greedy 83.8%, vs PST 73.8%;
  stu2k vs greedy 73.8%, vs PST 73.8% undefeated; stu8k vs greedy 77.5%,
  vs PST 75.0%. PST vs greedy 50.0%. Teacher depth3 vs PST 100%.
- Teacher handicaps: PST vs teacher5ms 2.5%; stu765 vs teacher5ms 7.5%;
  stu2k vs teacher1ms 20.0%, vs teacher5ms 12.5%, vs teacher50ms 7.5%.
- Ablations vs PST: noDAgger 72.5%, eqtotal 66.2%, weak 47.5%, float 68.8%
  vs INT8 73.8%. DAgger effect small and noisy in chess, unlike Hex.
  INT8 free on val and tactics, match diff is draw noise.
- Draw diagnosis: student up 14 to 24 pawns material in sampled PST games,
  draws are threefold repetition. It captures everything, cannot finish
  mates without search. That caps score near 75% vs PST despite dominance.

## Checkpoint 3 (finished 2026-12-23, restart drain recovery)
- Was missing: stu62k training (died after ep 0), tactics file (bench_all.json
  tactics was empty), stu62k matches, stu8k and greedy vs teacher5.
- stu62k trained 7 epochs as planned, best epoch 0, val INT8 agree 46.71%,
  regret 20.5cp, exact INT8 61995 bytes (61979 params). Ep 0 reproduced the
  interrupted run exactly (47.06% float agree).
- Tactics 21: stu8k 17, stu62k 17, noDAgger 17, eqtotal 17, weak 11,
  teacher1ms 20, teacher5ms 20 (others as checkpoint 2).
- stu62k vs greedy 86.2% (29-11-0), vs PST 80.0% (24-16-0),
  vs teacher5ms 5.0% (1-2-37). stu8k vs teacher5ms 6.2% (0-5-35).
  greedy vs teacher5ms 0.0% (0-0-40).
- REPORT.md and results.json written (7 weight sets, 22 matches,
  14 tactics specs). No em dashes.
