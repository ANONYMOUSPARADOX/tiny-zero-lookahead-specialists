# Crack zero-lookahead: report

Date: 2026-12-23. No em dashes anywhere, per standing rule.

## Simple words summary for Aamir

Bro, we cracked most of it. Zero lookahead means the engine picks its move
in one instant judgment, no thinking ahead move by move. Last night that
version was weak: it lost to the strong opponent at high settings, 15-25
and 14-26. Today two fixes landed.

First fix, smarter judgment: the old engine mostly counted who was closer
to connecting. The new one also sees double threats, forced blocks, tempo,
and second paths. Result with zero learned parameters, just 22 hand-set
numbers: 39-1, 27-13, 30-10 against the opponent at 250, 750, 2000
rollouts. It beats the old zero-lookahead version 37-3 head to head.

Second fix, teach a tiny student: our searching engine is strong but slow
to think. We made it label 34,307 positions, then trained a tiny network
to copy its choices instantly. At 765 bytes, almost exactly Shaun's claimed
769 bytes, the student scored 28-12 and 21-19. At 2,025 bytes it scored
32-8 and 29-11. At 8,199 bytes, 33-7 and 26-14. Bigger helps a little,
then flattens.

Honest verdict: we are close in spirit, not at his claimed 60-0. Our best
zero-lookahead engines win about 70 to 80 percent against strong RAVE, not
100 percent. If Shaun's claim is accurate, his 769 bytes encode something
better than our student at the same size, or his opponent was weaker than
ours. Our opponent is verified strong: it beat plain UCT 20-0 in our own
recheck today, 40-0 in Step 1. What was missing last night was not size.
It was teaching quality: rich features, soft labels from search, 34k
positions, and a DAgger round where the student plays and the teacher
corrects its own mistakes. Earlier learned tables hurt because they had
weak features, 3,000 positions, and no correction round.

## Protocol

9x9 Hex, Black top to bottom, White left to right. Color-swapped pairs,
random 4-ply openings, harness seed 12345 (opening seed is
seed + 1000003*pair in code), 40 games per headline pairing. Opponent:
MCTS-RAVE from Step 1 (AMAF, k=100, C=0.7, uniform playouts), verified
again today: rave750 vs uct750 20-0 (20 games). Baselines reproduced:
tiny0 15-25 vs rave750 exactly as Step 1. Teacher tinyS depth-4 search:
37-3 vs rave750 and rave2000 (Step 1).

Zero lookahead definition used here: one forward evaluation per legal
move, argmax, no search tree, no rollouts at play time. This matches the
tiny0 format from Step 1 and the claimed format.

## Ladder

| Engine | Param bytes | vs rave250 | vs rave750 | vs rave2000 | vs tiny0 |
|---|---|---|---|---|---|
| tiny0 (Step 1) | 0 | 35-5 | 15-25 | 14-26 | n/a |
| struct (new hand eval) | 22 scalars, 0 learned | 39-1 | 27-13 | 30-10 | 37-3 |
| student H9 + pattern | 765 INT8 | not run | 28-12 | 21-19 | 17-3 (20g) |
| student H39 + pattern | 2,025 INT8 | not run | 32-8 | 29-11 | 34-6 |
| student H186 + pattern | 8,199 INT8 | not run | 33-7 | 26-14 | 16-4 (20g) |
| teacher tinyS (search, reference) | 0 | 39-1 | 37-3 | 37-3 | 39-1 |

All rows 40 games unless marked 20g. Fresh-seed check: struct vs rave750
seed 999331 also 27-13. Note rave2000 rows sometimes score better for us
than rave750; that is 40-game noise, not a real inversion. Code size is
not tiny for any engine here (tens of KB of C); parameter bytes are the
honest size claim, same accounting as Step 1.

Size versus strength: 765B already wins both rollout levels; 2KB is the
sweet spot; 8KB adds little. Shaun's 769B size class is therefore
plausible for a winning zero-lookahead layer. A 60-0 sweep at that size
against our verified RAVE is not reproduced: our 765B student lost 12 and
19 games at the two levels.

## What worked

Structural eval (struct/): double-threat and near-terminal logic was the
biggest term (removing it: 27-13 down to 22-18 vs rave750). Then nonlinear
tempo race (24-16 without), block-gain/critical cells (25-15), two-distance
via min-cost flow and potential (26-14 each). Virtual connections became
redundant given the new terms (29-11 without, treated as noise, not
adopted). Sound H-search-lite VC closure was built and did not beat bridge
merging. Weight tuning by evolution overfit and was rejected on fresh
seeds (tuned 29/60 vs default 35/60); final weights are hand defaults.
Teacher agreement: struct 57.0% vs tiny0 47.0% on 200 positions.

Distillation (distill/): 40 per-move structural features, 1-hidden-layer
tanh MLP, soft targets from teacher candidate scores, 27,307 initial
positions plus 7,000 DAgger positions. DAgger effect: 28-12 to 32-8 vs
rave750 for the 2KB config (caveat: also more total data). INT8
quantization was effectively free (identical 32-8 record, agreement moved
at most 0.06 points). Pattern table helped at 765B, roughly neutral above.
Validation teacher agreement 58.8% (765B) to 63.1% (8KB), versus 42.7%
for structural evaluate argmax on the same slice. Residual variant showed
no gain and was dropped.

## Why earlier learned tables hurt, diagnosed

Weak features (6-neighbourhood pattern only, no distance fields), tiny data
(3,000 positions), hard labels from a perceptron, and no DAgger, so the
student drifted into positions it never trained on. Fixing all four turned
learned layers from harmful (25% vs rave750) to the strongest
zero-lookahead engines we have (80%+ at 2KB).

## What remains missing vs the Shaun claim

Claimed: 769-byte INT8, zero lookahead, 60-0 across 250/750/2000. We now
have a 765-byte zero-lookahead engine winning 28-12 and 21-19 against a
verified RAVE, and a zero-parameter structural engine winning 39-1/27-13/
30-10. The remaining gap to 60-0 is either a better representation inside
his 769 bytes (full H-search in the evaluation, better training, or a
different feature ontology), a weaker RAVE opponent (different k,
exploration, playout policy, rollout counting, openings, or no color
swap), or claim inflation. Next steps if Aamir wants them: combine struct
features into the student, more DAgger rounds, train against struct+search
teacher, and larger position counts. Publishable bar unchanged: his 769
bytes plus 60 game records with RAVE settings would settle it in an
afternoon.

## Files

- struct/hex3.c, struct/NOTES.md, struct/results.json, struct/tune.py
- distill/distill.c, distill/train.py, distill/bench.py,
  distill/NOTES.md, distill/results.json, distill/weights/
- results.json in this folder: headline ladder machine-readable
