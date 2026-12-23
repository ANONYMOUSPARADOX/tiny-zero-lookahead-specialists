# Student design notes

Zero lookahead definition: for each legal move, one forward evaluation
(pattern table sum on the board after the move plus MLP over per-move
features), argmax. No search tree, no rollouts, no endgame solve at play.
Mobility and corner access features read the legal move sets of the
resulting position, the same kind of term the teacher evaluator itself
uses. No opponent reply values are searched.

## Budgets (INT8 exact parameter bytes, including 4 scale bytes)

| Config | Pattern types | Groups by empties | MLP hidden | Param bytes |
|---|---|---|---:|---:|
| s765 | diag5, diag4, corner6 | 2 (25+) | 4 | 759 |
| s2k | edge6, corner6, diag6, diag5 | 2 (25+) | 17 | 2045 |
| s8k | edge8, corner6, diag7, diag6 | 3 (35+, 20+) | 9 | 8165 |
| s62k | teacher types except diag4 | 5 (teacher stages) | 2 | 62412 |

Pattern weights for teacher types start from the pruned teacher weights
(averaged over the stages in each group, converted to disc/16 units).
Custom corner6 and edge6 tables start at zero. All weights are then
trained on teacher search scores. This is compression plus distillation,
disclosed as such. Code size is not tiny and is not counted, same
accounting as Step 1 and the Hex student.

## 44 rich per-move features

Phase and discs: empties fraction, its square, disc diff after move,
disc diff interacted with phase, flips, disc diff before move.
Mobility: opponent mobility, my next mobility, mobility diff, potential
mobility diff, potential mobility each side, mobility ratio.
Frontier: frontier diff, my frontier, opponent frontier.
Corners: corner occupancy diff, my corner access next, opponent corner
access, corner access diff, double corner threat mine, double corner
threat opponent, corner access gained by this move, empty corners.
Forced replies: opponent must pass, opponent has exactly one reply,
I would have no next move.
Corner danger squares: X-square diff when corner empty, C-square diff
when corner empty, X/C occupancy next to my corners.
Structure: edge disc diff, stable disc approx diff (corner connected
edge runs), positional table sum diff, corner 3x3 zone disc diff,
empty edge squares, internal empty squares.
Move square: positional weight, is corner, is X, is C, is edge.
Parity: empties odd, odd empty regions, largest empty region.

Weak feature ablation keeps only disc diff, flips, mobility diff and
move positional weight in the MLP input, pattern table unchanged.

## Training

Teacher labels: pattern teacher depth 6, exact solve at 12 or fewer
empties. Root alpha-beta gives the exact best score and upper bounds
for other moves; moves with a bound within 4 discs of best are
re-searched exactly. Loss is centered MSE on exact scores, a hinge
penalty when the student rates a bounded move above its bound plus
half a disc, and softmax cross entropy to teacher scores at temperature
4 discs. Output scale is disc difference divided by 16.
