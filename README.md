# Tiny Zero-Lookahead Specialists: Artifact Pack

Companion artifacts for the paper "Tiny Zero-Lookahead Specialists Distilled
From Searching Teachers: Evidence From Hex, Othello, and Chess" by Aamir Iqbal
(December 2026). Experiments were run in December 2026 on a shared CPU, no GPU.

This pack is prepared for public release. It is not yet published at a public
URL at the time of writing; the repository link will be inserted into the
paper once the author's GitHub repository is created. No URL is claimed here
because none exists yet.

## Contents

- `paper-v7.pdf`: the paper this pack accompanies.
- `hex/`: Hex teacher and student code, student weights (765, 2,025, and
  8,199 INT8 parameter bytes, plus the no-DAgger control), benchmark results,
  and `hex/soft-hard-ablation/` with the matched soft-versus-hard target
  ablation weights and results (seeds 1 to 3, soft alpha 0, 0.5, and 1.0).
- `othello/`: Othello student weights at four sizes, per-game result JSONs
  (including per-game margins used for pair-level counts), training and bench
  code, and `othello/teacher/` with the 62,435-byte pattern teacher source
  and parameters.
- `chess/`: chess student weights at four sizes (769 to 61,995 bytes),
  training and bench code, logs, `chess/mate-fix/` finishing-rule ablation
  results, and `chess/vs-gemini/` with the 54 completed student-versus-Gemini
  games in `games.pgn`, results, and the playing script.
- `curriculum/`: pre-registered curriculum ordering protocol, report,
  results, and code.

## Exact engines, models, and dates

- Hex opponent: in-house MCTS with RAVE at 250, 750, and 2,000 rollouts,
  verified against plain UCT. Teacher: in-house depth-4 structural search.
- Othello teacher: in-house Logistello-style pattern evaluator, 62,435 INT8
  parameter bytes. Egaroucid was not obtained or run; no result against it
  is claimed.
- Chess teacher: in-house alpha-beta engine. External calibration used
  Stockfish 17 with UCI_Elo settings and node limits. Leela Chess Zero and
  Maia were not run. Stockfish 17 has no classical-evaluation mode.
- Language models, December 2026, exact API IDs: `gemini-3.5-flash-lite`,
  `gemini-3.1-flash-lite`, `gemini-3-flash-preview` (partial, quota stopped),
  `gemini-4-hydrogen` (zero valid games, no result claimed). Parameter counts
  are undisclosed by the provider. Protocol: FEN plus legal move list every
  turn, temperature 0, one illegal-move retry then forfeit, 80-ply material
  adjudication, batched requests disclosed in the report.

## Student specifications

Full table in Appendix A of the paper. Summary: Hex students use 40 per-move
structural features plus a pattern table, hidden widths 9, 39, and 186.
Othello students use 44 features, hidden widths 4, 17, 9, and 2 with pattern
subsets and phase groups listed in the paper, including 4 scale bytes. Chess
students use 44 features plus a 384-entry piece-square table, hidden widths
8, 35, 169, and 1,339, including 16 scale bytes.

## Reproduction sketch

- Hex ablation: `hex/train.py` with `--soft-alpha` 0, 0.5, or 1.0, H=39,
  pattern table on, 7 epochs, temperature 0.35, seeds 1 to 3; bench with
  `hex/bench.py` against `rave750` and `rave2000`, 20 color-swapped pairs,
  seed 12345. Training data binaries are not included (size); the generation
  code is.
- Othello and chess: `train.py` and `bench.py` in each folder, with weights
  and result JSONs as shipped.
- Chess versus Gemini: `chess/vs-gemini/play_student.py` requires the user's
  own Gemini API key, supplied by environment. No keys are included in this
  pack.

## Honest gaps

- Training position datasets are not included; generation code and reports
  are. Pair-level logs survive for Othello and chess-versus-Gemini, not for
  every Hex pairing.
- Millisecond timings came from a shared CPU and are order-of-magnitude.
- The chess finishing rules are extra logic (about 3.5 KB prototype Python);
  the 769-byte figure is weights only, as stated in the paper.
