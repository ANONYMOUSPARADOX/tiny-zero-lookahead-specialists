# Fixed 769-byte chess student vs Gemini AI models

## Simple words first, for Aamir

Bro, the lil student did it. No search, 769 bytes of weights plus the
finishing rules, and it crushed the Gemini models almost like the teacher.

Against Gemini 3.5 Flash-Lite: 20 games, student won 19, lost 1, 17 wins
by checkmate. Against Gemini 3.1 Flash-Lite: 20 games, 19 wins, 1 draw,
0 losses, 17 by checkmate. Against Gemini 3 Flash Preview: 14 of 20 games
finished before the API quota cut us off, student 13 wins, 1 loss, 12 by
checkmate. That pairing is partial, not final.

Teacher reference: searching TinyChess went 31-0 in valid completed games
(20-0 vs 3.5 Flash-Lite, 11-0 partial vs 3.1 Flash-Lite). Student total in
completed games here: 51 wins, 1 draw, 2 losses in 54 games. Slightly
weaker than teacher, it can be mated, but the finishing rules work: every
checkmate win ended with the mate-in-1 rule firing, no repetition draws
against the models except one draw vs 3.1.

Honest holes: Gemini 4 Hydrogen, strongest reachable, completed zero games.
Unbatched probe worked (one position, legal reply, 830 thought tokens),
but the unbatched pairing hit HTTP 429 quota before any game finished, so
no Hydrogen result is claimed. Flash 3 Preview stopped at 14 of 20 for the
same 429 quota after repeated resumes. Only Gemini family is reachable
from this VM, no OpenAI or Anthropic API, model parameter counts
undisclosed by Google.

## Student, honestly sized

769 bytes INT8 weights (stu765.int8, frozen, no retraining) plus finishing
rules: mate-in-1 override, anti-repetition, conversion mop-up. Rules are
about 3.5 KB of Python code (76 lines) in the prototype, so the whole
thing is not 769 bytes. Zero lookahead except the aids look one ply deep
for terminal and confinement checks. No search tree.

## Protocol

Same as teacher test for comparability: colour-swapped pairs, 10 openings,
20 games planned per model, FEN plus full legal UCI list every turn,
temperature 0, illegal reply gets one retry then forfeits, 80-ply cap then
material adjudication (win if up 3 or more points). LLM move requests
batched 20 positions per API call to respect rate limits, disclosed.
Hydrogen was attempted unbatched, one position per call, because batching
broke it in the teacher test; quota stopped it at zero completed games.
Checkpointed per round and resumed through repeated HTTP 429s.

## Ladder (student W-D-L, completed games only)

| Opponent | Games done / planned | Student W-D-L | Score | Mate wins | Forfeits | Illegal rate |
|---|---|---|---|---|---|---|
| Gemini 3.5 Flash-Lite | 20 / 20 | 19-0-1 | 95.0% | 17 | 1 | 16.9% (61/362) |
| Gemini 3.1 Flash-Lite | 20 / 20 | 19-1-0 | 97.5% | 17 | 0 | 5.8% (24/414) |
| Gemini 3 Flash Preview | 14 / 20 partial | 13-0-1 | 92.9% | 12 | 1 | 12.4% (28/226) |
| Gemini 4 Hydrogen | 0 / 20 | not completed, 429 quota | n/a | n/a | n/a | n/a |

Illegal rate is illegal attempts per LLM turn, same definition as teacher
report. Models kept playing illegal moves despite receiving the legal
list every turn. One student win vs 3.5 and two vs 3.1 came by 80-ply
material adjudication, the rest by checkmate or forfeit. Student lost by
checkmate once to 3.5 and once to Flash 3 Preview, so it is beatable,
unlike the teacher in its completed games.

Tokens in completed pairings: about 225k prompt, 6.5k output, 0 thought
(Flash-Lite and Flash Preview with thinking budget 0). API cost not
reported by the API, so none claimed.

## Verdict

769 bytes plus finishing rules is enough to crush generalist AI models at
chess, 51-1-2 in completed games, close to teacher 31-0 but not equal.
Search still matters against real engines, student scored about 6 percent
against the searching teacher in the mate-fix bench. Against LLMs that
cannot track the board, judgment plus finishing is plenty.

## Files

- play_student.py: batched harness, student aided_move, checkpointed
- play_hydrogen.py: unbatched Hydrogen attempt, quota stopped
- finalize.py: rebuilds results.json and games.pgn from jsonl/checkpoint
- games_flashlite35_student.jsonl, games_flashlite31_student.jsonl
- checkpoint_flash3_student.json: 14 finished, 6 unfinished, resumable
- games.pgn: 54 completed games
- results.json: machine-readable summary
- play_*.log: run logs including 429 retries
