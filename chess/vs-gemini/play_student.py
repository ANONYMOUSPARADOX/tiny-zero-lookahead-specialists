#!/usr/bin/env python3
"""Fixed 769-byte chess student (INT8 weights + finishing rules) vs Gemini.

Protocol matched to teacher test (tiny-chess-vs-llms/play_batch.py):
colour-swapped pairs, 10 openings, 20 games/model, FEN + legal UCI list
every turn, temp 0, illegal retry once then forfeit, 80-ply cap (board.ply)
with material adjudication (win if up 3+ points), LLM requests batched
20 positions per API call. Student: aided_move from chess-mate-fix
(mate-in-1, anti-repetition, conversion mop-up), zero lookahead except
one-ply terminal/confinement checks in the aids.
Checkpointed per round, resumable.
"""
import json, os, re, sys, time
from collections import Counter
sys.path.insert(0, os.path.expanduser("~/workspace/tiny-chess-vs-llms"))
sys.path.insert(0, os.path.expanduser("~/workspace/proactivity/chess-mate-fix"))
sys.path.insert(0, os.path.expanduser("~/workspace/tiny-chess-engine/pylib"))
from play import MODELS, OPENINGS, llm_call, material, UCI_RE
import chess, chess.pgn
from bench_aid import aided_move, pos_key

HERE = os.path.dirname(os.path.abspath(__file__))
STUDENT_NAME = "TinyStudent-769B-aided"

def history_of(board):
    """Counter of position keys from game start (incl. opening) to current."""
    b = chess.Board()
    hist = Counter({pos_key(b): 1})
    for mv in board.move_stack:
        b.push(mv)
        hist[pos_key(b)] += 1
    return hist

class GameState:
    def __init__(self, tag, model, opening_idx, llm_white):
        self.tag, self.model = tag, model
        self.opening, self.llm_white = opening_idx, llm_white
        self.board = chess.Board()
        for u in OPENINGS[opening_idx].split():
            self.board.push_uci(u)
        self.start_fen = self.board.fen()
        self.result, self.reason = None, None
        self.stats = {"illegal_attempts": 0, "llm_moves": 0, "latencies": [],
                      "prompt_tokens": 0, "output_tokens": 0, "thought_tokens": 0,
                      "api_retries": 0, "student_mate1": 0}
    def llm_turn(self):
        return (self.board.turn == chess.WHITE) == self.llm_white
    def check_end(self):
        b = self.board
        if b.is_game_over(claim_draw=True):
            self.result = b.result(claim_draw=True)
            self.reason = "checkmate" if b.is_checkmate() else (
                "stalemate" if b.is_stalemate() else "draw rule")
        elif b.ply() >= 80:
            m = material(b)
            self.result = "1-0" if m >= 3 else ("0-1" if m <= -3 else "1/2-1/2")
            self.reason = f"ply cap 80, material adjudication {m:+d}"
    def student_move(self):
        mv, why = aided_move(self.board, history_of(self.board))
        if why == "mate1":
            self.stats["student_mate1"] += 1
        assert mv in self.board.legal_moves, (mv, self.board.fen())
        self.board.push(mv)
        self.check_end()
    def record(self):
        game = chess.pgn.Game()
        node = game
        for mv in self.board.move_stack:
            node = node.add_variation(mv)
        game.headers.update({
            "Event": f"TinyStudent-769B-aided vs {self.model}",
            "White": self.model if self.llm_white else STUDENT_NAME,
            "Black": STUDENT_NAME if self.llm_white else self.model,
            "Result": self.result, "OpeningFEN": self.start_fen})
        student_white = not self.llm_white
        score = 0.5 if self.result == "1/2-1/2" else (
            1.0 if (self.result == "1-0") == student_white else 0.0)
        return {"tag": self.tag, "model": self.model, "opening": self.opening,
                "llm_white": self.llm_white, "result": self.result,
                "reason": self.reason, "student_score": score,
                "plies": self.board.ply(), "pgn": str(game), **self.stats}

def batch_moves(model, cfg, states, retry_note=None):
    prompt = ("You are playing chess in several independent games against a chess engine. "
              "For each numbered game, choose the strongest move for the side to move.\n")
    for i, s in enumerate(states):
        legal = sorted(m.uci() for m in s.board.legal_moves)
        hist = " ".join(m.uci() for m in s.board.move_stack[-12:])
        prompt += f"\nGame {i}: FEN {s.board.fen()}\nRecent moves (UCI): {hist}\nLegal UCI moves: {' '.join(legal)}\n"
    if retry_note:
        prompt += f"\n{retry_note}\n"
    prompt += ('\nReply with only a JSON array of UCI move strings, one per game, in order, '
               'each chosen from that game\'s legal list. Example: ["e7e5","g1f3"]')
    for outer in range(4):
        try:
            txt, lat, usage, retries = llm_call(model, cfg, prompt)
            break
        except RuntimeError as e:
            print(f"  batch call failed ({e}), outer retry {outer+1}", flush=True)
            time.sleep(30)
    else:
        raise RuntimeError("batch call failed after outer retries")
    moves = None
    m = re.search(r"\[.*?\]", txt, re.S)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list) and len(arr) == len(states):
                moves = [str(x).lower().strip() for x in arr]
        except Exception:
            pass
    if moves is None:
        toks = UCI_RE.findall(txt.lower())
        moves = toks[:len(states)] + [None] * max(0, len(states) - len(toks))
    share_lat = lat / len(states)
    for s in states:
        s.stats["latencies"].append(round(share_lat, 3))
        s.stats["api_retries"] += retries
        s.stats["prompt_tokens"] += usage.get("promptTokenCount", 0) // len(states)
        s.stats["output_tokens"] += usage.get("candidatesTokenCount", 0) // len(states)
        s.stats["thought_tokens"] += usage.get("thoughtsTokenCount", 0) // len(states)
    return moves

def run_pairing(tag, games=20):
    model, cfg = MODELS[tag]
    path = os.path.join(HERE, f"games_{tag}_student.jsonl")
    if os.path.exists(path) and sum(1 for _ in open(path)) >= games:
        print(f"{tag}: already {games} games, skipping", flush=True)
        return [json.loads(l) for l in open(path)]
    ckpt = os.path.join(HERE, f"checkpoint_{tag}_student.json")
    states = []
    for i in range(games // 2):
        for lw in (True, False):
            states.append(GameState(tag, model, i % len(OPENINGS), lw))
    if os.path.exists(ckpt):
        saved = json.load(open(ckpt))
        if len(saved) == len(states):
            for s, sv in zip(states, saved):
                s.board = chess.Board(sv["start_fen"])
                # rebuild full move stack from start position for history
                s.board = chess.Board()
                for u in sv["moves"]:
                    s.board.push_uci(u)
                s.result, s.reason, s.stats = sv["result"], sv["reason"], sv["stats"]
            print(f"{tag}: resumed from checkpoint", flush=True)
    rnd = 0
    while any(s.result is None for s in states):
        rnd += 1
        pending = []
        for s in states:
            if s.result is not None:
                continue
            s.check_end()
            if s.result is not None:
                continue
            if not s.llm_turn():
                s.student_move()
            if s.result is None and s.llm_turn():
                pending.append(s)
        for chunk_start in range(0, len(pending), 20):
            chunk = pending[chunk_start:chunk_start + 20]
            moves = batch_moves(model, cfg, chunk)
            bad = []
            for s, mv in zip(chunk, moves):
                legal = {m.uci() for m in s.board.legal_moves}
                s.stats["llm_moves"] += 1
                if mv in legal:
                    s.board.push_uci(mv); s.check_end()
                else:
                    s.stats["illegal_attempts"] += 1; bad.append(s)
            if bad:
                note = "Some previous replies were not legal moves. Choose strictly from each game's legal list."
                moves2 = batch_moves(model, cfg, bad, retry_note=note)
                for s, mv in zip(bad, moves2):
                    legal = {m.uci() for m in s.board.legal_moves}
                    if mv in legal:
                        s.board.push_uci(mv); s.check_end()
                    else:
                        s.stats["illegal_attempts"] += 1
                        s.result = "0-1" if s.llm_white else "1-0"
                        s.reason = "LLM forfeit, two illegal replies"
        with open(ckpt, "w") as cf:
            json.dump([{"start_fen": s.start_fen,
                        "moves": [m.uci() for m in s.board.move_stack],
                        "result": s.result, "reason": s.reason,
                        "stats": s.stats} for s in states], cf)
        done = sum(1 for s in states if s.result is not None)
        print(f"{tag} round {rnd}: {done}/{games} finished", flush=True)
    rows = [s.record() for s in states]
    if os.path.exists(ckpt):
        os.remove(ckpt)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    score = sum(r["student_score"] for r in rows)
    print(f"{tag}: student {score}/{games} = {100*score/games:.1f}%", flush=True)
    return rows

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "all":
        for tag in ("flashlite35", "flashlite31", "flash3"):
            run_pairing(tag)
    else:
        run_pairing(which)
