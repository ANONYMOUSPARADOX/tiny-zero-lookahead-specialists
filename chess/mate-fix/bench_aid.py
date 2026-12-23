#!/usr/bin/env python3
"""Mate-conversion aids on top of the frozen 769B student. No retraining.

Aids (move selection only, student scores unchanged):
 1. Mate in 1: if any legal move checkmates, play the best-scored such move.
 2. Anti-repetition: penalize moves whose resulting position already occurred
    in this game. Heavy when up material, mild when level, none when down
    (repetition is a good result when losing).
 3. Conversion (only when up >= 500cp): mop-up bonuses for enemy king near
    edge/corner, own king close to enemy king, few enemy king escape squares,
    and safe checks; stalemate moves effectively forbidden when up >= 300cp.

Plain mode = argmax of the same student scores, replicating bench.py exactly
(same openings, colour swap, seeds, 300 ply cap, claim_draw=True).
"""
import sys, os, subprocess, json, math, time, argparse
from collections import Counter
sys.path.insert(0, os.path.expanduser("~/workspace/tiny-chess-engine/pylib"))
sys.path.insert(0, os.path.expanduser("~/workspace/tiny-reapply-all/chess"))
import chess
from multiprocessing import Pool
from gen import OPENINGS_UCI

HERE = os.path.dirname(os.path.abspath(__file__))
TINY = os.path.expanduser("~/workspace/tiny-chess-engine/tinychess")
STUDENTALL = os.path.join(HERE, "studentall")
WEIGHTS = os.path.expanduser("~/workspace/tiny-reapply-all/chess/weights/stu765.int8")
VAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
       chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

def opening_fens():
    fens = []
    for line in OPENINGS_UCI:
        b = chess.Board()
        for u in line.split():
            b.push_uci(u)
        fens.append(b.fen())
    return fens

def material(board, color):
    """Material balance in cp from color's perspective."""
    s = 0
    for pt, v in VAL.items():
        s += v * (len(board.pieces(pt, color)) - len(board.pieces(pt, not color)))
    return s

def pos_key(board):
    return board._transposition_key()

def student_scores(board):
    out = subprocess.run([STUDENTALL, "studentall", board.fen(), WEIGHTS, "int8"],
                         capture_output=True, text=True, timeout=30).stdout
    scores = {}
    for line in out.splitlines():
        uci, s = line.split()
        scores[chess.Move.from_uci(uci)] = float(s)
    return scores

USE_REP = True    # ablation flags, set before match() for attribution runs
USE_CONV = True

def aided_move(board, history):
    """history: Counter of position keys seen so far in this game (incl. current)."""
    scores = student_scores(board)
    legal = list(board.legal_moves)
    assert set(scores) == set(legal), (board.fen(), set(scores) ^ set(legal))
    mat = material(board, board.turn)
    # 1. Mate in 1
    mates = []
    for mv in legal:
        board.push(mv)
        if board.is_checkmate():
            mates.append(mv)
        board.pop()
    if mates:
        return max(mates, key=lambda m: scores[m]), "mate1"
    best, best_adj, best_why = None, -1e30, ""
    for mv in legal:
        adj = scores[mv]
        why = []
        board.push(mv)
        # 2. Anti-repetition
        seen = history.get(pos_key(board), 0)
        if seen and USE_REP:
            if mat >= 200:
                adj -= 1.5 * seen; why.append(f"rep{seen}")
            elif mat >= -200:
                adj -= 0.3 * seen; why.append(f"rep{seen}mild")
        # Stalemate / dead-draw avoidance when winning
        if mat >= 300 and (board.is_stalemate() or board.is_insufficient_material()):
            adj -= 10.0; why.append("stalemate-avoid")
        # 3. Conversion mop-up when up big. Weights are large on purpose:
        # in a won endgame confinement must outrank the student's shuffling.
        # (v1 weights, 3-4x smaller plus a general check bonus, failed to mate
        # KQ vs K and KR vs K in synthetic tests: checks released the king.)
        if mat >= 500 and USE_CONV:
            ek = board.king(board.turn)          # enemy king (side to move after push)
            ok = board.king(not board.turn)      # own king
            ef, er = chess.square_file(ek), chess.square_rank(ek)
            edge = min(ef, 7 - ef, er, 7 - er)   # 0 = on edge
            adj += 0.20 * (3 - edge)
            adj += 0.10 * (abs(ef - 3.5) + abs(er - 3.5))  # away from centre
            dist = abs(ef - chess.square_file(ok)) + abs(er - chess.square_rank(ok))
            adj += 0.08 * (14 - dist)
            king_escapes = sum(1 for m in board.legal_moves if m.from_square == ek)
            adj += 0.08 * (8 - king_escapes)
            # confinement box: squares the enemy king can still reach without
            # stepping into our attacks. Shrinking the box is the KR/KQ mate.
            attacked = chess.SquareSet()
            ours = 0
            for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP,
                       chess.ROOK, chess.QUEEN, chess.KING):
                ours |= board.pieces_mask(pt, not board.turn)
            for sq in chess.SquareSet(ours):
                attacked |= board.attacks(sq)
            seen_sq, stack = {ek}, [ek]
            while stack:
                cur = stack.pop()
                for nxt in chess.SquareSet(chess.BB_KING_ATTACKS[cur]):
                    if nxt not in seen_sq and nxt not in attacked:
                        seen_sq.add(nxt); stack.append(nxt)
            adj -= 0.02 * len(seen_sq)
            moved = board.piece_at(mv.to_square)
            # safety guard: do not hang the moved piece to chase confinement
            if (moved and moved.piece_type != chess.KING
                    and board.is_attacked_by(board.turn, mv.to_square)
                    and not board.is_attacked_by(not board.turn, mv.to_square)):
                adj -= VAL[moved.piece_type] / 250.0; why.append("hang-guard")
            if board.is_check():
                # checks help once the king is on the edge or our king is close
                # enough to hold the box (the rook-check push in KR vs K);
                # earlier they tend to release confinement, small penalty then
                if (edge == 0 or dist <= 3) and not board.is_attacked_by(board.turn, mv.to_square):
                    adj += 0.15; why.append("push-check")
                else:
                    adj -= 0.05
            if board.halfmove_clock > 40 and moved and moved.piece_type == chess.PAWN:
                adj += 0.05; why.append("progress")
        board.pop()
        if adj > best_adj:
            best, best_adj, best_why = mv, adj, ",".join(why)
    return best, best_why

def player_move(spec, board, seed, history):
    if spec == "plain":
        scores = student_scores(board)
        return max(scores, key=scores.get)
    if spec == "aided":
        mv, _ = aided_move(board, history)
        return mv
    p = spec.split(":")
    if p[0] == "base":
        cmd = [TINY, "bestmove", board.fen(), "0", p[1], str(seed)]
    elif p[0] == "teacher":
        cmd = [TINY, "bestmove", board.fen(), p[1], "hand", str(seed)]
    else:
        raise ValueError(spec)
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.split()
    return chess.Move.from_uci(out[0])

def play_game(args):
    specA, specB, fen, a_white, seed = args
    board = chess.Board(fen)
    history = Counter({pos_key(board): 1})
    plies = 0
    while not board.is_game_over(claim_draw=True) and plies < 300:
        a_turn = (board.turn == chess.WHITE) == a_white
        spec = specA if a_turn else specB
        mv = player_move(spec, board, seed + plies, history)
        if mv not in board.legal_moves:
            raise RuntimeError(f"illegal {mv} in {board.fen()} by {spec}")
        board.push(mv)
        history[pos_key(board)] += 1
        plies += 1
    res = board.result(claim_draw=True)
    if plies >= 300 and res == "*":
        res = "1/2-1/2"
    # termination reason
    if board.is_checkmate():
        reason = "checkmate"
    elif board.is_stalemate():
        reason = "stalemate"
    elif board.is_insufficient_material():
        reason = "insufficient"
    elif board.can_claim_threefold_repetition():
        reason = "threefold"
    elif board.can_claim_fifty_moves():
        reason = "fifty"
    elif plies >= 300:
        reason = "plycap300"
    else:
        reason = "other:" + res
    scoreA = 0.5 if res == "1/2-1/2" else (1.0 if (res == "1-0") == a_white else 0.0)
    # final material from A's perspective
    a_color = chess.WHITE if a_white else chess.BLACK
    return {"scoreA": scoreA, "plies": plies, "reason": reason,
            "final_mat_A": material(board, a_color), "a_white": a_white}

def match(specA, specB, games=40, seed0=4242):
    fens = opening_fens()
    jobs = []
    for i in range(games // 2):
        fen = fens[i % len(fens)]
        jobs.append((specA, specB, fen, True, seed0 + i * 1000))
        jobs.append((specA, specB, fen, False, seed0 + i * 1000 + 500))
    t0 = time.time()
    with Pool(4) as pool:
        results = pool.map(play_game, jobs)
    W = sum(1 for r in results if r["scoreA"] == 1)
    D = sum(1 for r in results if r["scoreA"] == 0.5)
    L = len(results) - W - D
    score = (W + 0.5 * D) / len(results)
    reasons = Counter(r["reason"] for r in results)
    mate_wins = sum(1 for r in results if r["reason"] == "checkmate" and r["scoreA"] == 1)
    mate_losses = sum(1 for r in results if r["reason"] == "checkmate" and r["scoreA"] == 0)
    out = {"A": specA, "B": specB, "games": len(results), "W": W, "D": D, "L": L,
           "score_pct": round(100 * score, 1),
           "avg_plies": round(sum(r["plies"] for r in results) / len(results), 1),
           "reasons": dict(reasons), "mate_wins_A": mate_wins, "mate_losses_A": mate_losses,
           "draw_final_mat_A": [r["final_mat_A"] for r in results if r["scoreA"] == 0.5],
           "seconds": round(time.time() - t0, 1)}
    print(json.dumps(out), flush=True)
    return out

def tactics(spec):
    kept = json.load(open(os.path.expanduser(
        "~/workspace/tiny-chess-engine/tactics_results.json")))["kept"]
    solved = 0; detail = []
    for k in kept:
        board = chess.Board(k["fen"])
        history = Counter({pos_key(board): 1})
        mv = player_move(spec, board, 7, history)
        board.push(mv)
        ok = mv.uci() == k["best"] or board.is_checkmate()
        solved += ok
        detail.append({"best": k["best"], "played": mv.uci(), "ok": bool(ok)})
    print(spec, "tactics", solved, "/", len(kept), flush=True)
    return {"solved": solved, "of": len(kept), "detail": detail}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", nargs=3, action="append", metavar=("A", "B", "GAMES"))
    ap.add_argument("--tactics", nargs="+")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    results = {"matches": [], "tactics": {}}
    for spec in (args.tactics or []):
        results["tactics"][spec] = tactics(spec)
    for a, b, g in (args.match or []):
        results["matches"].append(match(a, b, int(g)))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
    print("DONE")
