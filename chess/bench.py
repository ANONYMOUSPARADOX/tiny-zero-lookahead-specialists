#!/usr/bin/env python3
"""Match harness + tactics. Colour-swapped pairs from 20 ladder openings.
Player specs:
  stu:<weights>:int8|float[:weak]   zero-lookahead student (one forward eval per legal move)
  base:pst | base:greedy            tinychess.c no-search baselines
  teacher:<ms>                      TinyChess hand search, ms per move
  tdepth:<d>                        teacher fixed-depth root argmax
"""
import sys, os, subprocess, json, math, time, argparse
sys.path.insert(0, os.path.expanduser("~/workspace/tiny-chess-engine/pylib"))
import chess
from multiprocessing import Pool
from gen import OPENINGS_UCI

HERE = os.path.dirname(os.path.abspath(__file__))
TINY = os.path.expanduser("~/workspace/tiny-chess-engine/tinychess")
STUDENT = os.path.join(HERE, "student")

def opening_fens():
    fens = []
    for line in OPENINGS_UCI:
        b = chess.Board()
        for u in line.split(): b.push_uci(u)
        fens.append(b.fen())
    return fens

def player_move(spec, board, seed):
    p = spec.split(":")
    fen = board.fen()
    if p[0] == "stu":
        cmd = [STUDENT, "student", fen, p[1], p[2]] + (["weak"] if len(p) > 3 and p[3] == "weak" else [])
    elif p[0] == "base":
        cmd = [TINY, "bestmove", fen, "0", p[1], str(seed)]
    elif p[0] == "teacher":
        cmd = [TINY, "bestmove", fen, p[1], "hand", str(seed)]
    elif p[0] == "tdepth":
        cmd = [STUDENT, "teacherdepth", fen, p[1]]
    else:
        raise ValueError(spec)
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.split()
    return chess.Move.from_uci(out[0])

def play_game(args):
    specA, specB, fen, a_white, seed = args
    board = chess.Board(fen)
    plies = 0
    while not board.is_game_over(claim_draw=True) and plies < 300:
        a_turn = (board.turn == chess.WHITE) == a_white
        spec = specA if a_turn else specB
        mv = player_move(spec, board, seed + plies)
        if mv not in board.legal_moves:
            raise RuntimeError(f"illegal {mv} in {board.fen()} by {spec}")
        board.push(mv); plies += 1
    res = board.result(claim_draw=True)
    if plies >= 300 and res == "*": res = "1/2-1/2"
    scoreA = 0.5 if res == "1/2-1/2" else (1.0 if (res == "1-0") == a_white else 0.0)
    return scoreA, plies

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
    W = sum(1 for s, _ in results if s == 1); D = sum(1 for s, _ in results if s == 0.5)
    L = len(results) - W - D
    score = (W + 0.5 * D) / len(results)
    elo = round(-400 * math.log10(1 / score - 1)) if 0 < score < 1 else None
    out = {"A": specA, "B": specB, "games": len(results), "W": W, "D": D, "L": L,
           "score_pct": round(100 * score, 1), "elo_diff_A_minus_B": elo,
           "avg_plies": round(sum(p for _, p in results) / len(results), 1),
           "seconds": round(time.time() - t0, 1)}
    print(json.dumps(out), flush=True)
    return out

def tactics(specs):
    kept = json.load(open(os.path.expanduser("~/workspace/tiny-chess-engine/tactics_results.json")))["kept"]
    results = {}
    for spec in specs:
        solved = 0; detail = []
        for k in kept:
            board = chess.Board(k["fen"])
            mv = player_move(spec, board, 7)
            board.push(mv)
            ok = mv.uci() == k["best"] or board.is_checkmate()
            solved += ok
            detail.append({"best": k["best"], "played": mv.uci(), "ok": bool(ok)})
        results[spec] = {"solved": solved, "of": len(kept), "detail": detail}
        print(spec, solved, "/", len(kept), flush=True)
    return results

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", nargs=3, action="append", metavar=("A", "B", "GAMES"))
    ap.add_argument("--tactics", nargs="+")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    results = {"matches": [], "tactics": {}}
    if args.tactics:
        results["tactics"] = tactics(args.tactics)
    for a, b, g in (args.match or []):
        results["matches"].append(match(a, b, int(g)))
    if args.out:
        with open(args.out, "w") as f: json.dump(results, f, indent=1)
    print("ALL", json.dumps(results)[:2000])
