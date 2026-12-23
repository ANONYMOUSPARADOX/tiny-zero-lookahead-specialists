#!/usr/bin/env python3
"""Run student matches: color-swapped pairs, 6-ply random openings,
seed 12345, same protocol as Step 1 Othello benchmarks."""
import json, os, subprocess, sys

OPPONENTS = {
    "simple6": "kind=simple,depth=6,solve=8",
    "simple50ms": "kind=simple,time=50,solve=14",
    "teacher50ms": "kind=pattern,time=50,solve=14",
    "greedy": "kind=tiny,depth=1,solve=0",
}

def run_match(student_path, opp_name, name, games=40, seed=12345):
    out = f"results/{name}.json"
    cmd = ["./student", "match", "--student", student_path,
           "--opp", OPPONENTS[opp_name], "--games", str(games),
           "--opening", "6", "--seed", str(seed), "--name", name,
           "--out", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip(), flush=True)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        raise SystemExit(f"match failed {name}")
    return json.loads(r.stdout.strip().splitlines()[-1])

if __name__ == "__main__":
    # usage: bench.py student_path label opp1,opp2,...
    student_path, label, opps = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    games = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    os.makedirs("results", exist_ok=True)
    for opp in opps:
        run_match(student_path, opp, f"{label}_vs_{opp}", games=games)
