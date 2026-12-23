#!/usr/bin/env python3
"""Benchmark driver: runs distill bench pairings, checkpoints results.json.
Usage: bench.py results_file.json  (pairings defined in PAIRINGS below,
edit via env or import). Each entry: dict(name, a, b, pairs, seed,
stu_file, stu2_file). Completed entries are skipped on rerun.
"""
import json, os, subprocess, sys, time

def run_pairing(entry):
    env = dict(os.environ)
    if entry.get('stu_file'): env['STU_FILE'] = entry['stu_file']
    if entry.get('stu2_file'): env['STU2_FILE'] = entry['stu2_file']
    cmd = ['./distill', 'bench', entry['a'], entry['b'], str(entry['pairs']),
           str(entry.get('seed', 12345)), str(entry.get('opening', 4))]
    t0 = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if out.returncode != 0:
        raise RuntimeError(f"{entry['name']} failed: {out.stderr[-500:]}")
    res = json.loads(out.stdout.strip().splitlines()[-1])
    res.update(name=entry['name'], stu_file=entry.get('stu_file'),
               wall_seconds=round(time.time() - t0, 1))
    return res

def run_all(entries, results_path):
    results = {}
    if os.path.exists(results_path):
        results = json.load(open(results_path))
    for entry in entries:
        if entry['name'] in results:
            print('skip', entry['name'], results[entry['name']]['a_wins'],
                  '/', results[entry['name']]['games'], flush=True)
            continue
        res = run_pairing(entry)
        results[entry['name']] = res
        json.dump(results, open(results_path, 'w'), indent=1)
        print(entry['name'], f"{res['a_wins']}-{res['b_wins']}",
              f"({res['wall_seconds']}s)", flush=True)
    return results

if __name__ == '__main__':
    entries = json.load(open(sys.argv[1]))
    run_all(entries, sys.argv[2])
