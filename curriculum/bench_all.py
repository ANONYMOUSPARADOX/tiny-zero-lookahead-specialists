#!/usr/bin/env python3
"""Bench every curriculum model (quantized) vs rave750/2000.
Headline seed 12345 and fresh seed 999331, 20 pairs = 40 games each.
Parallel 4 workers, checkpointed to results/bench_results.json."""
import concurrent.futures as cf
import json, os, subprocess, threading, time

BASE = os.path.expanduser('~/workspace/tiny-hex-zero-lookahead/distill')
OUT = os.path.expanduser('~/workspace/cirno-curriculum-test')
RESULTS = f'{OUT}/results/bench_results.json'
lock = threading.Lock()

def entries():
    es = []
    for variant in ['control', 'A', 'B', 'C']:
        for seed in [1, 2, 3, 4, 5]:
            for opp in ['rave750', 'rave2000']:
                for bseed in [12345, 999331]:
                    es.append(dict(
                        name=f'{variant}_s{seed}_vs_{opp}_{bseed}',
                        variant=variant, seed=seed, opp=opp, bench_seed=bseed,
                        stu_file=f'{OUT}/weights/{variant}_s{seed}_q.bin'))
    return es

def run(entry, results):
    with lock:
        if entry['name'] in results:
            return entry['name'] + ' skip'
    env = dict(os.environ); env['STU_FILE'] = entry['stu_file']
    cmd = ['./distill', 'bench', 'stu', entry['opp'], '20',
           str(entry['bench_seed']), '4']
    t0 = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True, env=env,
                         cwd=BASE)
    if out.returncode != 0:
        raise RuntimeError(f"{entry['name']} failed: {out.stderr[-500:]}")
    res = json.loads(out.stdout.strip().splitlines()[-1])
    res.update({k: entry[k] for k in
                ['name', 'variant', 'seed', 'opp', 'bench_seed']},
               wall_seconds=round(time.time() - t0, 1))
    with lock:
        results[entry['name']] = res
        json.dump(results, open(RESULTS, 'w'), indent=1)
    return f"{entry['name']} {res['a_wins']}-{res['b_wins']}"

if __name__ == '__main__':
    results = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    es = entries()
    print(len(es), 'pairings,', len(results), 'already done', flush=True)
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        for msg in ex.map(lambda e: run(e, results), es):
            print(msg, flush=True)
    print('bench done', len(results))
