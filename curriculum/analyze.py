#!/usr/bin/env python3
"""Aggregate curriculum results into results.json (summary)."""
import json, os
import numpy as np
from math import sqrt

OUT = os.path.expanduser('~/workspace/cirno-curriculum-test')
b = json.load(open(f'{OUT}/results/bench_results.json'))
t = json.load(open(f'{OUT}/results/train_results.json'))

def wins(v, s, opp=None, bseed=None):
    tot = g = 0
    for r in b.values():
        if (r['variant'] == v and r['seed'] == s
                and (opp is None or r['opp'] == opp)
                and (bseed is None or r['bench_seed'] == bseed)):
            tot += r['a_wins']; g += r['games']
    return tot, g

summary = {}
for v in ['control', 'A', 'B', 'C']:
    per_seed = [wins(v, s)[0] for s in range(1, 6)]
    agree = [round(t[f'{v}_s{s}']['quant_val_agree'] * 100, 2)
             for s in range(1, 6)]
    cells = {}
    for opp in ['rave750', 'rave2000']:
        for bs in [12345, 999331]:
            cells[f'{opp}_{bs}'] = [wins(v, s, opp, bs)[0]
                                    for s in range(1, 6)]
    entry = dict(
        wins_per_seed_of_160=per_seed,
        mean_wins_of_160=float(np.mean(per_seed)),
        sd_wins=float(np.std(per_seed, ddof=1)),
        win_pct=float(100 * np.mean(per_seed) / 160),
        val_agree_pct_per_seed=agree,
        mean_val_agree_pct=float(np.mean(agree)),
        cells_wins_per_seed_of_40=cells,
        cells_mean={k: float(np.mean(x)) for k, x in cells.items()})
    if v != 'control':
        diffs = [wins(v, s)[0] - wins('control', s)[0] for s in range(1, 6)]
        adiffs = [round((t[f'{v}_s{s}']['quant_val_agree']
                         - t[f'control_s{s}']['quant_val_agree']) * 100, 2)
                  for s in range(1, 6)]
        entry['paired_diff_wins_of_160'] = diffs
        entry['paired_diff_mean'] = float(np.mean(diffs))
        entry['paired_diff_sd'] = float(np.std(diffs, ddof=1))
        entry['paired_diff_t'] = float(
            np.mean(diffs) / (np.std(diffs, ddof=1) / sqrt(5)))
        entry['paired_agree_diff_pts'] = adiffs
        entry['paired_agree_diff_mean'] = float(np.mean(adiffs))
    summary[v] = entry

out = dict(
    protocol='PROTOCOL.md (pre-registered before training)',
    student='Hex H9+pattern, 765 INT8 parameter bytes, quantized weights benched',
    seeds=[1, 2, 3, 4, 5], games_per_model=160, total_games=3200,
    difficulty='teacher margin top1-top2 ascending, near-tie count descending',
    summary=summary,
    train_results='results/train_results.json',
    bench_results='results/bench_results.json')
json.dump(out, open(f'{OUT}/results.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
