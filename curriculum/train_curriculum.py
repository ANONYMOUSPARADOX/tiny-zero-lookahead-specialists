#!/usr/bin/env python3
"""Cirno curriculum variants on Hex 765B student. See PROTOCOL.md.
Reuses distill/train.py Model/evaluate/save; only epoch ordering differs."""
import copy, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/tiny-hex-zero-lookahead/distill'))
import train as T

BASE = os.path.expanduser('~/workspace/tiny-hex-zero-lookahead/distill')
OUT = os.path.expanduser('~/workspace/cirno-curriculum-test')
DATA = [f'{BASE}/data/final/{n}.bin' for n in
        ['init1', 'init2', 'init3', 'init4', 'dagger1', 'dagger2']]
EPOCHS, BATCH, LR, WD, SOFT, TEMP = 7, 768, 0.01, 1e-4, 0.5, 0.35
VARIANTS = ['control', 'A', 'B', 'C']
SEEDS = [1, 2, 3, 4, 5]

def difficulty(data, train_idx):
    X, pat, ts, lens, starts, tidx, gids = data
    marg = np.zeros(len(lens)); near = np.zeros(len(lens), dtype=int)
    for i in range(len(lens)):
        s = np.sort(ts[starts[i]:starts[i+1]] / 100.0)[::-1]
        c = s[s > -300]
        marg[i] = c[0] - c[1]
        near[i] = int((c > c[0] - 0.35).sum())
    # hard first: margin asc, near desc
    order = train_idx[np.lexsort((-near[train_idx], marg[train_idx]))]
    return order, marg, near  # order[0] hardest

def epoch_order(variant, hard_first, rng):
    n = len(hard_first)
    easy_first = hard_first[::-1]
    if variant == 'control':
        return hard_first[rng.permutation(n)]
    if variant == 'C':
        q = hard_first[:n // 4]
        reps = []
        while sum(len(r) for r in reps) < n:
            reps.append(q[rng.permutation(len(q))])
        return np.concatenate(reps)[:n]
    def decile_shuffled(arr):
        parts = []
        bounds = np.linspace(0, len(arr), 11).astype(int)
        for a, b in zip(bounds[:-1], bounds[1:]):
            seg = arr[a:b]
            parts.append(seg[rng.permutation(len(seg))])
        return np.concatenate(parts)
    if variant == 'A':
        return decile_shuffled(easy_first)
    if variant == 'B':
        hard = hard_first[:n // 10]
        rest_easy_first = hard_first[n // 10:][::-1]
        base = decile_shuffled(rest_easy_first)
        hard_shuf = hard[rng.permutation(len(hard))]
        out = np.empty(n, dtype=np.int64)
        slots = np.linspace(0, n - 1, len(hard_shuf)).round().astype(int)
        slots = np.unique(slots)
        # unique() can drop a slot or two on rounding; pad from the end
        while len(slots) < len(hard_shuf):
            cand = n - 1 - (len(hard_shuf) - len(slots))
            if cand not in slots:
                slots = np.append(slots, cand)
            else:
                slots = np.append(slots, slots[-1] - 1)
            slots = np.unique(slots)
        mask = np.ones(n, dtype=bool); mask[slots] = False
        out[slots] = hard_shuf[:len(slots)]
        out[mask] = base[:mask.sum()]
        assert len(np.unique(out)) == n
        return out
    raise ValueError(variant)

def train_variant(model, data, variant, hard_first, seed, val_mask):
    X, pat, ts, lens, starts, tidx, gids = data
    rng = np.random.default_rng(seed)  # same stream family as original
    params = model.params()
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    step = 0; hist = []
    for epoch in range(EPOCHS):
        order = epoch_order(variant, hard_first, rng)
        lr_e = LR * (0.5 ** (epoch / max(1, EPOCHS * 0.6)))
        for i in range(0, len(order), BATCH):
            batch = order[i:i + BATCH]; B = len(batch)
            idx, sb, lb = T.batch_index(starts, lens, batch)
            Xb, patb, tsb = X[idx], pat[idx], ts[idx]
            h = np.tanh(Xb @ model.W1 + model.b1)
            s = h @ model.W2 + model.b2[0] + model.pat[patb]
            p = T.segment_softmax(s, sb, lb)
            target = np.zeros_like(p)
            target[sb + tidx[batch]] += 1.0 - SOFT
            cand = tsb > -30000
            tsc = np.where(cand, tsb / 100.0, -1e9)
            tmx = np.maximum.reduceat(tsc, sb)
            te = np.where(cand, np.exp((tsc - np.repeat(tmx, lb)) / TEMP), 0.0)
            tz = np.add.reduceat(te, sb)
            target += SOFT * te / np.repeat(np.maximum(tz, 1e-12), lb)
            ds = (p - target) / B
            dh = np.outer(ds, model.W2) * (1.0 - h * h)
            dpat = np.zeros(378, dtype=np.float32)
            np.add.at(dpat, patb, ds); dpat += WD * model.pat
            grads = [(Xb.T @ dh + WD * model.W1).astype(np.float32),
                     dh.sum(axis=0).astype(np.float32),
                     (h.T @ ds + WD * model.W2).astype(np.float32),
                     np.array([ds.sum()], dtype=np.float32), dpat]
            step += 1
            for j, (par, g) in enumerate(zip(params, grads)):
                m_adam[j] = 0.9 * m_adam[j] + 0.1 * g
                v_adam[j] = 0.999 * v_adam[j] + 0.001 * g * g
                mh = m_adam[j] / (1 - 0.9 ** step)
                vh = v_adam[j] / (1 - 0.999 ** step)
                par -= (lr_e * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        va, vce = T.evaluate(model, X, pat, lens, starts, tidx,
                             np.where(val_mask)[0])
        hist.append(dict(epoch=epoch, val_agree=round(float(va), 4),
                         val_ce=round(float(vce), 4)))
    return hist, step

def main():
    t0 = time.time()
    data = T.load_data(DATA)
    X, pat, ts, lens, starts, tidx, gids = data
    val_mask = (gids % 10 == 9)
    train_idx = np.where(~val_mask)[0]
    hard_first, marg, near = difficulty(data, train_idx)
    print(f'positions {len(lens)} train {len(train_idx)} '
          f'val {val_mask.sum()} load {time.time()-t0:.1f}s', flush=True)
    print('hardest decile margin max',
          float(marg[hard_first[len(hard_first)//10]]),
          'quartile margin max',
          float(marg[hard_first[len(hard_first)//4]]), flush=True)
    results_path = f'{OUT}/results/train_results.json'
    results = json.load(open(results_path)) if os.path.exists(results_path) else {}
    for seed in SEEDS:
        for variant in VARIANTS:
            name = f'{variant}_s{seed}'
            if name in results:
                print('skip', name, flush=True); continue
            rng_init = np.random.default_rng(seed)
            model = T.Model(9, True, 0.0, rng_init)
            t1 = time.time()
            hist, steps = train_variant(model, data, variant, hard_first,
                                        seed, val_mask)
            va, vce = T.evaluate(model, X, pat, lens, starts, tidx,
                                 np.where(val_mask)[0])
            out = f'{OUT}/weights/{name}'
            T.save_float(model, out + '.bin')
            T.save_int8(model, out + '_q.bin')
            mq = copy.deepcopy(model)
            for attr in ['W1', 'b1']:
                q, sc = T.quantize(getattr(model, attr))
                setattr(mq, attr, q.astype(np.float32) * sc)
            q, sc = T.quantize(np.concatenate([model.W2, model.b2]))
            mq.W2 = q[:-1].astype(np.float32) * sc
            mq.b2 = q[-1:].astype(np.float32) * sc
            q, sc = T.quantize(model.pat)
            mq.pat = q.astype(np.float32) * sc
            qva, qvce = T.evaluate(mq, X, pat, lens, starts, tidx,
                                   np.where(val_mask)[0])
            results[name] = dict(variant=variant, seed=seed,
                int8_param_bytes=T.int8_param_bytes(model),
                val_agree=float(va), val_ce=float(vce),
                quant_val_agree=float(qva), quant_val_ce=float(qvce),
                steps=steps, history=hist,
                train_seconds=round(time.time() - t1, 1))
            json.dump(results, open(results_path, 'w'), indent=1)
            print(name, f"val {va:.4f} qval {qva:.4f} steps {steps} "
                  f"{time.time()-t1:.1f}s", flush=True)
    print('done', round(time.time() - t0, 1), 's')

if __name__ == '__main__':
    main()
