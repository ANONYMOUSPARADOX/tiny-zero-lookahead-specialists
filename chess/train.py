#!/usr/bin/env python3
"""Distill teacher root scores into zero-lookahead per-move MLP student.
Score(move) = MLP(features) + table[piece, to-square]. Argmax over legal moves only.
Loss: cross-entropy to soft targets softmax(teacher_score/T) + value MSE to tanh(score/400).
INT8: per-group scales (W1, b1, W2+b2, table), 4 float32 scales appended, exact file bytes counted.
"""
import os, json, math, argparse, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NF = 44
WEAK_IDX = [10, 11, 9, 5, 14, 17]  # material delta, PST delta, capture, moving value, promo, check
TEMP = 90.0
LOGIT_SCALE = 4.0
REC = np.dtype([("ti", "<u2"), ("sc", "<i2"), ("x", "<f4", (NF,))])  # 180 bytes

def load_dataset(bin_path, meta_path):
    meta = json.load(open(meta_path))
    data = open(bin_path, "rb").read()
    # first pass: count rows
    off = 0; lens = []
    for _ in range(len(meta)):
        n = data[off]; lens.append(n); off += 1 + REC.itemsize * n
    assert off == len(data), (off, len(data))
    total = sum(lens)
    X = np.empty((total, NF), dtype=np.float32)
    ti = np.empty(total, dtype=np.int64)
    sc = np.empty(total, dtype=np.float32)
    starts = np.empty(len(meta), dtype=np.int64)
    off = 0; row = 0
    for i, n in enumerate(lens):
        starts[i] = row
        if n:
            rec = np.frombuffer(data, dtype=REC, count=n, offset=off + 1)
            X[row:row+n] = rec["x"]; ti[row:row+n] = rec["ti"]; sc[row:row+n] = rec["sc"]
            row += n
        off += 1 + REC.itemsize * n
    games = np.array([r["game"] for r in meta], dtype=np.int64)
    return {"X": X, "ti": ti, "sc": sc, "starts": starts, "lens": np.array(lens),
            "games": games, "npos": len(meta)}

def merge(ds_list):
    X = np.concatenate([d["X"] for d in ds_list])
    ti = np.concatenate([d["ti"] for d in ds_list])
    sc = np.concatenate([d["sc"] for d in ds_list])
    starts = []; lens = []; games = []; row = 0
    for d in ds_list:
        starts.append(d["starts"] + row); lens.append(d["lens"]); games.append(d["games"])
        row += len(d["X"])
    return {"X": X, "ti": ti, "sc": sc, "starts": np.concatenate(starts),
            "lens": np.concatenate(lens), "games": np.concatenate(games),
            "npos": sum(d["npos"] for d in ds_list)}

def forward(params, X, ti, weak):
    W1, b1, W2, b2, T = params
    Xf = X[:, WEAK_IDX] if weak else X
    Hact = np.tanh(Xf @ W1 + b1)
    s = Hact @ W2 + b2
    if T is not None: s = s + T[ti]
    return s, Hact, Xf

def evaluate(params, ds, pos_idx, weak):
    """teacher agreement, top3, mean regret (clamped cp), vectorized over segments"""
    pos_idx = [i for i in pos_idx if ds["lens"][i] > 0]
    rows = np.concatenate([np.arange(ds["starts"][i], ds["starts"][i] + ds["lens"][i]) for i in pos_idx])
    s_all, _, _ = forward(params, ds["X"][rows], ds["ti"][rows], weak)
    t_all = np.clip(ds["sc"][rows], -1500, 1500)
    lens = ds["lens"][pos_idx]
    seg_start = np.zeros(len(pos_idx), dtype=np.int64); seg_start[1:] = np.cumsum(lens)[:-1]
    seg_id = np.repeat(np.arange(len(pos_idx)), lens)
    def seg_argmax(vals):
        vmax = np.maximum.reduceat(vals, seg_start)
        is_max = vals == vmax[seg_id]
        idx = np.where(is_max, np.arange(len(vals)), len(vals) + 1)
        return np.minimum.reduceat(idx, seg_start)
    pick = seg_argmax(s_all); best = seg_argmax(t_all)
    agree = int(np.sum(pick == best))
    regret = float(np.sum(t_all[best] - t_all[pick]))
    # top3: rank of teacher best move in student scores within segment
    best_s = s_all[best]
    rank = np.add.reduceat((s_all > best_s[seg_id]).astype(np.int64), seg_start)
    top3 = int(np.sum(rank < 3))
    n = len(pos_idx)
    return {"agree_pct": round(100 * agree / n, 2), "top3_pct": round(100 * top3 / n, 2),
            "regret_cp": round(regret / n, 1), "npos": n}

def baseline_eval(ds, pos_idx, feat_idx):
    agree = 0; regret = 0.0; n = 0
    for i in pos_idx:
        ln = ds["lens"][i]
        if ln == 0: continue
        sl = slice(ds["starts"][i], ds["starts"][i] + ln)
        s = ds["X"][sl, feat_idx]; t = np.clip(ds["sc"][sl], -1500, 1500)
        pick = int(np.argmax(s)); best = int(np.argmax(t))
        agree += pick == best; regret += float(t[best] - t[pick]); n += 1
    return {"agree_pct": round(100 * agree / n, 2), "regret_cp": round(regret / n, 1), "npos": n}

def train(ds, train_pos, val_pos, H, weak=False, epochs=25, lr=3e-3, seed=7, batch_pos=256):
    rng = np.random.default_rng(seed)
    F = 6 if weak else NF
    W1 = (rng.standard_normal((F, H)) * math.sqrt(1.0 / F)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.standard_normal(H) * math.sqrt(1.0 / H)).astype(np.float32)
    b2 = np.float32(0.0)
    T = None if weak else np.zeros(384, dtype=np.float32)
    params = [W1, b1, W2, b2, T]
    # Adam state
    m = [np.zeros_like(p) if p is not None else None for p in params]
    v = [np.zeros_like(p) if p is not None else None for p in params]
    # b2 as array for uniform handling
    params[3] = np.zeros(1, dtype=np.float32); m[3] = np.zeros(1, dtype=np.float32); v[3] = np.zeros(1, dtype=np.float32)
    step = 0
    best = None; best_key = -1e18
    train_pos = np.array([i for i in train_pos if ds["lens"][i] > 0])
    for ep in range(epochs):
        rng.shuffle(train_pos)
        lr_ep = lr * (0.5 * (1 + math.cos(math.pi * ep / max(1, epochs))))
        tot_loss = 0.0; nb = 0
        for bstart in range(0, len(train_pos), batch_pos):
            bpos = train_pos[bstart:bstart+batch_pos]
            rows = np.concatenate([np.arange(ds["starts"][i], ds["starts"][i] + ds["lens"][i]) for i in bpos])
            Xb = ds["X"][rows]; tib = ds["ti"][rows]
            scb = np.clip(ds["sc"][rows], -1500, 1500)
            W1, b1, W2, b2a, T = params
            Xf = Xb[:, WEAK_IDX] if weak else Xb
            Hact = np.tanh(Xf @ W1 + b1)
            s = Hact @ W2 + b2a[0] + (T[tib] if T is not None else 0.0)
            ds_grad = np.zeros_like(s)
            # per-position soft targets, vectorized segment softmax over contiguous move groups
            lens_b = ds["lens"][bpos]
            seg_start = np.zeros(len(bpos), dtype=np.int64)
            seg_start[1:] = np.cumsum(lens_b)[:-1]
            seg_id = np.repeat(np.arange(len(bpos)), lens_b)
            tmax = np.maximum.reduceat(scb, seg_start)
            p_exp = np.exp((scb - tmax[seg_id]) / TEMP)
            p = p_exp / np.add.reduceat(p_exp, seg_start)[seg_id]
            logits = LOGIT_SCALE * s
            lmax = np.maximum.reduceat(logits, seg_start)
            q_exp = np.exp(logits - lmax[seg_id])
            q = q_exp / np.add.reduceat(q_exp, seg_start)[seg_id]
            best_b = tmax
            wpos = np.where((best_b < -1200) | (best_b > 1800), 0.25, 1.0)
            loss = float(np.sum(wpos[seg_id] * -p * np.log(q + 1e-12)) / len(bpos))
            ds_grad += (wpos[seg_id] * LOGIT_SCALE * (q - p) / len(bpos)).astype(np.float32)
            # value regression
            vtarget = np.tanh(scb / 400.0)
            loss += 0.5 * float(np.mean((s - vtarget) ** 2))
            ds_grad += (s - vtarget) / len(rows)
            grads = [None] * 5
            grads[2] = Hact.T @ ds_grad
            grads[3] = np.array([ds_grad.sum()], dtype=np.float32)
            dH = np.outer(ds_grad, W2) * (1 - Hact ** 2)
            grads[0] = Xf.T @ dH
            grads[1] = dH.sum(axis=0)
            if T is not None:
                gT = np.zeros_like(T); np.add.at(gT, tib, ds_grad); grads[4] = gT
            step += 1
            for k in range(5):
                if params[k] is None: continue
                g = grads[k].astype(np.float32)
                if k in (0, 2, 4):  # decoupled weight decay
                    params[k] -= lr_ep * 1e-5 * params[k]
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                mh = m[k] / (1 - 0.9 ** step); vh = v[k] / (1 - 0.999 ** step)
                params[k] -= (lr_ep * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
            tot_loss += loss; nb += 1
        val = evaluate([params[0], params[1], params[2], params[3][0], params[4]], ds, val_pos, weak)
        key = val["agree_pct"] - val["regret_cp"] / 50.0
        print(f"  ep {ep} loss {tot_loss/max(1,nb):.4f} val agree {val['agree_pct']}% regret {val['regret_cp']}cp", flush=True)
        if key > best_key:
            best_key = key
            best = [p.copy() if p is not None else None for p in params]
            best_val = val; best_ep = ep
    params = best
    return [params[0], params[1], params[2], params[3][0], params[4]], best_val, best_ep

def quantize_and_save(params, weak, out_prefix):
    W1, b1, W2, b2, T = params
    groups = [W1.ravel(), b1.ravel(), np.concatenate([W2.ravel(), [b2]])]
    if T is not None: groups.append(T.ravel())
    else: groups.append(np.zeros(0, dtype=np.float32))
    raw = bytearray(); scales = []
    deq = []
    for g in groups:
        if len(g) == 0:
            scales.append(1.0); deq.append(g); continue
        scale = float(np.max(np.abs(g))) / 127.0 if np.max(np.abs(g)) > 0 else 1.0
        q = np.clip(np.round(g / scale), -127, 127).astype(np.int8)
        raw += q.tobytes(); scales.append(scale); deq.append(q.astype(np.float32) * scale)
    int8_path = out_prefix + ".int8"
    with open(int8_path, "wb") as f:
        f.write(bytes(raw)); f.write(np.array(scales, dtype=np.float32).tobytes())
    # float version
    flat = np.concatenate([g.astype(np.float32) for g in groups if len(g)])
    float_path = out_prefix + ".float"
    flat.tofile(float_path)
    H = W1.shape[1]
    deq_params = [deq[0].reshape(W1.shape), deq[1], deq[2][:H], deq[2][H], (deq[3] if T is not None else None)]
    return {"int8_path": int8_path, "int8_bytes": os.path.getsize(int8_path),
            "float_path": float_path, "float_bytes": os.path.getsize(float_path),
            "nparams": int(len(flat)), "H": int(H)}, deq_params

def H_for_budget(budget, weak=False):
    F = 6 if weak else NF
    table = 0 if weak else 384
    # bytes = F*H + H + H + 1 + table + 16 scales
    H = (budget - 16 - 1 - table) // (F + 2)
    return int(H)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--weak", action="store_true")
    ap.add_argument("--no-dagger", action="store_true")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--initial-frac", type=float, default=1.0, help="fraction of initial train positions (equal-total control)")
    args = ap.parse_args()
    t0 = time.time()
    initial = load_dataset(os.path.join(HERE, "data/initial.bin"), os.path.join(HERE, "data/initial.meta.json"))
    print(f"initial {initial['npos']} pos {len(initial['X'])} rows")
    val_pos = [i for i in range(initial["npos"]) if initial["games"][i] % 10 == 9]
    train_pos_initial = [i for i in range(initial["npos"]) if initial["games"][i] % 10 != 9]
    if args.initial_frac < 1.0:
        rng = np.random.default_rng(99)
        keep = rng.permutation(len(train_pos_initial))[:int(len(train_pos_initial) * args.initial_frac)]
        train_pos_initial = [train_pos_initial[i] for i in sorted(keep)]
    if args.no_dagger:
        ds = initial; train_pos = train_pos_initial
    else:
        dagger = load_dataset(os.path.join(HERE, "data/dagger.bin"), os.path.join(HERE, "data/dagger.meta.json"))
        print(f"dagger {dagger['npos']} pos {len(dagger['X'])} rows")
        ds = merge([initial, dagger])
        train_pos = train_pos_initial + list(range(initial["npos"], ds["npos"]))
    H = H_for_budget(args.budget, args.weak)
    batch = 512 if H > 400 else 256
    print(f"{args.name}: budget {args.budget} H={H} weak={args.weak} train_pos={len(train_pos)} val={len(val_pos)}")
    print("PST argmax val:", baseline_eval(initial, val_pos, 12))
    print("greedy argmax val:", baseline_eval(initial, val_pos, 10))
    params, val, best_ep = train(ds, train_pos, val_pos, H, weak=args.weak,
                                 epochs=args.epochs, seed=args.seed, batch_pos=batch)
    out_prefix = os.path.join(HERE, "weights", args.name)
    info, deq_params = quantize_and_save(params, args.weak, out_prefix)
    val_int8 = evaluate(deq_params, initial, val_pos, args.weak)
    result = {"name": args.name, "budget": args.budget, "weak": args.weak,
              "no_dagger": args.no_dagger, "initial_frac": args.initial_frac,
              "train_positions": len(train_pos), "val_positions": len(val_pos),
              "best_epoch": best_ep, "val_float": val, "val_int8": val_int8,
              "seconds": round(time.time() - t0, 1), **info}
    print(json.dumps(result, indent=1))
    with open(out_prefix + ".json", "w") as f: json.dump(result, f, indent=1)

if __name__ == "__main__":
    main()
