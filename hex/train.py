#!/usr/bin/env python3
"""Train zero-lookahead Hex student MLP by distilling depth-4 tinyS.

Numpy only. Loss: cross-entropy over legal moves, mixture of hard teacher
move and soft targets from exact teacher candidate scores (temperature T,
non-candidates get zero teacher mass). Adam, minibatches of positions.

Data record format (see distill.c cmd_gen):
  uint8 nm, int8 teacher_idx, int16 pad, float teacher_value, int32 gid,
  per move: int16 move, int16 pattern, int16 teacher_score_x100
  (INT16_MIN = not a candidate), int8 feats[40] = round(feat*48).
"""
import argparse, json, struct, sys, time
import numpy as np

NF = 40

def load_data(paths):
    Xs, pats, tscores, lens, tidx, gids = [], [], [], [], [], []
    for path in paths:
        data = open(path, 'rb').read()
        off = 0
        n = len(data)
        while off + 12 <= n:
            nm, ti, pad, tval, gid = struct.unpack_from('<Bb h f i', data, off)
            if off + 12 + nm * (6 + NF) > n: break  # truncated tail (snapshot)
            off += 12
            rec = np.frombuffer(data, dtype=np.uint8, count=nm * (6 + NF), offset=off)
            off += nm * (6 + NF)
            rec = rec.reshape(nm, 6 + NF)
            mv_pat_ts = rec[:, :6].copy().view(np.int16).reshape(nm, 3)
            feats = rec[:, 6:].copy().view(np.int8).astype(np.float32) / 48.0
            Xs.append(feats)
            pats.append(mv_pat_ts[:, 1].astype(np.int64))
            tscores.append(mv_pat_ts[:, 2].astype(np.float32))
            lens.append(nm); tidx.append(ti); gids.append(gid)
    X = np.concatenate(Xs)
    pat = np.concatenate(pats)
    ts = np.concatenate(tscores)
    lens = np.array(lens, dtype=np.int64)
    starts = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=starts[1:])
    tidx = np.array(tidx, dtype=np.int64)
    gids = np.array(gids, dtype=np.int64)
    return X, pat, ts, lens, starts, tidx, gids

class Model:
    def __init__(self, H, use_pat, residual, rng):
        self.H, self.use_pat, self.residual = H, use_pat, residual
        self.W1 = (rng.normal(0, np.sqrt(2.0 / NF), (NF, H))).astype(np.float32)
        self.b1 = np.zeros(H, dtype=np.float32)
        self.W2 = (rng.normal(0, np.sqrt(1.0 / H), H)).astype(np.float32)
        self.b2 = np.zeros(1, dtype=np.float32)
        self.pat = np.zeros(378, dtype=np.float32) if use_pat else None
    def params(self):
        ps = [self.W1, self.b1, self.W2, self.b2]
        if self.use_pat: ps.append(self.pat)
        return ps
    def param_count(self):
        n = NF * self.H + self.H + self.H + 1
        if self.use_pat: n += 378
        return n
    def scores(self, X, pat):
        h = np.tanh(X @ self.W1 + self.b1)
        s = h @ self.W2 + self.b2[0] + self.residual * (X[:, 22] * 3.0)
        if self.use_pat: s = s + self.pat[pat]
        return s

def batch_index(starts, lens, batch):
    lb = lens[batch]
    sb = np.zeros(len(batch), dtype=np.int64); np.cumsum(lb[:-1], out=sb[1:])
    idx = np.arange(sb[-1] + lb[-1]) + np.repeat(starts[batch] - sb, lb)
    return idx, sb, lb

def segment_softmax(s, starts_b, lens_b):
    mx = np.maximum.reduceat(s, starts_b)
    e = np.exp(s - np.repeat(mx, lens_b))
    z = np.add.reduceat(e, starts_b)
    return e / np.repeat(z, lens_b)

def evaluate(model, X, pat, lens, starts, tidx, pos_idx):
    """Teacher agreement + CE on given positions (chunked)."""
    agree = 0; ce = 0.0
    if len(pos_idx) == 0: return 0.0, 0.0
    for i in range(0, len(pos_idx), 2000):
        batch = pos_idx[i:i + 2000]
        idx, sb, lb = batch_index(starts, lens, batch)
        s = model.scores(X[idx], pat[idx])
        mx = np.maximum.reduceat(s, sb)
        best_local = np.zeros(len(batch), dtype=np.int64)
        # argmax per segment
        s_shift = s - np.repeat(mx, lb)
        is_max = (s_shift == 0)
        # first max per segment
        pos_in_seg = np.arange(len(s)) - np.repeat(sb, lb)
        cand = np.where(is_max, pos_in_seg, 10 ** 9)
        best_local = np.minimum.reduceat(cand, sb)
        agree += int(np.sum(best_local == tidx[batch]))
        lse = mx + np.log(np.add.reduceat(np.exp(s_shift), sb))
        ce += float(np.sum(lse - s[sb + tidx[batch]]))
    return agree / len(pos_idx), ce / len(pos_idx)

def train(model, data, epochs, lr, wd, soft_alpha, temp, batch_pos, seed,
          val_mask):
    X, pat, ts, lens, starts, tidx, gids = data
    rng = np.random.default_rng(seed)
    train_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]
    params = model.params()
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    step = 0
    hist = []
    for epoch in range(epochs):
        order = train_idx[rng.permutation(len(train_idx))]
        lr_e = lr * (0.5 ** (epoch / max(1, epochs * 0.6)))
        for i in range(0, len(order), batch_pos):
            batch = order[i:i + batch_pos]
            B = len(batch)
            idx, sb, lb = batch_index(starts, lens, batch)
            Xb, patb, tsb = X[idx], pat[idx], ts[idx]
            h_pre = Xb @ model.W1 + model.b1
            h = np.tanh(h_pre)
            s = h @ model.W2 + model.b2[0] + model.residual * (Xb[:, 22] * 3.0)
            if model.use_pat: s = s + model.pat[patb]
            p = segment_softmax(s, sb, lb)
            # target distribution: (1-soft_alpha) hard + soft_alpha soft
            target = np.zeros_like(p)
            target[sb + tidx[batch]] += 1.0 - soft_alpha
            if soft_alpha > 0:
                cand = tsb > -30000
                tsc = np.where(cand, tsb / 100.0, -1e9)
                tmx = np.maximum.reduceat(tsc, sb)
                te = np.where(cand, np.exp((tsc - np.repeat(tmx, lb)) / temp), 0.0)
                tz = np.add.reduceat(te, sb)
                target += soft_alpha * te / np.repeat(np.maximum(tz, 1e-12), lb)
            ds = (p - target) / B
            grads = []
            dW2 = h.T @ ds + wd * model.W2
            db2 = np.array([ds.sum()], dtype=np.float32)
            dh = np.outer(ds, model.W2) * (1.0 - h * h)
            dW1 = Xb.T @ dh + wd * model.W1
            db1 = dh.sum(axis=0)
            grads = [dW1.astype(np.float32), db1.astype(np.float32),
                     dW2.astype(np.float32), db2]
            if model.use_pat:
                dpat = np.zeros(378, dtype=np.float32)
                np.add.at(dpat, patb, ds)
                dpat += wd * model.pat
                grads.append(dpat)
            step += 1
            for j, (par, g) in enumerate(zip(params, grads)):
                m_adam[j] = 0.9 * m_adam[j] + 0.1 * g
                v_adam[j] = 0.999 * v_adam[j] + 0.001 * g * g
                mh = m_adam[j] / (1 - 0.9 ** step)
                vh = v_adam[j] / (1 - 0.999 ** step)
                par -= (lr_e * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        if epoch % 2 == 0 or epoch == epochs - 1:
            va, vce = evaluate(model, X, pat, lens, starts, tidx, val_idx)
            ta, tce = evaluate(model, X, pat, lens, starts, tidx,
                               train_idx[:4000])
            hist.append(dict(epoch=epoch, val_agree=round(float(va), 4),
                             val_ce=round(float(vce), 4),
                             train_agree=round(float(ta), 4)))
            print(f"epoch {epoch} val_agree {va:.4f} val_ce {vce:.4f} "
                  f"train_agree {ta:.4f}", flush=True)
    return hist

def save_float(model, path):
    with open(path, 'wb') as f:
        f.write(b'STU1')
        f.write(struct.pack('<4i', NF, model.H, int(model.use_pat), 0))
        f.write(struct.pack('<f', model.residual))
        # W1 stored [H][NF] row-major for C
        f.write(model.W1.T.astype(np.float32).tobytes())
        f.write(model.b1.astype(np.float32).tobytes())
        f.write(model.W2.astype(np.float32).tobytes())
        f.write(model.b2.astype(np.float32).tobytes())
        if model.use_pat: f.write(model.pat.astype(np.float32).tobytes())

def quantize(arr):
    mx = np.max(np.abs(arr))
    scale = mx / 127.0 if mx > 0 else 1.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, scale

def save_int8(model, path):
    qW1, sW1 = quantize(model.W1.T)
    qb1, sb1 = quantize(model.b1)
    qW2, sW2 = quantize(np.concatenate([model.W2, model.b2]))
    if model.use_pat:
        qpat, spat = quantize(model.pat)
    else:
        qpat, spat = np.zeros(0, np.int8), 1.0
    scales = np.array([sW1, sb1, sW2, spat], dtype=np.float16)
    with open(path, 'wb') as f:
        f.write(b'STU1')
        f.write(struct.pack('<4i', NF, model.H, int(model.use_pat), 1))
        f.write(struct.pack('<f', model.residual))
        f.write(scales.tobytes())
        f.write(qW1.tobytes()); f.write(qb1.tobytes()); f.write(qW2.tobytes())
        if model.use_pat: f.write(qpat.tobytes())
    return dict(scales=[float(x) for x in scales])

def int8_param_bytes(model):
    # int8 weights+biases (+pattern) + 4 float16 scales
    return model.param_count() + 8

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='+', required=True)
    ap.add_argument('--H', type=int, required=True)
    ap.add_argument('--pat', action='store_true')
    ap.add_argument('--residual', type=float, default=0.0)
    ap.add_argument('--epochs', type=int, default=14)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--soft-alpha', type=float, default=0.5)
    ap.add_argument('--temp', type=float, default=0.35)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', required=True, help='prefix for .bin and _q.bin')
    args = ap.parse_args()
    t0 = time.time()
    data = load_data(args.data)
    X, pat, ts, lens, starts, tidx, gids = data
    val_mask = (gids % 10 == 9)
    print(f"positions {len(lens)} moves {len(X)} val {val_mask.sum()} "
          f"load {time.time()-t0:.1f}s", flush=True)
    rng = np.random.default_rng(args.seed)
    model = Model(args.H, args.pat, args.residual, rng)
    hist = train(model, data, args.epochs, args.lr, args.wd, args.soft_alpha,
                 args.temp, args.batch, args.seed, val_mask)
    va, vce = evaluate(model, X, pat, lens, starts, tidx, np.where(val_mask)[0])
    save_float(model, args.out + '.bin')
    qinfo = save_int8(model, args.out + '_q.bin')
    # quantized agreement: reload dequantized into a copy
    import copy
    mq = copy.deepcopy(model)
    for attr in ['W1', 'b1']:
        q, s = quantize(getattr(model, attr)); setattr(mq, attr, q.astype(np.float32) * s)
    q, s = quantize(np.concatenate([model.W2, model.b2]))
    mq.W2 = q[:-1].astype(np.float32) * s; mq.b2 = q[-1:].astype(np.float32) * s
    if model.use_pat:
        q, s = quantize(model.pat); mq.pat = q.astype(np.float32) * s
    qva, qvce = evaluate(mq, X, pat, lens, starts, tidx, np.where(val_mask)[0])
    result = dict(H=args.H, pat=args.pat, residual=args.residual,
                  param_count=model.param_count(),
                  int8_param_bytes=int8_param_bytes(model),
                  float_param_bytes=model.param_count() * 4,
                  positions=int(len(lens)), val_agree=float(va), val_ce=float(vce),
                  quant_val_agree=float(qva), quant_val_ce=float(qvce),
                  epochs=args.epochs, soft_alpha=args.soft_alpha, temp=args.temp,
                  wd=args.wd, lr=args.lr, history=hist,
                  train_seconds=round(time.time() - t0, 1), quant=qinfo)
    json.dump(result, open(args.out + '.json', 'w'), indent=1)
    print(json.dumps({k: result[k] for k in
          ['H','pat','residual','param_count','int8_param_bytes','val_agree',
           'quant_val_agree','train_seconds']}))

if __name__ == '__main__':
    main()
