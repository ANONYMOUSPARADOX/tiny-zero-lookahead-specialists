#!/usr/bin/env python3
"""Distill teacher search scores into zero-lookahead student.
Student = pattern table subset + MLP over 44 rich per-move features.
Loss: centered MSE on exact teacher scores + hinge on upper bounds
+ softmax cross entropy to teacher soft targets (temperature 4 discs).
Output scale: disc difference / 16.
"""
import argparse, json, math, os, struct, sys, time
import numpy as np

NF = 44
CANON = [1640,1640,1640,1640,560,182,65,20,5096,200,182]
INST_TYPES = [0,1,2,2,2,2,1,0,0,1,2,2,2,2,1,0,3,4,5,6,7,4,5,6,7,7,6,5,4,3,4,5,6,7,8,8,8,8,9,9,9,9,10,10,10,10,10,10,10,10]
TEACHER_TYPE_OFF = np.cumsum([0]+CANON[:8]).tolist()  # offsets within teacher stage
TEACHER_CANON_PER_STAGE = 12483

CONFIGS = {
    # name: H, bounds (empties thresholds), types, teacher stage groups for init
    "s765": dict(H=4,  bounds=[25],          types=[6,7,9],          stage_groups=[[0,1,2],[3,4]]),
    "s2k":  dict(H=17, bounds=[25],          types=[10,9,5,6],       stage_groups=[[0,1,2],[3,4]]),
    "s8k":  dict(H=9,  bounds=[35,20],       types=[0,9,4,5],        stage_groups=[[0,1],[2,3],[3,4]]),
    "s62k": dict(H=2,  bounds=[45,35,25,15], types=[0,1,2,3,4,5,6,8],stage_groups=[[0],[1],[2],[3],[4]]),
}

def config_layout(cfg):
    types = cfg["types"]
    perstage = sum(CANON[t] for t in types)
    ngroups = len(cfg["bounds"]) + 1
    type_offset = {}
    off = 0
    for t in types:
        type_offset[t] = off
        off += CANON[t]
    npat = perstage * ngroups
    mlp = cfg["H"]*NF + cfg["H"] + cfg["H"] + 1
    param_bytes = npat + mlp + 4  # 4 int8 scale bytes
    return perstage, ngroups, type_offset, npat, mlp, param_bytes

def group_of_empties(cfg):
    g = np.zeros(65, dtype=np.int64)
    for e in range(65):
        g[e] = sum(1 for b in cfg["bounds"] if e < b)
    return g

def load_dataset(path):
    data = open(path, "rb").read()
    assert data[:5] == b"OTHD1", path
    n, nf, ns = struct.unpack_from("<iii", data, 5)
    assert nf == NF and ns == len(INST_TYPES), (nf, ns)
    # first pass: nmoves
    off = 17
    empties = np.zeros(n, dtype=np.int64)
    nmoves = np.zeros(n, dtype=np.int64)
    rec = nf + ns*3 + 4  # per move: mv, exact, y(2), xq[nf], poss[2*ns], signs[ns]
    for i in range(n):
        empties[i] = data[off]; nmoves[i] = data[off+1]
        off += 4 + nmoves[i]*rec
    mmax = int(nmoves.max())
    X = np.zeros((n, mmax, nf), dtype=np.int8)
    pos = np.full((n, mmax, ns), -1, dtype=np.int16)
    sign = np.zeros((n, mmax, ns), dtype=np.int8)
    y = np.zeros((n, mmax), dtype=np.float32)
    exact = np.zeros((n, mmax), dtype=bool)
    mask = np.zeros((n, mmax), dtype=bool)
    moves = np.full((n, mmax), -1, dtype=np.int64)
    off = 17
    for i in range(n):
        nm = int(nmoves[i]); off += 4
        for k in range(nm):
            moves[i,k] = data[off]; exact[i,k] = data[off+1] > 0
            yv = struct.unpack_from("<h", data, off+2)[0]
            y[i,k] = yv / 13.0 / 16.0  # teacher units -> discs -> /16
            base = off + 4
            X[i,k] = np.frombuffer(data, dtype=np.int8, count=nf, offset=base)
            pos[i,k] = np.frombuffer(data, dtype=np.int16, count=ns, offset=base+nf)
            sign[i,k] = np.frombuffer(data, dtype=np.int8, count=ns, offset=base+nf+2*ns)
            mask[i,k] = True
            off += rec
    return dict(X=X, pos=pos, sign=sign, y=y, exact=exact, mask=mask,
                empties=empties, moves=moves, n=n, mmax=mmax)

def concat_datasets(ds_list):
    mmax = max(d["mmax"] for d in ds_list)
    out = {}
    for key in ["X","pos","sign","y","exact","mask","moves"]:
        parts = []
        for d in ds_list:
            a = d[key]
            if a.shape[1] < mmax:
                pad_shape = (a.shape[0], mmax - a.shape[1]) + a.shape[2:]
                pad_val = -1 if key in ("pos","moves") else 0
                a = np.concatenate([a, np.full(pad_shape, pad_val, dtype=a.dtype)], axis=1)
            parts.append(a)
        out[key] = np.concatenate(parts, axis=0)
    out["empties"] = np.concatenate([d["empties"] for d in ds_list])
    out["n"] = sum(d["n"] for d in ds_list)
    out["mmax"] = mmax
    return out

def teacher_init_pattern(cfg, params_path):
    perstage, ngroups, type_offset, npat, mlp, pb = config_layout(cfg)
    raw = open(params_path, "rb").read()
    assert raw[0:1] == b"O"
    scale = raw[1]
    payload = np.frombuffer(raw[2:], dtype=np.int8).astype(np.float32)
    W = np.zeros(npat, dtype=np.float32)
    for g, stages in enumerate(cfg["stage_groups"]):
        for t in cfg["types"]:
            if t >= 9:
                continue  # custom types start at zero
            vals = []
            for st in stages:
                o = st*TEACHER_CANON_PER_STAGE + TEACHER_TYPE_OFF[t]
                vals.append(payload[o:o+CANON[t]])
            avg = np.mean(vals, axis=0)
            dst = g*perstage + type_offset[t]
            W[dst:dst+CANON[t]] = avg / scale / 16.0
    return W

class Adam:
    def __init__(self, shape, lr):
        self.m = np.zeros(shape, dtype=np.float32)
        self.v = np.zeros(shape, dtype=np.float32)
        self.t = 0
        self.lr = lr
    def step(self, w, g, lr_scale=1.0):
        self.t += 1
        self.m = 0.9*self.m + 0.1*g
        self.v = 0.999*self.v + 0.001*g*g
        mh = self.m / (1 - 0.9**self.t)
        vh = self.v / (1 - 0.999**self.t)
        w -= (self.lr * lr_scale) * mh / (np.sqrt(vh) + 1e-8)
        return w

def prepare_pattern_index(ds, cfg):
    perstage, ngroups, type_offset, npat, mlp, pb = config_layout(cfg)
    sel = [i for i,t in enumerate(INST_TYPES) if t in cfg["types"]]
    groups = group_of_empties(cfg)[ds["empties"]]  # [N]
    pos = ds["pos"][:, :, sel].astype(np.int64)     # [N,M,I]
    sign = ds["sign"][:, :, sel].astype(np.float32)
    type_off_arr = np.array([type_offset[INST_TYPES[i]] for i in sel], dtype=np.int64)
    idx = groups[:,None,None]*perstage + type_off_arr[None,None,:] + np.maximum(pos, 0)
    idx = np.where(pos >= 0, idx, npat)  # dummy zero slot
    sign = np.where(pos >= 0, sign, 0.0).astype(np.float32)
    return idx.astype(np.int64), sign

def forward(params, Xb, idxb, signb):
    pat, W1, b1, W2, b2 = params
    B, M, I = idxb.shape
    pat_sum = np.sum(signb * pat[idxb], axis=2)  # [B,M]
    Xf = Xb.reshape(B*M, NF).astype(np.float32) / 64.0
    hid = np.tanh(Xf @ W1.T + b1)               # [B*M,H]
    mlp_out = (hid @ W2 + b2).reshape(B, M)
    return pat_sum + mlp_out, hid, Xf

def evaluate(params, ds, idx, sign, batch=1024):
    agree = 0; tot = 0; se = 0.0; se_n = 0
    for i in range(0, ds["n"], batch):
        sl = slice(i, min(i+batch, ds["n"]))
        s, _, _ = forward(params, ds["X"][sl], idx[sl], sign[sl])
        mask = ds["mask"][sl]; y = ds["y"][sl]; exact = ds["exact"][sl]
        s_masked = np.where(mask, s, -1e9)
        y_masked = np.where(mask, y, -1e9)
        agree += int(np.sum(np.argmax(s_masked, axis=1) == np.argmax(y_masked, axis=1)))
        tot += s.shape[0]
        em = exact & mask
        # centered residual per position over exact moves
        resid = (s - y) * em
        cnt = np.maximum(em.sum(axis=1, keepdims=True), 1)
        resid_c = (resid - resid.sum(axis=1, keepdims=True)/cnt) * em
        se += float(np.sum(resid_c**2)); se_n += int(em.sum())
    return agree/tot, math.sqrt(se/max(se_n,1))*16.0  # agreement, centered RMSE in discs

def train(cfg_name, train_ds, val_ds, args):
    cfg = CONFIGS[cfg_name]
    H = cfg["H"]
    perstage, ngroups, type_offset, npat, mlp_n, param_bytes = config_layout(cfg)
    rng = np.random.default_rng(args.seed)
    pat_init = teacher_init_pattern(cfg, args.teacher_params)
    pat = np.concatenate([pat_init, [0.0]]).astype(np.float32)  # dummy slot
    W1 = (rng.standard_normal((H, NF), dtype=np.float32) * (0.5/math.sqrt(NF))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.standard_normal(H, dtype=np.float32) * (0.1/math.sqrt(H))).astype(np.float32)
    b2 = np.float32(0.0)
    if args.weak:
        keep = [2,4,7,25]
        mask_feat = np.zeros(NF, dtype=np.float32); mask_feat[keep] = 1.0
        train_ds = dict(train_ds); val_ds = dict(val_ds)
        train_ds["X"] = (train_ds["X"].astype(np.float32) * mask_feat).astype(np.int8)
        val_ds["X"] = (val_ds["X"].astype(np.float32) * mask_feat).astype(np.int8)
    idx_tr, sign_tr = prepare_pattern_index(train_ds, cfg)
    idx_va, sign_va = prepare_pattern_index(val_ds, cfg)
    params = [pat, W1, b1, W2, b2]
    agree0, rmse0 = evaluate(params, val_ds, idx_va, sign_va)
    print(f"[{cfg_name}] init val agreement {agree0:.4f} centered RMSE {rmse0:.2f} discs "
          f"npat {npat} H {H} param_bytes {param_bytes}", flush=True)
    opts = [Adam(pat.shape, args.lr_pat), Adam(W1.shape, args.lr_mlp),
            Adam(b1.shape, args.lr_mlp), Adam(W2.shape, args.lr_mlp),
            Adam((1,), args.lr_mlp)]
    best_agree = -1; best_params = None; best_epoch = -1
    N = train_ds["n"]; B = args.batch
    T = 0.25  # softmax temperature in output units (4 discs)
    for epoch in range(args.epochs):
        lr_scale = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * epoch / max(args.epochs-1,1)))
        perm = rng.permutation(N)
        tot_loss = 0.0; nb = 0
        for i in range(0, N, B):
            sel = perm[i:i+B]
            Xb = train_ds["X"][sel]; yb = train_ds["y"][sel]
            mask = train_ds["mask"][sel]; exact = train_ds["exact"][sel]
            idxb = idx_tr[sel]; signb = sign_tr[sel]
            s, hid, Xf = forward(params, Xb, idxb, signb)
            Bb, M = s.shape
            ds_grad = np.zeros_like(s)
            # centered MSE on exact moves
            em = (exact & mask).astype(np.float32)
            resid = (s - yb) * em
            cnt = np.maximum(em.sum(axis=1, keepdims=True), 1.0)
            resid_c = (resid - resid.sum(axis=1, keepdims=True)/cnt) * em
            loss_mse = float(np.sum(resid_c**2) / max(em.sum(),1))
            ds_grad += 2.0 * resid_c / max(em.sum(),1) * Bb  # scale to per-position
            # hinge on bounded moves: student should not exceed bound + 0.5 disc
            bm = (mask & ~exact).astype(np.float32)
            over = np.maximum(s - yb - 0.03125, 0.0) * bm
            loss_hinge = float(np.sum(over**2) / max(bm.sum(),1)) if bm.sum() else 0.0
            if bm.sum():
                ds_grad += 2.0 * over / max(bm.sum(),1) * Bb * 0.5
            # softmax CE to teacher soft targets
            y_masked = np.where(mask, yb, -1e9)
            p = np.exp((y_masked - y_masked.max(axis=1, keepdims=True)) / T)
            p = p * mask; p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
            s_masked = np.where(mask, s, -1e9)
            q = np.exp((s_masked - s_masked.max(axis=1, keepdims=True)) / T)
            q = q * mask; q /= np.maximum(q.sum(axis=1, keepdims=True), 1e-12)
            loss_ce = float(-np.sum(p * np.log(np.maximum(q,1e-12))) / Bb)
            ds_grad += args.ce_weight * (q - p) / T / Bb * Bb  # per-position scale
            ds_grad *= mask
            tot_loss += loss_mse + loss_hinge + args.ce_weight*loss_ce; nb += 1
            # backprop pattern
            gpat = np.bincount(idxb.ravel(),
                               weights=(ds_grad[:,:,None] * signb).ravel(),
                               minlength=npat+1).astype(np.float32)
            gpat[:npat] += args.wd_pat * (pat[:npat] - pat_init)
            gpat[npat] = 0.0
            # backprop MLP
            ds_flat = ds_grad.reshape(Bb*M)
            gW2 = hid.T @ ds_flat + args.wd_mlp * W2
            gb2 = np.array([ds_flat.sum()], dtype=np.float32)
            dhid = np.outer(ds_flat, W2) * (1 - hid**2)
            gW1 = dhid.T @ Xf + args.wd_mlp * W1
            gb1 = dhid.sum(axis=0)
            # normalize gradients by batch positions (already per-position scaled)
            pat = opts[0].step(pat, gpat / Bb, lr_scale); pat[npat] = 0.0
            W1 = opts[1].step(W1, gW1 / Bb, lr_scale)
            b1 = opts[2].step(b1, gb1 / Bb, lr_scale)
            W2 = opts[3].step(W2, gW2 / Bb, lr_scale)
            b2 = np.float32(opts[4].step(np.array([b2], dtype=np.float32), gb2 / Bb, lr_scale)[0])
            params = [pat, W1, b1, W2, b2]
        if (epoch+1) % args.eval_every == 0 or epoch == args.epochs-1:
            agree, rmse = evaluate(params, val_ds, idx_va, sign_va)
            print(f"[{cfg_name}] epoch {epoch+1}/{args.epochs} loss {tot_loss/max(nb,1):.4f} "
                  f"val agreement {agree:.4f} centered RMSE {rmse:.2f} discs", flush=True)
            if agree > best_agree:
                best_agree = agree; best_epoch = epoch+1
                best_params = [pat.copy(), W1.copy(), b1.copy(), W2.copy(), np.float32(b2)]
    if best_params is None:
        best_params = params; best_agree, _ = evaluate(params, val_ds, idx_va, sign_va)
    agree, rmse = evaluate(best_params, val_ds, idx_va, sign_va)
    print(f"[{cfg_name}] best epoch {best_epoch} val agreement {agree:.4f} RMSE {rmse:.2f}", flush=True)
    return best_params, dict(val_agreement=agree, val_centered_rmse_discs=rmse,
                             init_val_agreement=agree0, best_epoch=best_epoch,
                             param_bytes=param_bytes, npat=npat, H=H)

def export_student(path, cfg_name, params):
    cfg = CONFIGS[cfg_name]
    perstage, ngroups, type_offset, npat, mlp_n, param_bytes = config_layout(cfg)
    pat, W1, b1, W2, b2 = params
    type_included = [1 if t in cfg["types"] else 0 for t in range(11)]
    type_off = [type_offset.get(t, 0) for t in range(11)]
    groups = group_of_empties(cfg).astype(np.int32)
    with open(path, "wb") as f:
        f.write(b"STU1\0\0")
        f.write(struct.pack("<iiii", cfg["H"], ngroups, perstage, npat))
        f.write(struct.pack("<11i", *type_included))
        f.write(struct.pack("<11i", *type_off))
        f.write(groups.tobytes())
        f.write(pat[:npat].astype(np.float32).tobytes())
        f.write(W1.astype(np.float32).tobytes())
        f.write(b1.astype(np.float32).tobytes())
        f.write(W2.astype(np.float32).tobytes())
        f.write(struct.pack("<f", float(b2)))

def quantize_params(params):
    pat, W1, b1, W2, b2 = params
    def q(arr, scale=None):
        if scale is None:
            scale = max(float(np.max(np.abs(arr))) / 127.0, 1e-12)
        qi = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        return qi, (qi.astype(np.float32) * np.float32(scale)), scale
    pat_q, pat_dq, s_pat = q(pat[:-1] if len(pat) > 0 else pat)
    W1_q, W1_dq, s_w1 = q(W1)
    b1_q, b1_dq, s_b1 = q(b1)
    w2b2 = np.concatenate([W2, [float(b2)]]).astype(np.float32)
    w2b2_q, w2b2_dq, s_w2 = q(w2b2)
    dq = [np.concatenate([pat_dq, [0.0]]).astype(np.float32), W1_dq, b1_dq,
          w2b2_dq[:-1].astype(np.float32), np.float32(w2b2_dq[-1])]
    raw = b"".join([pat_q.tobytes(), W1_q.tobytes(), b1_q.tobytes(), w2b2_q.tobytes()])
    scales = [s_pat, s_w1, s_b1, s_w2]
    return dq, raw, scales

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--init-data", default="data/init.bin")
    ap.add_argument("--extra-data", default="")  # comma separated, appended to train
    ap.add_argument("--out", required=True)       # prefix
    ap.add_argument("--teacher-params", default="../../tiny-engine-method/othello/params.bin")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr-pat", type=float, default=0.002)
    ap.add_argument("--lr-mlp", type=float, default=0.003)
    ap.add_argument("--wd-pat", type=float, default=0.0002)
    ap.add_argument("--wd-mlp", type=float, default=0.0002)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--weak", action="store_true")
    ap.add_argument("--val-n", type=int, default=2000)
    args = ap.parse_args()
    t0 = time.time()
    init_ds = load_dataset(args.init_data)
    rng = np.random.default_rng(42)
    perm = rng.permutation(init_ds["n"])
    val_idx, train_idx = perm[:args.val_n], perm[args.val_n:]
    def subset(ds, idx):
        out = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[0] == ds["n"] else v)
               for k, v in ds.items()}
        out["n"] = len(idx)
        return out
    train_ds = subset(init_ds, train_idx)
    val_ds = subset(init_ds, val_idx)
    extra_files = [p for p in args.extra_data.split(",") if p]
    extra_n = 0
    if extra_files:
        extras = [load_dataset(p) for p in extra_files]
        extra_n = sum(d["n"] for d in extras)
        train_ds = concat_datasets([train_ds] + extras)
    print(f"train positions {train_ds['n']} (init train {len(train_idx)} + extra {extra_n}) "
          f"val {val_ds['n']}", flush=True)
    params, metrics = train(args.config, train_ds, val_ds, args)
    # float export
    export_student(args.out + "_float.bin", args.config, params)
    # int8 export (dequantized values in C format, raw int8 saved separately)
    dq, raw, scales = quantize_params(params)
    export_student(args.out + "_int8.bin", args.config, dq)
    with open(args.out + "_int8.raw", "wb") as f:
        f.write(raw)
    # val agreement after quantization
    cfg = CONFIGS[args.config]
    idx_va, sign_va = prepare_pattern_index(val_ds, cfg)
    if args.weak:
        keep = [2,4,7,25]
        mask_feat = np.zeros(NF, dtype=np.float32); mask_feat[keep] = 1.0
        val_ds = dict(val_ds)
        val_ds["X"] = (val_ds["X"].astype(np.float32) * mask_feat).astype(np.int8)
    agree_q, rmse_q = evaluate(dq, val_ds, idx_va, sign_va)
    meta = dict(config=args.config, out=args.out, weak=args.weak,
                train_positions=int(train_ds["n"]), extra_positions=int(extra_n),
                val_positions=int(val_ds["n"]), epochs=args.epochs,
                int8_raw_bytes=len(raw), scales=scales,
                val_agreement_int8=agree_q, val_rmse_int8_discs=rmse_q,
                train_sec=round(time.time()-t0,1), **metrics)
    assert len(raw) + 4 == metrics["param_bytes"], (len(raw), metrics["param_bytes"])
    with open(args.out + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta), flush=True)

if __name__ == "__main__":
    main()
