"""Flash-attention prefill (2-D grid) with the XCD-placement pass on one MI300A.

The kernel is a standard Triton flash-attention forward (no causal mask), grid = (query blocks, batch *
query heads), with grouped-query attention (G query heads per KV head). All query blocks of a head, and
the G heads of a group, read the same K and V. The pass linearizes the grid x-fastest (the measured
dispatch order) and decides the mapping; variants: off, force (chunks only), auto (the pass), reorder
(digit reordering forced). Configs: BLOCK_M x BLOCK_N x warps; all timed in R interleaved rounds.

Usage: python bench/eval_fa_prefill.py --out <dir>
"""
import argparse
import csv
import json
import math
import os
import random
import re
import statistics

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# name, B, HQ, HKV, S, D
SHAPES = [("mha_b4_s4k", 4, 32, 32, 4096, 128), ("gqa4_b4_s4k", 4, 32, 8, 4096, 128),
          ("gqa8_b2_s8k", 2, 64, 8, 8192, 128), ("mha_b16_s1k", 16, 16, 16, 1024, 128),
          ("gqa4_b1_s16k", 1, 32, 8, 16384, 128)]
# variant -> (xcd_placement, llvm_cl_opts); "+align" pins loops to 64-byte boundaries (align-loops=64)
VARIANTS = {"off": ("off", ""), "placebo": ("placebo", ""), "force": ("force", ""), "auto": ("auto", ""),
            "reorder": ("reorder", ""), "off+align": ("off", "align-loops=64"),
            "placebo+align": ("placebo", "align-loops=64"), "force+align": ("force", "align-loops=64")}
MODES = list(VARIANTS)
CFGS = [(128, 64, 4), (128, 64, 8), (64, 64, 4)]


@triton.jit
def fa_fwd(Q, K, V, O, sqb, sqh, sqm, skb, skh, skn, sob, soh, som, HQ, S, scale,
           G: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr):
    m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // HQ
    h = bh % HQ
    hk = h // G
    offs_m = m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqm + offs_d[None, :], mask=offs_m[:, None] < S,
                other=0.0)
    kb = K + b * skb + hk * skh
    vb = V + b * skb + hk * skh
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for start in range(0, S, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        k = tl.load(kb + offs_n[None, :] * skn + offs_d[:, None], mask=offs_n[None, :] < S, other=0.0)
        qk = tl.dot(q, k) * scale
        qk = tl.where(offs_n[None, :] < S, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        v = tl.load(vb + offs_n[:, None] * skn + offs_d[None, :], mask=offs_n[:, None] < S, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
    tl.store(O + b * sob + h * soh + offs_m[:, None] * som + offs_d[None, :], (acc / l_i[:, None]).to(tl.float16),
             mask=offs_m[:, None] < S)


def launch(q, k, v, o, bm, bn, warps, variant):
    mode, cl = VARIANTS[variant]
    B, HQ, S, D = q.shape
    G = HQ // k.shape[1]
    grid = (triton.cdiv(S, bm), B * HQ)
    return fa_fwd[grid](q, k, v, o, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                        o.stride(0), o.stride(1), o.stride(2), HQ, S, 1.0 / math.sqrt(D), G=G, BLOCK_M=bm,
                        BLOCK_N=bn, D=D, num_warps=warps, num_stages=1, xcd_placement=mode, llvm_cl_opts=cl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    rng = random.Random(0)
    rows = []
    for name, B, HQ, HKV, S, D in SHAPES:
        q = torch.randn(B, HQ, S, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.float16)
        G = HQ // HKV
        ref = F.scaled_dot_product_attention(q, k.repeat_interleave(G, 1), v.repeat_interleave(G, 1))
        o = torch.empty_like(q)
        recs, fns = [], []
        for mode in MODES:
            for bm, bn, w in CFGS:
                rec = {"workload": name, "G": G, "variant": mode, "block_m": bm, "block_n": bn, "warps": w,
                       "error": ""}
                try:
                    h = launch(q, k, v, o, bm, bn, w, mode)
                    torch.cuda.synchronize()
                    rec["ok"] = bool(torch.allclose(o, ref, atol=2e-2, rtol=2e-2))
                    mm = re.search(r'amdgpu\.xcd_placement = "([^"]*)"', h.asm["ttgir"])
                    rec["decision"] = mm.group(1) if mm else ""
                    fns.append(lambda a=bm, b_=bn, c=w, m=mode: launch(q, k, v, o, a, b_, c, m))
                    recs.append(rec)
                except Exception as e:
                    rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:100]}")
                    rows.append(rec)
        samples = {i: [] for i in range(len(fns))}
        for _ in range(args.rounds):
            order = list(range(len(fns)))
            rng.shuffle(order)
            for i in order:
                samples[i].append(triton.testing.do_bench(fns[i], warmup=10, rep=40, return_mode="median"))
        for i, rec in enumerate(recs):
            rec.update(ms=statistics.median(samples[i]), ms_min=min(samples[i]), ms_max=max(samples[i]))
            rows.append(rec)
            print(json.dumps(rec), flush=True)
    keys = []
    for r in rows:
        keys += [k_ for k_ in r if k_ not in keys]
    with open(os.path.join(args.out, "eval_fa.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lines = ["workload\tG\t" + "\t".join(MODES) + "\tdecision(auto)"]
    for name, B, HQ, HKV, S, D in SHAPES:
        best = {}
        for r in rows:
            if r["workload"] == name and r.get("ok") and "ms" in r:
                if r["variant"] not in best or r["ms"] < best[r["variant"]]["ms"]:
                    best[r["variant"]] = r
        if "off" not in best:
            continue
        base = best["off"]["ms"]
        cells = [f"{best[m]['ms']:.3f}({base / best[m]['ms']:.2f}x)" if m in best else "-" for m in MODES]
        lines.append(f"{name}\t{HQ // HKV}\t" + "\t".join(cells) + f"\t{best.get('auto', {}).get('decision', '')}")
    bad = [r for r in rows if not r.get("ok")]
    lines.append(f"incorrect or failed configs: {len(bad)}")
    open(os.path.join(args.out, "summary_fa.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
