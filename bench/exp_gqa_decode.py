"""GQA decode attention: does placing the query heads that share K/V on one XCD pay off?

One query token per sequence; K and V are [B, HKV, S, D]; each group of G = HQ / HKV query heads
reads the same K/V. Split-KV (flash-decoding): stage 1 handles one S chunk, stage 2 merges chunks.

Variants (stage 1):
  head/vllm  : one program per (b, hq, split), grid order b fastest (as in vLLM's Triton decode kernel);
               the G sharers are B pids apart -> different XCDs
  head/inner : same, with the G sharers on consecutive pids -> also different XCDs (pid % 6), concurrent
  head/xcd   : head/inner order after the XCD-contiguous remap -> the G sharers run on one XCD
  packed     : one program per (b, hkv, split) computes all G heads (reuse inside the program)
Each variant is tuned over split count, BLOCK_N and num_warps; all configs and torch SDPA are timed in
interleaved, shuffled rounds (median). Effective bandwidth = K/V bytes / time. With --profile, the best
config of each variant (best.json) is run 1+2 times per shape for rocprofv3, in profile_order.json order.

Usage: python bench/exp_gqa_decode.py --out <dir> [--profile]
"""
import argparse
import csv
import json
import math
import os
import random
import statistics
import sys

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(__file__))
from hwinfo import device_info  # noqa: E402

# name, B, HQ, HKV, S, D
SHAPES = [
    ("g4_b16_s4k", 16, 32, 8, 4096, 128),
    ("g8_b16_s4k", 16, 64, 8, 4096, 128),
    ("g6_b16_s4k", 16, 48, 8, 4096, 128),
    ("g7_b32_s4k", 32, 28, 4, 4096, 128),
    ("g4_b64_s2k", 64, 32, 8, 2048, 128),
    ("g4_b4_s16k", 4, 32, 8, 16384, 128),
]
SPLITS = [8, 32]
BLOCK_NS = [32, 64, 128]
WARPS = [4, 8]
ORDERS = {"vllm": 0, "inner": 1, "xcd": 2}
TIMED_ORDERS = ["vllm", "xcd"]  # "inner" was always slower than "vllm" in the first run


@triton.jit
def _remap(pid, n, NX: tl.constexpr):
    per = tl.cdiv(n, NX)
    tall = n % NX
    tall = tl.where(tall == 0, NX, tall)
    x = pid % NX
    loc = pid // NX
    return tl.where(x < tall, x * per + loc, tall * per + (x - tall) * (per - 1) + loc)


@triton.jit
def head_kernel(Q, K, V, O, L, S, B, HQ, HKV, NSPLIT, scale, sqb, sqh, skb, skh, sks, sob, soh, sos,
                G: tl.constexpr, ORDER: tl.constexpr, NX: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    if ORDER == 0:
        b = pid % B
        r = pid // B
        hq = r % HQ
        s = r // HQ
    else:
        if ORDER == 2:
            pid = _remap(pid, B * HQ * NSPLIT, NX)
        g = pid % G
        r = pid // G
        hkv0 = r % HKV
        r = r // HKV
        s = r % NSPLIT
        b = r // NSPLIT
        hq = hkv0 * G + g
    hkv = hq // G
    chunk = tl.cdiv(S, NSPLIT)
    start = s * chunk
    end = tl.minimum(start + chunk, S)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + b * sqb + hq * sqh + offs_d).to(tl.float32)
    kbase = b * skb + hkv * skh
    m = tl.max(tl.full([BLOCK_N], float("-inf"), tl.float32), 0)
    l = tl.sum(tl.zeros([BLOCK_N], tl.float32), 0)
    acc = tl.zeros([D], tl.float32)
    for n in range(start, end, BLOCK_N):
        offs_n = n + tl.arange(0, BLOCK_N)
        msk = offs_n < end
        ptr = kbase + offs_n[:, None] * sks + offs_d[None, :]
        kk = tl.load(K + ptr, mask=msk[:, None], other=0.0).to(tl.float32)
        qk = tl.sum(kk * q[None, :], 1) * scale
        qk = tl.where(msk, qk, float("-inf"))
        mn = tl.maximum(m, tl.max(qk, 0))
        p = tl.exp(qk - mn)
        al = tl.exp(m - mn)
        vv = tl.load(V + ptr, mask=msk[:, None], other=0.0).to(tl.float32)
        acc = acc * al + tl.sum(p[:, None] * vv, 0)
        l = l * al + tl.sum(p, 0)
        m = mn
    tl.store(O + b * sob + hq * soh + s * sos + offs_d, acc / l)
    tl.store(L + (b * HQ + hq) * NSPLIT + s, m + tl.log(l))


@triton.jit
def packed_kernel(Q, K, V, O, L, S, B, HQ, HKV, NSPLIT, scale, sqb, sqh, skb, skh, sks, sob, soh, sos,
                  G: tl.constexpr, BLOCK_H: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    b = pid % B
    r = pid // B
    hkv = r % HKV
    s = r // HKV
    chunk = tl.cdiv(S, NSPLIT)
    start = s * chunk
    end = tl.minimum(start + chunk, S)
    offs_d = tl.arange(0, D)
    offs_h = tl.arange(0, BLOCK_H)
    hm = offs_h < G
    hq = hkv * G + offs_h
    q = tl.load(Q + b * sqb + hq[:, None] * sqh + offs_d[None, :], mask=hm[:, None], other=0.0)
    kbase = b * skb + hkv * skh
    m = tl.full([BLOCK_H], float("-inf"), tl.float32)
    l = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, D], tl.float32)
    for n in range(start, end, BLOCK_N):
        offs_n = n + tl.arange(0, BLOCK_N)
        msk = offs_n < end
        ptr = kbase + offs_n[:, None] * sks + offs_d[None, :]
        kk = tl.load(K + ptr, mask=msk[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(kk)) * scale
        qk = tl.where(msk[None, :], qk, float("-inf"))
        mn = tl.maximum(m, tl.max(qk, 1))
        p = tl.exp(qk - mn[:, None])
        al = tl.exp(m - mn)
        vv = tl.load(V + ptr, mask=msk[:, None], other=0.0)
        acc = acc * al[:, None] + tl.dot(p.to(tl.float16), vv)
        l = l * al + tl.sum(p, 1)
        m = mn
    tl.store(O + b * sob + hq[:, None] * soh + s * sos + offs_d[None, :], acc / l[:, None], mask=hm[:, None])
    tl.store(L + (b * HQ + hq) * NSPLIT + s, m + tl.log(l), mask=hm)


@triton.jit
def reduce_kernel(O, L, Out, HQ, sob, soh, sos, NSPLIT: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // HQ
    hq = pid % HQ
    offs_s = tl.arange(0, NSPLIT)
    offs_d = tl.arange(0, D)
    lse = tl.load(L + pid * NSPLIT + offs_s)
    o = tl.load(O + b * sob + hq * soh + offs_s[:, None] * sos + offs_d[None, :])
    w = tl.exp(lse - tl.max(lse, 0))
    out = tl.sum(w[:, None] * o, 0) / tl.sum(w, 0)
    tl.store(Out + pid * D + offs_d, out.to(tl.float16))


def decode(q, k, v, out, variant, order, nsplit, nx, block_n=64, warps=4):
    B, HQ, D = q.shape
    HKV, S = k.shape[1], k.shape[2]
    G = HQ // HKV
    op = torch.empty((B, HQ, nsplit, D), device=q.device, dtype=torch.float32)
    lp = torch.empty((B, HQ, nsplit), device=q.device, dtype=torch.float32)
    scale = 1.0 / math.sqrt(D)
    common = (q, k, v, op, lp, S, B, HQ, HKV, nsplit, scale, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
              k.stride(2), op.stride(0), op.stride(1), op.stride(2))
    if variant == "head":
        head_kernel[(B * HQ * nsplit, )](*common, G=G, ORDER=ORDERS[order], NX=nx, D=D, BLOCK_N=block_n,
                                         num_warps=warps)
    else:
        packed_kernel[(B * HKV * nsplit, )](*common, G=G, BLOCK_H=max(16, triton.next_power_of_2(G)), D=D,
                                            BLOCK_N=block_n, num_warps=warps)
    reduce_kernel[(B * HQ, )](op, lp, out, HQ, op.stride(0), op.stride(1), op.stride(2), NSPLIT=nsplit, D=D,
                              num_warps=4)


def reference(q, k, v):
    B, HQ, D = q.shape
    G = HQ // k.shape[1]
    out = torch.empty_like(q)
    for b in range(B):
        kf = k[b].float().repeat_interleave(G, 0)
        vf = v[b].float().repeat_interleave(G, 0)
        p = torch.softmax(torch.einsum("hd,hsd->hs", q[b].float(), kf) / math.sqrt(D), -1)
        out[b] = torch.einsum("hs,hsd->hd", p, vf).half()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--profile", action="store_true",
                    help="run the best config of each variant (from best.json) 1+2 times for rocprofv3")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    nx = int(device_info()["num_xcd"])
    rng = random.Random(0)
    torch.manual_seed(0)
    if args.profile:
        best_cfg = json.load(open(os.path.join(args.out, "best.json")))
        order_log = []
        for name, B, HQ, HKV, S, D in SHAPES:
            q = torch.randn((B, HQ, D), device="cuda", dtype=torch.float16)
            k = torch.randn((B, HKV, S, D), device="cuda", dtype=torch.float16)
            v = torch.randn((B, HKV, S, D), device="cuda", dtype=torch.float16)
            out = torch.empty_like(q)
            for c in best_cfg[name]:
                for _ in range(3):  # compile/warm-up + 2 profiled
                    decode(q, k, v, out, c["variant"], c["order"], c["splits"], nx, c["block_n"], c["warps"])
                    torch.cuda.synchronize()
                order_log.append(dict(c, shape=name, dispatches=3))
            del q, k, v
        json.dump(order_log, open(os.path.join(args.out, "profile_order.json"), "w"), indent=1)
        return
    rows, lines, best_cfg = [], [], {}
    for name, B, HQ, HKV, S, D in SHAPES:
        q = torch.randn((B, HQ, D), device="cuda", dtype=torch.float16)
        k = torch.randn((B, HKV, S, D), device="cuda", dtype=torch.float16)
        v = torch.randn((B, HKV, S, D), device="cuda", dtype=torch.float16)
        ref = reference(q, k, v)
        kv_bytes = 2 * k.numel() * k.element_size()
        cfgs = [("head", o, ns, bn, w) for o in TIMED_ORDERS for ns in SPLITS for bn in BLOCK_NS for w in WARPS]
        cfgs += [("packed", "-", ns, bn, w) for ns in SPLITS for bn in BLOCK_NS for w in WARPS]
        fns, recs = [], []
        for var, order, ns, bn, w in cfgs:
            out = torch.empty_like(q)
            rec = {"shape": name, "G": HQ // HKV, "variant": var, "order": order, "splits": ns, "block_n": bn,
                   "warps": w, "error": ""}
            try:
                decode(q, k, v, out, var, order, ns, nx, bn, w)
                torch.cuda.synchronize()
                rec["ok"] = bool(torch.allclose(out, ref, atol=1e-2, rtol=1e-2))
                fns.append((rec, lambda o=out, a=var, b=order, c=ns, d=bn, e=w: decode(q, k, v, o, a, b, c, nx, d, e)))
            except Exception as e:
                rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:120]}")
            recs.append(rec)
        trec = {"shape": name, "G": HQ // HKV, "variant": "torch_sdpa", "order": "-", "splits": "", "error": ""}
        try:
            tq = q.unsqueeze(2)
            t_out = F.scaled_dot_product_attention(tq, k, v, enable_gqa=True).squeeze(2)
            trec["ok"] = bool(torch.allclose(t_out, ref, atol=1e-2, rtol=1e-2))
            fns.append((trec, lambda: F.scaled_dot_product_attention(tq, k, v, enable_gqa=True)))
        except Exception as e:
            trec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:120]}")
        recs.append(trec)
        samples = {id(r): [] for r, _ in fns}
        for _ in range(args.rounds):
            order_ = fns[:]
            rng.shuffle(order_)
            for rec, fn in order_:
                samples[id(rec)].append(triton.testing.do_bench(fn, warmup=10, rep=40, return_mode="median"))
        for rec in recs:
            ms = samples.get(id(rec), [])
            med = statistics.median(ms) if ms else float("nan")
            rec.update(ms=med, ms_min=min(ms) if ms else float("nan"), ms_max=max(ms) if ms else float("nan"),
                       tbps=kv_bytes / med / 1e9 if ms else float("nan"), kv_mb=kv_bytes / 2**20)
            rows.append(rec)
            print(json.dumps(rec), flush=True)

        def best(pred):
            rs = [r for r in recs if pred(r) and r.get("ok") and not math.isnan(r["ms"])]
            return min(rs, key=lambda r: r["ms"]) if rs else None

        bv = best(lambda r: r["variant"] == "head" and r["order"] == "vllm")
        bx = best(lambda r: r["variant"] == "head" and r["order"] == "xcd")
        bp = best(lambda r: r["variant"] == "packed")
        best_cfg[name] = [{k_: r[k_] for k_ in ("variant", "order", "splits", "block_n", "warps")}
                          for r in (bv, bx, bp) if r]
        f = lambda r: f"{r['ms']:.3f}/s{r['splits']}n{r['block_n']}w{r['warps']}/{r['tbps']:.2f}" if r else "n/a"  # noqa: E731
        t = f"{trec['ms']:.3f}/{trec['tbps']:.2f}" if trec.get("ok") else "n/a"
        lines.append("\t".join([name, str(HQ // HKV), f"{kv_bytes / 2**20:.0f}", t, f(bv), f(bx), f(bp),
                                f"{bv['ms'] / bx['ms']:.3f}", f"{bp['ms'] / bx['ms']:.3f}"]))
        del q, k, v, ref
    hdr = "shape\tG\tKV_MB\ttorch(ms/TBps)\thead_vllm\thead_xcd\tpacked\txcd_vs_vllm\txcd_vs_packed"
    text = "\n".join([hdr] + lines)
    print(text)
    open(os.path.join(args.out, "summary.txt"), "w").write(text + "\n")
    json.dump(best_cfg, open(os.path.join(args.out, "best.json"), "w"), indent=1)
    keys = ["shape", "G", "variant", "order", "splits", "block_n", "warps", "ok", "ms", "ms_min", "ms_max", "tbps",
            "kv_mb", "error"]
    with open(os.path.join(args.out, "gqa_decode.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
