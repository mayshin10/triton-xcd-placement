"""Evaluation of the XCD-placement pass on one MI300A: stock vs. pass vs. hand-written placement.

GEMM (the 8 workloads of exp_explore, same kernel source for every variant, tuned over tile x group):
  stock : REMAP=0, xcd_placement=off           (hardware order)
  pass  : REMAP=0, xcd_placement=auto          (the pass decides and rewrites)
  hand  : REMAP=1, NUM_XCDS=<device>, pass off (hand-written XCD-contiguous remap)
  hand8 : REMAP=1, NUM_XCDS=8, pass off        (the triton_kernels assumption of 8 XCDs)
  reorder: REMAP=0, xcd_placement=reorder      (the alternative the pass rejects: digit reordering forced)
  placebo: REMAP=0, xcd_placement=placebo      (the pass's code, identity mapping: effect of the code alone)
GQA decode (the 6 shapes of exp_gqa_decode, tuned over splits x BLOCK_N):
  head kernel in vLLM order and in head-inner order, each with xcd_placement off / force (chunking only) /
  auto (the pass's choice), the hand-written placement (ORDER=2), and the head-packed kernel.
All configs of a workload are timed in R interleaved, shuffled rounds (median); outputs are checked
against PyTorch once before timing.

Usage: python bench/eval_xcd_placement.py --out <dir> --part {gemm0,gemm1,decode}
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
import triton

sys.path.insert(0, os.path.dirname(__file__))
from hwinfo import device_info  # noqa: E402
from exp_explore import WORKLOADS, kern  # noqa: E402
from exp_gqa_decode import SHAPES, ORDERS, head_kernel, packed_kernel, reduce_kernel, reference  # noqa: E402

TILES = [(128, 128, 64, 8), (256, 256, 64, 8)]
GROUPS = [1, 4, 8, 16]
GEMM_VARIANTS = {"stock": (0, None, "off"), "pass": (0, None, "auto"), "hand": (1, None, "off"),
                 "hand8": (1, 8, "off"), "reorder": (0, None, "reorder"), "placebo": (0, None, "placebo")}
DEC_VARIANTS = [("head", "vllm", "off"), ("head", "vllm", "placebo"), ("head", "vllm", "force"), ("head", "vllm", "auto"),
                ("head", "inner", "off"), ("head", "inner", "force"), ("head", "inner", "auto"),
                ("head", "xcd", "off"), ("packed", "-", "off")]
DEC_CFGS = [(8, 64), (8, 128), (32, 64), (32, 128)]  # splits, BLOCK_N


def gemm_launch(a, b, c, tile, group, remap, nx, mode):
    bm, bn, bk, warps = tile
    M, K = a.shape
    N = b.shape[1]
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn), )
    return kern[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                      BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=group, REMAP=remap, NUM_XCDS=nx, STREAM=0,
                      num_warps=warps, num_stages=2, matrix_instr_nonkdim=16, xcd_placement=mode)


def dec_launch(q, k, v, out, kind, order, mode, nsplit, block_n, nx):
    B, HQ, D = q.shape
    HKV, S = k.shape[1], k.shape[2]
    G = HQ // HKV
    op = torch.empty((B, HQ, nsplit, D), device=q.device, dtype=torch.float32)
    lp = torch.empty((B, HQ, nsplit), device=q.device, dtype=torch.float32)
    common = (q, k, v, op, lp, S, B, HQ, HKV, nsplit, 1.0 / math.sqrt(D), q.stride(0), q.stride(1), k.stride(0),
              k.stride(1), k.stride(2), op.stride(0), op.stride(1), op.stride(2))
    if kind == "head":
        h = head_kernel[(B * HQ * nsplit, )](*common, G=G, ORDER=ORDERS[order], NX=nx, D=D, BLOCK_N=block_n,
                                             num_warps=4, xcd_placement=mode)
    else:
        h = packed_kernel[(B * HKV * nsplit, )](*common, G=G, BLOCK_H=max(16, triton.next_power_of_2(G)), D=D,
                                                BLOCK_N=block_n, num_warps=4)
    reduce_kernel[(B * HQ, )](op, lp, out, HQ, op.stride(0), op.stride(1), op.stride(2), NSPLIT=nsplit, D=D,
                              num_warps=4)
    return h


def decision(h):
    import re
    m = re.search(r'amdgpu\.xcd_placement = "([^"]*)"', h.asm["ttgir"])
    return m.group(1) if m else "-"


def time_rounds(fns, rounds, rng):
    samples = {i: [] for i in range(len(fns))}
    for _ in range(rounds):
        order = list(range(len(fns)))
        rng.shuffle(order)
        for i in order:
            samples[i].append(triton.testing.do_bench(fns[i], warmup=10, rep=40, return_mode="median"))
    return samples


def run_gemm(part, args, nx, rng):
    rows = []
    for name, M, N, K in WORKLOADS[part]:
        a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.1
        ref = torch.matmul(a, b)
        c = torch.empty((M, N), device="cuda", dtype=torch.float16)
        recs, fns = [], []
        for var, (remap, nx_over, mode) in GEMM_VARIANTS.items():
            for tile in TILES:
                for group in GROUPS:
                    rec = {"workload": name, "variant": var, "tile": f"{tile[0]}x{tile[1]}", "group": group,
                           "error": ""}
                    try:
                        h = gemm_launch(a, b, c, tile, group, remap, nx_over or nx, mode)
                        torch.cuda.synchronize()
                        rec["ok"] = bool(torch.allclose(c, ref, atol=1e-2, rtol=1e-2))
                        rec["decision"] = decision(h) if var == "pass" else ""
                        fns.append(lambda t=tile, g=group, r=remap, x=nx_over or nx, m=mode:
                                   gemm_launch(a, b, c, t, g, r, x, m))
                        recs.append(rec)
                    except Exception as e:
                        rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:80]}")
                        rows.append(rec)
        samples = time_rounds(fns, args.rounds, rng)
        for i, rec in enumerate(recs):
            ms = samples[i]
            rec.update(ms=statistics.median(ms), ms_min=min(ms), ms_max=max(ms))
            rows.append(rec)
            print(json.dumps(rec), flush=True)
    return rows


def run_decode(args, nx, rng):
    rows = []
    for name, B, HQ, HKV, S, D in SHAPES:
        q = torch.randn(B, HQ, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.float16)
        ref = reference(q, k, v)
        out = torch.empty_like(q)
        recs, fns = [], []
        for kind, order, mode in DEC_VARIANTS:
            for nsplit, bn in DEC_CFGS:
                rec = {"workload": name, "G": HQ // HKV, "variant": f"{kind}/{order}/{mode}", "splits": nsplit,
                       "block_n": bn, "error": ""}
                try:
                    h = dec_launch(q, k, v, out, kind, order, mode, nsplit, bn, nx)
                    torch.cuda.synchronize()
                    rec["ok"] = bool(torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2))
                    rec["decision"] = decision(h) if mode != "off" else ""
                    fns.append(lambda kd=kind, o=order, m=mode, s=nsplit, n=bn:
                               dec_launch(q, k, v, out, kd, o, m, s, n, nx))
                    recs.append(rec)
                except Exception as e:
                    rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:80]}")
                    rows.append(rec)
        samples = time_rounds(fns, args.rounds, rng)
        for i, rec in enumerate(recs):
            ms = samples[i]
            rec.update(ms=statistics.median(ms), ms_min=min(ms), ms_max=max(ms))
            rows.append(rec)
            print(json.dumps(rec), flush=True)
    return rows


def summarize(rows, key, base_variants):
    """Best ms per (workload, variant) and ratios against the best base variant."""
    best = {}
    for r in rows:
        if r.get("ok") and r.get("ms") is not None:
            kk = (r["workload"], r[key])
            if kk not in best or r["ms"] < best[kk]["ms"]:
                best[kk] = r
    lines, workloads = [], sorted({w for w, _ in best})
    variants = sorted({v for _, v in best})
    lines.append("workload\t" + "\t".join(variants) + "\tbest_base")
    for w in workloads:
        base = min(best[(w, v)]["ms"] for v in base_variants if (w, v) in best)
        cells = [f"{best[(w, v)]['ms']:.3f}({base / best[(w, v)]['ms']:.2f}x)" if (w, v) in best else "-"
                 for v in variants]
        lines.append(f"{w}\t" + "\t".join(cells) + f"\t{base:.3f}")
    gm = []
    for v in variants:
        rs = [min(best[(w, b)]["ms"] for b in base_variants if (w, b) in best) / best[(w, v)]["ms"]
              for w in workloads if (w, v) in best]
        gm.append(f"{v}={math.exp(sum(map(math.log, rs)) / len(rs)):.3f}" if rs else f"{v}=-")
    lines.append("geomean speedup vs best base: " + " ".join(gm))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", required=True, choices=["gemm0", "gemm1", "decode"])
    ap.add_argument("--rounds", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    nx = int(device_info()["num_xcd"])
    torch.manual_seed(0)
    rng = random.Random(0)
    if args.part.startswith("gemm"):
        rows = run_gemm(int(args.part[-1]), args, nx, rng)
        summary = summarize(rows, "variant", ["stock"])
    else:
        rows = run_decode(args, nx, rng)
        summary = summarize(rows, "variant", ["head/vllm/off", "head/inner/off"])
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(args.out, f"eval_{args.part}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if not r.get("ok")]
    summary += f"\nincorrect or failed configs: {len(bad)}"
    open(os.path.join(args.out, f"summary_{args.part}.txt"), "w").write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
