"""Demo: live speed measurement of the XCD-placement pass on one MI300A (about 1-2 min of GPU time).

A few workloads from the evaluation, one fixed launch config each (the best config of the recorded eval
runs), so every variant runs the same tile/split sizes and only the program placement differs:
  off     : pass off (hardware order: workgroup h on XCD h mod X)
  placebo : the pass's code, identity mapping selected at run time (cost of the code alone)
  pass    : the pass decides and rewrites (unmodified kernel source)
  hand    : hand-written XCD-contiguous renumbering with the device's XCD count
  hand8   : hand-written renumbering with 8 XCDs hard-coded (GEMM only; the triton_kernels assumption)
Outputs are checked against PyTorch first; timings are medians of interleaved, shuffled rounds.

Usage (inside the container, on the GPU node): python demo/bench_demo.py [--rounds 5] [--only gemm|decode]
"""
import argparse
import os
import random
import statistics
import sys

import torch
import triton

if "/compiler/triton/" not in triton.__file__:
    sys.exit(f"stock Triton loaded ({triton.__file__}), it has no xcd_placement option: "
             "run `source scripts/env.sh` inside the container first")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
from hwinfo import device_info  # noqa: E402
from exp_gqa_decode import SHAPES, reference  # noqa: E402
from eval_xcd_placement import dec_launch, decision, gemm_launch, time_rounds  # noqa: E402

# (name, M, N, K, tile, group): recorded eval speedups pass/stock 1.13x (decode_ffn), 1.05x (small_n)
GEMMS = [("decode_ffn", 256, 28672, 8192, (128, 128, 64, 8), 4),
         ("small_n", 32768, 256, 4096, (128, 128, 64, 8), 8)]
GEMM_VARIANTS = [("off", 0, None, "off"), ("placebo", 0, None, "placebo"), ("pass", 0, None, "auto"),
                 ("hand", 1, None, "off"), ("hand8", 1, 8, "off")]
# (shape, splits, BLOCK_N), vLLM head order: recorded eval speedups pass/off 1.43x (G=4), 1.06x (G=7)
DECODES = [("g4_b16_s4k", 8, 128), ("g7_b32_s4k", 8, 128)]
DEC_VARIANTS = [("off", "vllm", "off"), ("placebo", "vllm", "placebo"), ("pass", "vllm", "auto"),
                ("hand", "xcd", "off")]


def report(title, names, samples, oks, decisions):
    base = statistics.median(samples[0])
    print(f"\n== {title} ==")
    print(f"  {'variant':8s} {'ms (median)':>11s} {'min-max':>15s} {'speedup':>8s}  ok")
    for i, n in enumerate(names):
        ms = samples[i]
        med = statistics.median(ms)
        print(f"  {n:8s} {med:11.4f} {min(ms):7.4f}-{max(ms):<7.4f} {base / med:7.2f}x  {'OK' if oks[i] else 'WRONG'}")
    if decisions:
        print(f"  pass decision: {decisions}")


def run_gemm(nx, rounds, rng):
    for name, M, N, K, tile, group in GEMMS:
        a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.1
        c = torch.empty((M, N), device="cuda", dtype=torch.float16)
        ref = torch.matmul(a, b)
        names, fns, oks, dec = [], [], [], ""
        for var, remap, nx_over, mode in GEMM_VARIANTS:
            x = nx_over or nx
            c.zero_()
            h = gemm_launch(a, b, c, tile, group, remap, x, mode)
            torch.cuda.synchronize()
            oks.append(bool(torch.allclose(c, ref, atol=1e-2, rtol=1e-2)))
            dec = decision(h) if var == "pass" else dec
            names.append(var)
            fns.append(lambda r=remap, x=x, m=mode: gemm_launch(a, b, c, tile, group, r, x, m))
        samples = time_rounds(fns, rounds, rng)
        report(f"GEMM {name} (M={M} N={N} K={K}, tile {tile[0]}x{tile[1]}, group {group})", names, samples, oks,
               dec)


def run_decode(nx, rounds, rng):
    shapes = {s[0]: s[1:] for s in SHAPES}
    for name, nsplit, bn in DECODES:
        B, HQ, HKV, S, D = shapes[name]
        q = torch.randn(B, HQ, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.float16)
        ref = reference(q, k, v)
        out = torch.empty_like(q)
        names, fns, oks, dec = [], [], [], ""
        for var, order, mode in DEC_VARIANTS:
            out.zero_()
            h = dec_launch(q, k, v, out, "head", order, mode, nsplit, bn, nx)
            torch.cuda.synchronize()
            oks.append(bool(torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)))
            dec = decision(h) if var == "pass" else dec
            names.append(var)
            fns.append(lambda o=order, m=mode: dec_launch(q, k, v, out, "head", o, m, nsplit, bn, nx))
        samples = time_rounds(fns, rounds, rng)
        report(f"GQA decode {name} (B={B} HQ={HQ} HKV={HKV} G={HQ // HKV} S={S}, splits {nsplit}, "
               f"BLOCK_N {bn})", names, samples, oks, dec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--only", choices=["gemm", "decode"])
    args = ap.parse_args()
    info = device_info()
    nx = int(info["num_xcd"])
    print(f"device: {info['name']} {info['gcn_arch']}  XCDs: {nx}  rounds: {args.rounds}")
    torch.manual_seed(0)
    rng = random.Random(0)
    if args.only != "decode":
        run_gemm(nx, args.rounds, rng)
    if args.only != "gemm":
        run_decode(nx, args.rounds, rng)


if __name__ == "__main__":
    main()
