"""Workload for L2 counter collection: the stock baseline GEMM, a few runs per shape, L2 flushed first.

Meant to run under rocprofv3 (jobs/05_l2_profile.sbatch), which records TCC counters per dispatch of
matmul_kernel; the flush kernels are filtered out by name. Shapes are told apart by grid size.

Usage: python bench/l2_run.py [--stages 2] [--runs 3]
"""
import argparse
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.dirname(__file__))
from gemm_baseline import SHAPES, launch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, default=2)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    # Larger than all L2s plus the 256 MB Infinity Cache, like do_bench's flush.
    flush = torch.empty(512 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    torch.manual_seed(0)
    for name, M, N, K, bm, bn, bk, warps in SHAPES:
        a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.1
        c = torch.empty((M, N), device="cuda", dtype=torch.float16)
        for _ in range(1 + args.runs):  # first one compiles; all are profiled, the analysis drops it
            flush.zero_()
            torch.cuda.synchronize()
            launch(a, b, c, bm, bn, bk, warps, args.stages)
            torch.cuda.synchronize()
        ok = torch.allclose(c, torch.matmul(a, b), atol=1e-2, rtol=1e-2)
        print(f"{name}: grid={triton.cdiv(M, bm) * triton.cdiv(N, bn)} correct={ok}", flush=True)


if __name__ == "__main__":
    main()
