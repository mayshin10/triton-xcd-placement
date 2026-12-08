"""Exploration: which reuse-driven placement / caching choices help, across more workloads.

Knobs (all decided per kernel at compile time in a real pass; swept here):
  remap  : 0 = hardware order, 1 = XCD-contiguous logical pids (see exp_xcd_remap.py)
  group  : GROUP_SIZE_M swizzle; large groups give each XCD a 2-D block of C
  stream : streaming load hint (cache_modifier=".cg" -> sc0|nt on CDNA3) on operand A, B or none,
           meant for the operand with little cross-workgroup reuse so it does not evict the other
Baseline = best GROUP_SIZE_M with remap=0, stream=none, per tile. All configs of a workload (and
torch.matmul) are timed in R interleaved rounds, shuffled each round; ms = median over rounds,
ms_min/ms_max show the spread.

Usage: python bench/exp_explore.py --out <dir> --part {0,1}
"""
import argparse
import csv
import json
import os
import random
import statistics
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(__file__))
from hwinfo import device_info  # noqa: E402

# name, M, N, K
WORKLOADS = [
    [("small_n", 32768, 256, 4096), ("gqa_kv_proj", 32768, 1024, 4096), ("square8k", 8192, 8192, 8192),
     ("square4k", 4096, 4096, 4096)],
    [("wide_mn", 16384, 16384, 4096), ("decode_ffn", 256, 28672, 8192), ("wide_n", 4096, 57344, 4096),
     ("tall_m", 65536, 2048, 2048)],
]
TILES = [(128, 128, 64, 8), (256, 256, 64, 8)]
GROUPS = [1, 4, 8, 16, 64]
STREAM = {"none": 0, "A": 1, "B": 2}


@triton.jit
def kern(a_ptr, b_ptr, c_ptr, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
         REMAP: tl.constexpr, NUM_XCDS: tl.constexpr, STREAM: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    if REMAP:
        num_pids = num_pid_m * num_pid_n
        per_xcd = tl.cdiv(num_pids, NUM_XCDS)
        tall = num_pids % NUM_XCDS
        tall = tl.where(tall == 0, NUM_XCDS, tall)
        xcd = pid % NUM_XCDS
        local = pid // NUM_XCDS
        pid = tl.where(xcd < tall, xcd * per_xcd + local, tall * per_xcd + (xcd - tall) * (per_xcd - 1) + local)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if STREAM == 1:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0, cache_modifier=".cg")
        else:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        if STREAM == 2:
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0, cache_modifier=".cg")
        else:
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))


def launch(a, b, c, tile, group, remap, stream, nx):
    bm, bn, bk, warps = tile
    M, K = a.shape
    N = b.shape[1]
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn), )
    return kern[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                      BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=group, REMAP=remap, NUM_XCDS=nx,
                      STREAM=STREAM[stream], num_warps=warps, num_stages=2, matrix_instr_nonkdim=16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    nx = int(device_info()["num_xcd"])
    rows, checked_nt = [], False
    torch.manual_seed(0)
    rng = random.Random(0)
    for name, M, N, K in WORKLOADS[args.part]:
        a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.1
        ref = torch.matmul(a, b)
        c = torch.empty((M, N), device="cuda", dtype=torch.float16)
        flops = 2.0 * M * N * K
        # configs; "torch" is timed in the same rounds as a reference
        cfgs = [(tile, group, 0, "none") for tile in TILES for group in GROUPS]
        cfgs += [(tile, group, 1, st) for tile in TILES for group in GROUPS for st in STREAM]
        recs, fns = [], []
        for tile, group, remap, stream in cfgs:
            rec = {"workload": name, "tile": f"{tile[0]}x{tile[1]}x{tile[2]}", "group": group, "remap": remap,
                   "stream": stream, "tag": "", "error": ""}
            try:  # compile + correctness once, before any timing
                k = launch(a, b, c, tile, group, remap, stream, nx)
                torch.cuda.synchronize()
                rec["ok"] = bool(torch.allclose(c, ref, atol=1e-2, rtol=1e-2))
                if stream != "none" and not checked_nt:  # the hint must reach the ISA
                    rec["nt_in_isa"] = any(" nt" in l and "load" in l for l in k.asm["amdgcn"].splitlines())
                    checked_nt = True
                fns.append((rec, lambda t=tile, g=group, r=remap, s=stream: launch(a, b, c, t, g, r, s, nx)))
            except Exception as e:  # e.g. out of LDS / registers
                rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:80]}")
            recs.append(rec)
        torch_rec = {"workload": name, "tile": "torch", "group": "", "remap": "", "stream": "", "tag": "torch",
                     "ok": True, "error": ""}
        fns.append((torch_rec, lambda: torch.matmul(a, b)))
        recs.append(torch_rec)
        # interleaved rounds in shuffled order: slow drift and node noise hit every config alike
        samples = {id(r): [] for r, _ in fns}
        for _ in range(args.rounds):
            order = fns[:]
            rng.shuffle(order)
            for rec, fn in order:
                samples[id(rec)].append(triton.testing.do_bench(fn, warmup=10, rep=40, return_mode="median"))
        for rec in recs:
            ms = samples.get(id(rec), [])
            if ms:
                rec.update(ms=statistics.median(ms), ms_min=min(ms), ms_max=max(ms),
                           tflops=flops / statistics.median(ms) / 1e9)
            else:
                rec.update(ms=float("nan"), ms_min=float("nan"), ms_max=float("nan"))
            rec["torch_ms"] = statistics.median(samples[id(torch_rec)])
            rows.append(rec)
            print(json.dumps(rec), flush=True)

    keys = ["workload", "tile", "group", "remap", "stream", "tag", "ok", "ms", "ms_min", "ms_max", "tflops",
            "torch_ms", "nt_in_isa", "error"]
    with open(os.path.join(args.out, f"explore_part{args.part}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
