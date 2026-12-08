"""Experiment 1: XCD-aware workgroup placement.

The hardware sends program_id p to XCD p % num_xcd (dispatch probe). With REMAP, the kernel first
maps the hardware pid to a logical pid so that each XCD gets one contiguous range of logical pids:
XCD x runs logical pids [x*P, (x+1)*P) in order. The usual GROUP_SIZE_M swizzle is then applied to
the logical pid, so workgroups that share a tile are on the same XCD and start close together in
time (similar K progress), which is what the L2 needs (results/l2_split).

Sweep: remap {0,1} x GROUP_SIZE_M {1,4,8,16}, stages=2, the four project shapes. Every config is
checked against torch.matmul and timed with do_bench (L2 flushed). With --profile, each config is
instead run 1+2 times for rocprofv3 L2 counters, in the order written to <out>/profile_order.json.

Usage: python bench/exp_xcd_remap.py --out <dir> [--profile]
"""
import argparse
import csv
import json
import os
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(__file__))
from gemm_baseline import SHAPES, bench  # noqa: E402
from hwinfo import device_info  # noqa: E402

GROUPS = [1, 4, 8, 16]
REMAPS = [0, 1]


@triton.jit
def matmul_remap_kernel(a_ptr, b_ptr, c_ptr, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm,
                        stride_cn, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                        GROUP_SIZE_M: tl.constexpr, REMAP: tl.constexpr, NUM_XCDS: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    if REMAP:
        # Hardware pid p runs on XCD p % NUM_XCDS. Give XCD x the logical range starting at x*P
        # (P = ceil(num_pids / NUM_XCDS)); when num_pids is not a multiple, the first `tall`
        # XCDs get P pids and the rest P - 1.
        num_pids = num_pid_m * num_pid_n
        per_xcd = tl.cdiv(num_pids, NUM_XCDS)
        tall = num_pids % NUM_XCDS
        tall = tl.where(tall == 0, NUM_XCDS, tall)
        xcd = pid % NUM_XCDS
        local = pid // NUM_XCDS
        pid = tl.where(xcd < tall, xcd * per_xcd + local,
                       tall * per_xcd + (xcd - tall) * (per_xcd - 1) + local)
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
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))


def launch(a, b, c, bm, bn, bk, warps, stages, group, remap, num_xcds):
    M, K = a.shape
    N = b.shape[1]
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn), )
    return matmul_remap_kernel[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                                     c.stride(0), c.stride(1), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                                     GROUP_SIZE_M=group, REMAP=remap, NUM_XCDS=num_xcds, num_warps=warps,
                                     num_stages=stages, matrix_instr_nonkdim=16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    num_xcds = int(device_info()["num_xcd"])
    flush = torch.empty(512 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    rows, order = [], []
    torch.manual_seed(0)
    for name, M, N, K, bm, bn, bk, warps in SHAPES:
        a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.1
        ref = torch.matmul(a, b)
        for remap in REMAPS:
            for group in GROUPS:
                c = torch.empty((M, N), device="cuda", dtype=torch.float16)
                fn = lambda: launch(a, b, c, bm, bn, bk, warps, 2, group, remap, num_xcds)  # noqa: E731
                if args.profile:
                    for _ in range(3):  # warm-up/compile + 2 profiled
                        flush.zero_()
                        torch.cuda.synchronize()
                        fn()
                        torch.cuda.synchronize()
                    order.append({"shape": name, "remap": remap, "group": group, "dispatches": 3})
                    continue
                fn()
                torch.cuda.synchronize()
                ok = torch.allclose(c, ref, atol=1e-2, rtol=1e-2)
                ms, sd, _ = bench(fn, args.repeats)
                rows.append({"shape": name, "remap": remap, "group": group, "ok": ok, "ms": ms, "ms_std": sd,
                             "tflops": 2.0 * M * N * K / ms / 1e9})
                print(json.dumps(rows[-1]), flush=True)
    if args.profile:
        json.dump(order, open(os.path.join(args.out, "profile_order.json"), "w"), indent=1)
        return
    with open(os.path.join(args.out, "remap.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Summary: per shape, the stock setting (remap 0, group 4) vs. the best of each remap setting.
    lines = ["shape\tstock_ms(g4)\tbest_noremap_ms(g)\tbest_remap_ms(g)\tspeedup_vs_stock\tall_correct"]
    for name, *_ in SHAPES:
        rs = [r for r in rows if r["shape"] == name]
        stock = next(r for r in rs if r["remap"] == 0 and r["group"] == 4)
        b0 = min((r for r in rs if r["remap"] == 0), key=lambda r: r["ms"])
        b1 = min((r for r in rs if r["remap"] == 1), key=lambda r: r["ms"])
        lines.append(f"{name}\t{stock['ms']:.3f}\t{b0['ms']:.3f}({b0['group']})\t{b1['ms']:.3f}({b1['group']})\t"
                     f"{stock['ms'] / min(b0['ms'], b1['ms']):.3f}\t{all(r['ok'] for r in rs)}")
    open(os.path.join(args.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
