"""Dispatch-order probe: which XCD each GEMM workgroup runs on, and the operand reuse that implies.

Runs the baseline GEMM kernel (same tiling and GROUP_SIZE_M swizzle as gemm_baseline.py) with a
few instructions added that record, per program_id: the XCC (XCD) id from HW_REG_XCC_ID, the CU id
within the XCD (HW_REG_HW_ID, as tl.extra.hip.smid), and start/end s_memrealtime timestamps (100 MHz).

From that it reports:
  * how well the round-robin rule xcd = pid % num_xcd matches the hardware;
  * per-operand reuse inside an XCD (how many workgroups on the same XCD read each A row-tile and
    each B column-tile), over the whole kernel and among workgroups that overlap in time.
The second item is what the reuse analysis has to predict at compile time; the "rr" columns are
that prediction from the round-robin rule alone, the "hw" columns are measured.

Usage: python bench/dispatch_xcd.py --out results/dispatch/<run> [--stages 2]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(__file__))
from gemm_baseline import GROUP_SIZE_M, SHAPES  # noqa: E402
from hwinfo import device_info  # noqa: E402

NUM_FIELDS = 4  # xcc, cu, t_start, t_end


@triton.jit
def _xcc_id():
    # gfx942/gfx950: HW_REG_XCC_ID (20), bits [3:0] = XCC the wave runs on (amd_device_functions.h).
    return tl.inline_asm_elementwise("s_getreg_b32 $0, hwreg(20, 0, 4)", "=r", [], dtype=tl.int32,
                                     is_pure=True, pack=1)


@triton.jit
def _cu_id():
    # HW_REG_HW_ID (4), bits [15:8] = SE/SH/CU id, unique within one XCC (tl.extra.hip.smid).
    return tl.inline_asm_elementwise("s_getreg_b32 $0, hwreg(4, 8, 8)", "=r", [], dtype=tl.int32,
                                     is_pure=True, pack=1)


@triton.jit
def _now():
    return tl.inline_asm_elementwise("s_memrealtime $0\n s_waitcnt lgkmcnt(0)", "=r", [],
                                     dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def matmul_probe_kernel(a_ptr, b_ptr, c_ptr, meta_ptr, M, N, K,
                        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                        GROUP_SIZE_M: tl.constexpr):
    t_start = _now()
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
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

    t_end = _now()
    base = meta_ptr + pid * 4
    tl.store(base + 0, _xcc_id().to(tl.int64))
    tl.store(base + 1, _cu_id().to(tl.int64))
    tl.store(base + 2, t_start)
    tl.store(base + 3, t_end)


def tile_coords(num_pid_m, num_pid_n, group_size_m=GROUP_SIZE_M):
    """(pid_m, pid_n) per program_id, the same swizzle as the kernel (host-side, i.e. what a
    compile-time analysis can compute from the affine index functions)."""
    pid = np.arange(num_pid_m * num_pid_n)
    in_group = group_size_m * num_pid_n
    first = (pid // in_group) * group_size_m
    gsize = np.minimum(num_pid_m - first, group_size_m)
    return first + (pid % in_group) % gsize, (pid % in_group) // gsize


def reuse_per_xcd(xcd, tile):
    """Mean number of workgroups on the same XCD that read each tile (1 = no reuse in L2)."""
    counts = []
    for x in np.unique(xcd):
        _, c = np.unique(tile[xcd == x], return_counts=True)
        counts.append(c)
    return float(np.concatenate(counts).mean())


def concurrent_sharers(xcd, tile, t0, t1):
    """Mean, over workgroups, of the number of *other* workgroups on the same XCD that read the
    same tile and overlap in time with it (an upper bound on L2 hits from cross-WG reuse)."""
    out = np.zeros(len(xcd))
    for x in np.unique(xcd):
        idx = np.nonzero(xcd == x)[0]
        for tval in np.unique(tile[idx]):
            g = idx[tile[idx] == tval]
            s, e = t0[g], t1[g]
            overlap = (s[:, None] < e[None, :]) & (s[None, :] < e[:, None])
            out[g] = overlap.sum(axis=1) - 1
    return float(out.mean())


def analyze(meta, num_pid_m, num_pid_n, num_xcd):
    xcc, cu, t0, t1 = (meta[:, i] for i in range(NUM_FIELDS))
    pid = np.arange(len(xcc))
    pm, pn = tile_coords(num_pid_m, num_pid_n)
    rr = pid % num_xcd
    # Best constant rotation of the round-robin rule (the first XCD used may not be XCD 0).
    match = max(float(np.mean((rr + r) % num_xcd == xcc)) for r in range(num_xcd))
    dur = t1 - t0
    return {
        "workgroups": int(len(xcc)),
        "xcds_seen": int(len(np.unique(xcc))),
        "rr_match": match,
        "wg_per_xcd": np.bincount(xcc, minlength=num_xcd).tolist(),
        "cus_per_xcd_seen": [int(len(np.unique(cu[xcc == x]))) for x in range(num_xcd)],
        "wg_time_us_median": float(np.median(dur)) / 100.0,  # s_memrealtime is 100 MHz
        "kernel_span_us": float(t1.max() - t0.min()) / 100.0,
        "reuse_A_rr": reuse_per_xcd(rr, pm), "reuse_A_hw": reuse_per_xcd(xcc, pm),
        "reuse_B_rr": reuse_per_xcd(rr, pn), "reuse_B_hw": reuse_per_xcd(xcc, pn),
        "concurrent_A_hw": concurrent_sharers(xcc, pm, t0, t1),
        "concurrent_B_hw": concurrent_sharers(xcc, pn, t0, t1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", type=int, default=2)  # best stock setting for every shape
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dev = device_info()
    num_xcd = int(dev.get("num_xcd") or 0)
    if num_xcd <= 0:
        sys.exit(f"device_info() has no XCD count: {dev}")
    print(json.dumps(dev), flush=True)

    rows = []
    for name, M, N, K, bm, bn, bk, warps in SHAPES:
        torch.manual_seed(0)
        a = torch.randn((M, K), device="cuda", dtype=torch.float16)
        b = torch.randn((K, N), device="cuda", dtype=torch.float16)
        c = torch.empty((M, N), device="cuda", dtype=torch.float16)
        npm, npn = triton.cdiv(M, bm), triton.cdiv(N, bn)
        meta = torch.full((npm * npn, NUM_FIELDS), -1, device="cuda", dtype=torch.int64)
        run = lambda: matmul_probe_kernel[(npm * npn, )](  # noqa: E731
            a, b, c, meta, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            c.stride(0), c.stride(1), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=GROUP_SIZE_M,
            num_warps=warps, num_stages=args.stages, matrix_instr_nonkdim=16)
        run()  # compile + warm up (caches, clocks)
        run()
        torch.cuda.synchronize()
        ok = torch.allclose(c, torch.matmul(a, b), atol=1e-2, rtol=1e-2)
        m = meta.cpu().numpy()
        if (m < 0).any():
            sys.exit(f"{name}: some workgroups did not record metadata")
        np.save(os.path.join(args.out, f"{name}.npy"), m)
        r = {"shape": name, "grid": f"{npm}x{npn}", "correct": bool(ok), **analyze(m, npm, npn, num_xcd)}
        rows.append(r)
        print(json.dumps(r), flush=True)

    with open(os.path.join(args.out, "dispatch.json"), "w") as f:
        json.dump({"device": dev, "stages": args.stages, "group_size_m": GROUP_SIZE_M, "shapes": rows}, f,
                  indent=1)
    cols = ["shape", "grid", "correct", "xcds_seen", "rr_match", "reuse_A_rr", "reuse_A_hw", "reuse_B_rr",
            "reuse_B_hw", "concurrent_A_hw", "concurrent_B_hw", "wg_time_us_median", "kernel_span_us"]
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
    print(open(os.path.join(args.out, "summary.txt")).read())


if __name__ == "__main__":
    main()
