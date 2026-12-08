"""Per-operand L2 hit rate: GEMM variants where one operand is "pinned".

A pinned operand reads the same tile (rows/cols 0, K offset 0) in every workgroup and iteration, so
its loads hit in L2 after the first one on each XCD. Then nearly all TCC misses come from the other
operand X, and hit(X) ~= 1 - MISS / REQ_X, where REQ_X = workgroups * K-iterations * tile bytes / 128.
The pinned operand still does its loads (same request count, same LDS traffic, same MFMA work), so
the schedule changes little; MISS(pin_B) + MISS(pin_A) ~= MISS(full) checks that.

Pinning uses runtime multipliers (0/1) on the pid and K offsets, so the loads stay loop-carried and
cannot be hoisted out of the loop.

Workload for rocprofv3 (jobs/06_l2_split.sbatch); kernels are told apart by name.
"""
import argparse
import os
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(__file__))
from gemm_baseline import GROUP_SIZE_M, SHAPES  # noqa: E402


@triton.jit
def _body(a_ptr, b_ptr, c_ptr, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
          a_on, b_on, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
          GROUP_SIZE_M: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # a_on/b_on = 1: normal operand; 0: pinned (same tile for every workgroup and iteration).
    offs_am = (pid_m * a_on * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * b_on * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak * a_on
        b_ptrs += BLOCK_K * stride_bk * b_on

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))


# Three names so rocprofv3 rows can be told apart; same code, different runtime a_on/b_on.
@triton.jit
def matmul_full_kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn, a_on, b_on,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    _body(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn, a_on, b_on, BLOCK_M, BLOCK_N, BLOCK_K,
          GROUP_SIZE_M)


@triton.jit
def matmul_pinB_kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn, a_on, b_on,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    _body(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn, a_on, b_on, BLOCK_M, BLOCK_N, BLOCK_K,
          GROUP_SIZE_M)


@triton.jit
def matmul_pinA_kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn, a_on, b_on,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    _body(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn, a_on, b_on, BLOCK_M, BLOCK_N, BLOCK_K,
          GROUP_SIZE_M)


# variant -> (kernel, a_on, b_on). pinB measures A, pinA measures B.
VARIANTS = {"full": (matmul_full_kernel, 1, 1), "pinB": (matmul_pinB_kernel, 1, 0),
            "pinA": (matmul_pinA_kernel, 0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, default=2)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    flush = torch.empty(512 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")  # > L2s + MALL
    torch.manual_seed(0)
    for name, M, N, K, bm, bn, bk, warps in SHAPES:
        a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.1
        c = torch.empty((M, N), device="cuda", dtype=torch.float16)
        grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn), )
        for var, (kern, a_on, b_on) in VARIANTS.items():
            for _ in range(1 + args.runs):  # first one compiles; the analysis drops it
                flush.zero_()
                torch.cuda.synchronize()
                kern[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0),
                           c.stride(1), a_on, b_on, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=GROUP_SIZE_M,
                           num_warps=warps, num_stages=args.stages, matrix_instr_nonkdim=16)
                torch.cuda.synchronize()
            if var == "full":
                ok = torch.allclose(c, torch.matmul(a, b), atol=1e-2, rtol=1e-2)
                print(f"{name}: grid={grid[0]} full correct={ok}", flush=True)


if __name__ == "__main__":
    main()
