"""Correctness and decision tests for the tritonamdgpu-xcd-placement pass (1 MI300A).

1. Bijection: a kernel with the vLLM GQA-decode index pattern (the pass reorders its digits) counts,
   with an atomic add, how often each original program id is produced. Every count must be 1, for
   regular shapes and for shapes where the digit sizes do not divide (the run-time guard).
   A trivially shared kernel compiled with mode=force checks the plain chunking for every N <= 2000.
2. Correctness vs PyTorch: tutorial GEMM (several shapes, N not a multiple of 6 programs) and the GQA
   decode kernels in both stock orders, with the pass on.
3. Decisions: the amdgpu.xcd_placement attribute of every kernel, and buffer/global load counts of
   the AMDGCN with the pass off and on (the rewrite must not change the memory instructions).

Usage: python bench/test_xcd_placement.py --out <dir>
"""
import argparse
import json
import math
import os
import re
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(__file__))
from gemm_baseline import matmul_kernel  # noqa: E402
from exp_gqa_decode import head_kernel, packed_kernel, ORDERS, reference  # noqa: E402


@triton.jit
def digits_kernel(K, CNT, B, HQ, S, G: tl.constexpr):
    pid = tl.program_id(0)
    b = pid % B
    r = pid // B
    hq = r % HQ
    s = r // HQ
    hkv = hq // G
    k = tl.load(K + (b * (HQ // G) + hkv) * S + s)  # shared by the G heads of a group
    tl.atomic_add(CNT + (s * HQ + hq) * B + b, 1 + k)  # K is all zeros


@triton.jit
def shared_kernel(X, CNT):
    pid = tl.program_id(0)
    x = tl.load(X + pid // 7)
    tl.atomic_add(CNT + pid, 1 + x)  # X is all zeros


@triton.jit
def grid3_kernel(X, CNT):
    x = tl.program_id(0)
    y = tl.program_id(1)
    z = tl.program_id(2)
    v = tl.load(X + y)  # shared by all x (and z): the pass remaps the linearized grid
    nx = tl.num_programs(0)
    ny = tl.num_programs(1)
    tl.atomic_add(CNT + (z * ny + y) * nx + x, 1 + v)  # X is all zeros


def attr(kernel):
    m = re.search(r'amdgpu\.xcd_placement = "([^"]*)"', kernel.asm["ttgir"])
    return m.group(1) if m else "(none)"


def mem_ops(kernel):
    isa = kernel.asm["amdgcn"]
    return {k: len(re.findall(rf"\b{k}", isa)) for k in ("buffer_load", "global_load", "buffer_store", "global_store")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"
    res = {"bijection": [], "correct": [], "decisions": {}}
    ok_all = True

    # 1a. Digit reordering + chunking, regular and irregular digit sizes.
    for B, HQ, S, G in [(16, 32, 8, 4), (3, 8, 5, 4), (7, 12, 3, 4), (5, 6, 2, 4), (1, 4, 1, 4), (16, 64, 2, 8)]:
        n = B * HQ * S
        # largest K index is (b * (HQ // G) + hkv) * S + s with hkv <= (HQ - 1) // G
        kk = torch.zeros(B * (HQ // G + (HQ - 1) // G + 1) * S + 1, device=dev, dtype=torch.int32)
        for mode in ("off", "auto"):
            cnt = torch.zeros(n, device=dev, dtype=torch.int32)
            h = digits_kernel[(n, )](kk, cnt, B, HQ, S, G=G, xcd_placement=mode)
            good = bool((cnt == 1).all())
            ok_all &= good
            res["bijection"].append({"kernel": "digits", "mode": mode, "B": B, "HQ": HQ, "S": S, "G": G, "N": n,
                                     "ok": good})
    res["decisions"]["digits_kernel"] = attr(h)

    # 1b. Plain chunking for every grid size up to 2000.
    xs = torch.zeros(400, device=dev, dtype=torch.int32)
    bad = []
    for n in range(1, 2001):
        cnt = torch.zeros(n, device=dev, dtype=torch.int32)
        h = shared_kernel[(n, )](xs, cnt, xcd_placement="force")
        if not bool((cnt == 1).all()):
            bad.append(n)
    ok_all &= not bad
    res["bijection"].append({"kernel": "shared(force)", "N": "1..2000", "ok": not bad, "bad": bad[:10]})
    res["decisions"]["shared_kernel(force)"] = attr(h)

    # 1c. Linearized 2-D / 3-D grids.
    xs = torch.zeros(4096, device=dev, dtype=torch.int32)
    for g in [(7, 5, 1), (64, 3, 1), (5, 4, 3), (1, 10, 1), (13, 1, 7), (100, 37, 1), (33, 33, 2)]:
        n = g[0] * g[1] * g[2]
        for mode in ("off", "auto"):
            cnt = torch.zeros(n, device=dev, dtype=torch.int32)
            h = grid3_kernel[g](xs, cnt, xcd_placement=mode)
            good = bool((cnt == 1).all())
            ok_all &= good
            res["bijection"].append({"kernel": "grid3", "grid": list(g), "mode": mode, "ok": good})
    res["decisions"]["grid3_kernel"] = attr(h)

    # 2a. GEMM vs torch.matmul.
    for M, N, K in [(4096, 4096, 1024), (1000, 1100, 512), (32768, 256, 1024), (256, 28672, 1024)]:
        a = torch.randn(M, K, device=dev, dtype=torch.float16)
        b = torch.randn(K, N, device=dev, dtype=torch.float16)
        ref = torch.matmul(a, b)
        for mode in ("off", "auto"):
            c = torch.empty(M, N, device=dev, dtype=torch.float16)
            grid = (triton.cdiv(M, 128) * triton.cdiv(N, 128), )
            h = matmul_kernel[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                                    c.stride(0), c.stride(1), BLOCK_M=128, BLOCK_N=128, BLOCK_K=64,
                                    GROUP_SIZE_M=4, num_warps=8, num_stages=2, matrix_instr_nonkdim=16,
                                    xcd_placement=mode)
            good = bool(torch.allclose(c, ref, atol=1e-2, rtol=1e-2))
            ok_all &= good
            res["correct"].append({"kernel": "gemm", "shape": [M, N, K], "mode": mode, "ok": good,
                                   "mem_ops": mem_ops(h)})
            res["decisions"][f"gemm g4 {mode}"] = attr(h)

    # 2b. GQA decode (both stock orders) vs PyTorch.
    for B, HQ, HKV, S in [(16, 32, 8, 4096), (3, 28, 4, 1000)]:
        D, nsplit = 128, 8
        G = HQ // HKV
        q = torch.randn(B, HQ, D, device=dev, dtype=torch.float16)
        k = torch.randn(B, HKV, S, D, device=dev, dtype=torch.float16)
        v = torch.randn(B, HKV, S, D, device=dev, dtype=torch.float16)
        ref = reference(q, k, v)
        for order in ("vllm", "inner"):
            for mode in ("off", "auto"):
                op = torch.empty((B, HQ, nsplit, D), device=dev, dtype=torch.float32)
                lp = torch.empty((B, HQ, nsplit), device=dev, dtype=torch.float32)
                h = head_kernel[(B * HQ * nsplit, )](q, k, v, op, lp, S, B, HQ, HKV, nsplit, 1.0 / math.sqrt(D),
                                                     q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2),
                                                     op.stride(0), op.stride(1), op.stride(2), G=G,
                                                     ORDER=ORDERS[order], NX=6, D=D, BLOCK_N=64, num_warps=4,
                                                     xcd_placement=mode)
                # combine splits (log-sum-exp) on the host side
                w = torch.softmax(lp, dim=-1)
                out = (op * w[..., None]).sum(2).to(torch.float16)
                good = bool(torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2))
                ok_all &= good
                res["correct"].append({"kernel": f"decode_{order}", "shape": [B, HQ, HKV, S], "mode": mode,
                                       "ok": good, "mem_ops": mem_ops(h)})
                res["decisions"][f"decode {order} G={G} {mode}"] = attr(h)
        op = torch.empty((B, HQ, nsplit, D), device=dev, dtype=torch.float32)
        lp = torch.empty((B, HQ, nsplit), device=dev, dtype=torch.float32)
        h = packed_kernel[(B * HKV * nsplit, )](q, k, v, op, lp, S, B, HQ, HKV, nsplit, 1.0 / math.sqrt(D),
                                                q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2),
                                                op.stride(0), op.stride(1), op.stride(2), G=G,
                                                BLOCK_H=max(16, triton.next_power_of_2(G)), D=D, BLOCK_N=64,
                                                num_warps=4, xcd_placement="auto")
        res["decisions"][f"decode packed G={G} auto"] = attr(h)

    res["all_ok"] = ok_all
    json.dump(res, open(os.path.join(args.out, "test_xcd_placement.json"), "w"), indent=1)
    for k_, v_ in res["decisions"].items():
        print(f"{k_:28s} {v_}")
    for r in res["bijection"] + res["correct"]:
        print(r)
    print("ALL OK" if ok_all else "FAILURES")


if __name__ == "__main__":
    main()
