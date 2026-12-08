"""Compile-only check of the XCD-placement pass for gfx942 (no GPU needed).

For each kernel, compiles with xcd_placement=off and =auto (num_xcds=6) and records the pass decision
(amdgpu.xcd_placement), the memory instructions of the AMDGCN (the rewrite must not turn buffer
loads into global loads), VGPR/SGPR counts, and the TTGIR of both versions for the demo.

Usage: python bench/compile_xcd_placement.py --out <dir>
"""
import argparse
import json
import os
import re
import sys

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, os.path.dirname(__file__))
from gemm_baseline import matmul_kernel  # noqa: E402
from exp_gqa_decode import head_kernel, packed_kernel, reduce_kernel  # noqa: E402
from test_xcd_placement import digits_kernel, shared_kernel  # noqa: E402
from eval_fa_prefill import fa_fwd  # noqa: E402

TARGET = GPUTarget("hip", "gfx942", 64)


@triton.jit
def vecadd_kernel(X, Y, Z, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(Z + offs, tl.load(X + offs, mask=m) + tl.load(Y + offs, mask=m), mask=m)


@triton.jit
def softmax_kernel(X, Y, stride, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(X + row * stride + offs, mask=m, other=-float("inf"))
    e = tl.exp(x - tl.max(x, 0))
    tl.store(Y + row * stride + offs, e / tl.sum(e, 0), mask=m)


@triton.jit
def lock_kernel(Lock, X, Y):
    pid = tl.program_id(0)
    while tl.atomic_cas(Lock, 0, 1) == 1:
        pass
    tl.store(Y + pid, tl.load(X + pid // 4))
    tl.atomic_xchg(Lock, 0)


@triton.jit
def persistent_kernel(X, Y, T, NP: tl.constexpr):
    pid = tl.program_id(0)
    for t in range(pid, T, tl.num_programs(0)):
        tl.store(Y + t, tl.load(X + t // 4))


GEMM_SIG = {"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp16", "M": "i32", "N": "i32", "K": "i32",
            "stride_am": "i32", "stride_ak": "i32", "stride_bk": "i32", "stride_bn": "i32",
            "stride_cm": "i32", "stride_cn": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr",
            "BLOCK_K": "constexpr", "GROUP_SIZE_M": "constexpr"}
DEC_SIG = {"Q": "*fp16", "K": "*fp16", "V": "*fp16", "O": "*fp32", "L": "*fp32", "S": "i32", "B": "i32",
           "HQ": "i32", "HKV": "i32", "NSPLIT": "i32", "scale": "fp32", "sqb": "i32", "sqh": "i32", "skb": "i32",
           "skh": "i32", "sks": "i32", "sob": "i32", "soh": "i32", "sos": "i32"}

CASES = [
    ("gemm_g4", matmul_kernel, GEMM_SIG, dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_SIZE_M=4),
     dict(num_warps=8, num_stages=2, matrix_instr_nonkdim=16)),
    ("gemm_g1", matmul_kernel, GEMM_SIG, dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_SIZE_M=1),
     dict(num_warps=8, num_stages=2, matrix_instr_nonkdim=16)),
    ("gemm_g8_256", matmul_kernel, GEMM_SIG, dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=64, GROUP_SIZE_M=8),
     dict(num_warps=8, num_stages=2, matrix_instr_nonkdim=16)),
    ("gqa_decode", head_kernel, {**DEC_SIG, "G": "constexpr", "ORDER": "constexpr", "NX": "constexpr",
                                  "D": "constexpr", "BLOCK_N": "constexpr"},
     dict(G=4, ORDER=0, NX=6, D=128, BLOCK_N=128), dict(num_warps=4)),
    ("gqa_decode_headinner", head_kernel, {**DEC_SIG, "G": "constexpr", "ORDER": "constexpr", "NX": "constexpr",
                                   "D": "constexpr", "BLOCK_N": "constexpr"},
     dict(G=4, ORDER=1, NX=6, D=128, BLOCK_N=128), dict(num_warps=4)),
    ("gqa_decode_hand", head_kernel, {**DEC_SIG, "G": "constexpr", "ORDER": "constexpr", "NX": "constexpr",
                                      "D": "constexpr", "BLOCK_N": "constexpr"},
     dict(G=4, ORDER=2, NX=6, D=128, BLOCK_N=128), dict(num_warps=4)),
    ("gqa_decode_packed", packed_kernel, {**DEC_SIG, "G": "constexpr", "BLOCK_H": "constexpr", "D": "constexpr",
                                      "BLOCK_N": "constexpr"},
     dict(G=4, BLOCK_H=16, D=128, BLOCK_N=64), dict(num_warps=4)),
    ("gqa_decode_reduce", reduce_kernel, {"O": "*fp32", "L": "*fp32", "Out": "*fp16", "HQ": "i32", "sob": "i32",
                                      "soh": "i32", "sos": "i32", "NSPLIT": "constexpr", "D": "constexpr"},
     dict(NSPLIT=8, D=128), dict(num_warps=4)),
    ("digits", digits_kernel, {"K": "*i32", "CNT": "*i32", "B": "i32", "HQ": "i32", "S": "i32", "G": "constexpr"},
     dict(G=4), dict(num_warps=4)),
    ("shared_div7", shared_kernel, {"X": "*i32", "CNT": "*i32"}, {}, dict(num_warps=4)),
    ("fa_prefill_gqa4", fa_fwd, {"Q": "*fp16", "K": "*fp16", "V": "*fp16", "O": "*fp16", "sqb": "i32", "sqh": "i32",
                                 "sqm": "i32", "skb": "i32", "skh": "i32", "skn": "i32", "sob": "i32", "soh": "i32",
                                 "som": "i32", "HQ": "i32", "S": "i32", "scale": "fp32", "G": "constexpr",
                                 "BLOCK_M": "constexpr", "BLOCK_N": "constexpr", "D": "constexpr"},
     dict(G=4, BLOCK_M=128, BLOCK_N=64, D=128), dict(num_warps=4, num_stages=1)),
    ("vecadd", vecadd_kernel, {"X": "*fp32", "Y": "*fp32", "Z": "*fp32", "n": "i32", "BLOCK": "constexpr"},
     dict(BLOCK=1024), dict(num_warps=4)),
    ("softmax", softmax_kernel, {"X": "*fp32", "Y": "*fp32", "stride": "i32", "n": "i32", "BLOCK": "constexpr"},
     dict(BLOCK=1024), dict(num_warps=4)),
    ("spin_lock", lock_kernel, {"Lock": "*i32", "X": "*fp32", "Y": "*fp32"}, {}, dict(num_warps=4)),
    ("persistent", persistent_kernel, {"X": "*fp32", "Y": "*fp32", "T": "i32", "NP": "constexpr"},
     dict(NP=304), dict(num_warps=4)),
]


def mem_ops(isa):
    return {k: len(re.findall(rf"\b{k}", isa)) for k in ("buffer_load", "global_load", "buffer_store",
                                                         "global_store", "buffer_atomic", "global_atomic")}


def field(isa, key):
    m = re.search(rf"\.{key}:\s*(\d+)", isa)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "ir"), exist_ok=True)
    rows = []
    for name, fn, sig, cx, opts in CASES:
        for mode in ("off", "auto", "force"):
            rec = {"kernel": name, "mode": mode}
            try:
                src = ASTSource(fn, sig, constexprs=cx)
                k = triton.compile(src, target=TARGET, options=dict(opts, xcd_placement=mode, num_xcds=6))
                m = re.search(r'amdgpu\.xcd_placement = "([^"]*)"', k.asm["ttgir"])
                rec.update(decision=m.group(1) if m else "-", **mem_ops(k.asm["amdgcn"]),
                           vgpr=field(k.asm["amdgcn"], "vgpr_count"), sgpr=field(k.asm["amdgcn"], "sgpr_count"),
                           ok=True)
                for stage in ("ttir", "ttgir", "amdgcn"):
                    with open(os.path.join(args.out, "ir", f"{name}_{mode}.{stage}"), "w") as f:
                        f.write(k.asm[stage])
            except Exception as e:
                rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            print(json.dumps(rec), flush=True)
            rows.append(rec)
    json.dump(rows, open(os.path.join(args.out, "compile_xcd_placement.json"), "w"), indent=1)
    # Summary: decision, and whether the memory instructions are unchanged by the rewrite.
    print("\nkernel            decision")
    for name, *_ in CASES:
        off = next((r for r in rows if r["kernel"] == name and r["mode"] == "off" and r["ok"]), None)
        auto = next((r for r in rows if r["kernel"] == name and r["mode"] == "auto"), None)
        same = off and auto and auto.get("ok") and all(off[k] == auto[k] for k in mem_ops(""))
        print(f"{name:17s} {auto.get('decision', auto.get('error'))}\n{'':17s} mem ops unchanged: {same}")


if __name__ == "__main__":
    main()
