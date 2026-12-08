"""Compile-only baseline: stock Triton GEMM for gfx942 (MI300) without a GPU.

For each shape and num_stages, records what the stock AMD pipeliner allocates:
LDS buffers per operand (from TTGIR local_alloc), LDS bytes, VGPRs and spills.
Usage: python bench/gemm_compile_static.py --out results/static/<run>
"""
import argparse
import csv
import os
import re
import sys

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, os.path.dirname(__file__))
from gemm_baseline import NUM_STAGES, SHAPES, GROUP_SIZE_M, matmul_kernel  # noqa: E402

TARGET = GPUTarget("hip", "gfx942", 64)
SIG = {"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp16", "M": "i32", "N": "i32", "K": "i32",
       "stride_am": "i32", "stride_ak": "i32", "stride_bk": "i32", "stride_bn": "i32",
       "stride_cm": "i32", "stride_cn": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr",
       "BLOCK_K": "constexpr", "GROUP_SIZE_M": "constexpr"}
# local_alloc result type, e.g. !ttg.memdesc<2x128x64xf16, ...>
ALLOC_RE = re.compile(r"ttg\.local_alloc\s*(?::\s*\(\)\s*->)?.*?!ttg\.memdesc<([0-9x]+)x(f16|bf16|f32)")


def amdgcn_field(asm, key):
    m = re.search(rf"\.{key}:\s*(\d+)", asm)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "ir"), exist_ok=True)
    rows = []
    for name, M, N, K, bm, bn, bk, warps in SHAPES:
        for stages in NUM_STAGES:
            rec = dict(target="gfx942", shape=name, M=M, N=N, K=K, block=f"{bm}x{bn}x{bk}",
                       num_warps=warps, num_stages=stages)
            try:
                src = ASTSource(matmul_kernel, SIG, constexprs={"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk,
                                                                "GROUP_SIZE_M": GROUP_SIZE_M})
                k = triton.compile(src, target=TARGET, options=dict(num_warps=warps, num_stages=stages,
                                                                    matrix_instr_nonkdim=16))
                ttgir, gcn = k.asm["ttgir"], k.asm["amdgcn"]
                allocs = [a for a in ALLOC_RE.findall(ttgir)]
                # 3-D allocs (NxRxC) are the multi-buffered pipeline buffers; first dim = buffer count.
                bufs = [a[0] for a in allocs if a[0].count("x") == 2]
                rec.update(lds_bytes=k.metadata.shared, lds_allocs=";".join(f"{s}x{t}" for s, t in allocs),
                           buffers_per_operand=";".join(b.split("x")[0] for b in bufs),
                           vgpr=amdgcn_field(gcn, "vgpr_count"), sgpr=amdgcn_field(gcn, "sgpr_count"),
                           vgpr_spill=amdgcn_field(gcn, "vgpr_spill_count"),
                           sgpr_spill=amdgcn_field(gcn, "sgpr_spill_count"),
                           fits_64KB_LDS=k.metadata.shared <= 65536, ok=True)
                with open(os.path.join(args.out, "ir", f"{name}_s{stages}.ttgir"), "w") as f:
                    f.write(ttgir)
            except Exception as e:
                rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
            print(rec, flush=True)
            rows.append(rec)
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(os.path.join(args.out, "gemm_static.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
