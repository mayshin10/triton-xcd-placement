"""Baseline: stock Triton GEMM (uniform LDS buffers) on the four project shapes.

For each shape the tile is fixed and num_stages is swept; the best num_stages is the
"autotuned stock Triton" baseline. Every config is checked against torch.matmul.

Usage: python bench/gemm_baseline.py --out results/baseline/<run>
"""
import argparse
import csv
import json
import math
import os
import statistics
import sys
import time

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(__file__))
from hwinfo import device_info  # noqa: E402

# name, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, num_warps
SHAPES = [
    ("small_n", 32768, 256, 4096, 128, 128, 64, 8),
    ("gqa_kv_proj", 32768, 1024, 4096, 128, 128, 64, 8),
    ("square_tile128", 8192, 8192, 8192, 128, 128, 64, 8),
    ("square_tile256", 8192, 8192, 8192, 256, 256, 64, 8),
]
NUM_STAGES = [1, 2, 3, 4]
GROUP_SIZE_M = 4  # tutorial HIP default; workgroup -> XCD placement is left to the hardware


@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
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


def launch(a, b, c, bm, bn, bk, warps, stages):
    M, K = a.shape
    N = b.shape[1]
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn), )
    return matmul_kernel[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                               c.stride(0), c.stride(1), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                               GROUP_SIZE_M=GROUP_SIZE_M, num_warps=warps, num_stages=stages,
                               matrix_instr_nonkdim=16)


def bench(fn, repeats):
    # do_bench flushes L2 between iterations; one median per repeat, then stats over repeats.
    ms = [triton.testing.do_bench(fn, warmup=25, rep=100, return_mode="median") for _ in range(repeats)]
    return statistics.median(ms), (statistics.stdev(ms) if len(ms) > 1 else 0.0), ms


def versions():
    v = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
         "triton_file": triton.__file__}
    for key, path in [("triton_commit", "env/triton_commit.txt"), ("image_tag", "env/image_tag.txt"),
                      ("host_rocm", "results/host_probe/rocm_version.txt")]:
        try:
            v[key] = open(path).read().strip()
        except OSError:
            v[key] = None
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--shapes", default="all")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "ir"), exist_ok=True)

    dev = device_info()
    ver = versions()
    with open(os.path.join(args.out, "device.json"), "w") as f:
        json.dump({"device": dev, "versions": ver}, f, indent=2)
    print(json.dumps({"device": dev, "versions": ver}, indent=2), flush=True)

    shapes = SHAPES if args.shapes == "all" else [s for s in SHAPES if s[0] in args.shapes.split(",")]
    rows = []
    torch.manual_seed(0)
    for name, M, N, K, bm, bn, bk, warps in shapes:
        a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.1
        ref = torch.matmul(a, b)
        flops = 2.0 * M * N * K
        base = dict(device=dev["name"], gcn_arch=dev["gcn_arch"], num_xcd=dev.get("num_xcd"),
                    cu_count=dev.get("cu_count"), shape=name, M=M, N=N, K=K, dtype="fp16")

        t_med, t_std, _ = bench(lambda: torch.matmul(a, b), args.repeats)
        rows.append(base | dict(impl="torch.matmul", block="", num_warps="", num_stages="", lds_bytes="",
                                ok=True, max_abs_err=0.0, ms_median=t_med, ms_std=t_std,
                                tflops=flops / t_med / 1e9))
        print(f"{name:16s} torch.matmul        {t_med:8.4f} ms  {flops / t_med / 1e9:7.1f} TFLOP/s", flush=True)

        for stages in NUM_STAGES:
            c = torch.empty((M, N), device="cuda", dtype=torch.float16)
            rec = base | dict(impl="triton", block=f"{bm}x{bn}x{bk}", num_warps=warps, num_stages=stages)
            try:
                t0 = time.time()
                k = launch(a, b, c, bm, bn, bk, warps, stages)
                torch.cuda.synchronize()
                rec["compile_s"] = round(time.time() - t0, 2)
                rec["lds_bytes"] = k.metadata.shared
                rec["n_regs"], rec["n_spills"] = getattr(k, "n_regs", None), getattr(k, "n_spills", None)
                err = (c.float() - ref.float()).abs().max().item()
                rec["max_abs_err"] = err
                rec["ok"] = bool(torch.allclose(c, ref, atol=1e-2, rtol=1e-2))
                for ir in ("ttgir", "amdgcn"):
                    if ir in k.asm:
                        with open(os.path.join(args.out, "ir", f"{name}_s{stages}.{ir}"), "w") as f:
                            f.write(k.asm[ir])
                med, std, _ = bench(lambda: launch(a, b, c, bm, bn, bk, warps, stages), args.repeats)
                rec.update(ms_median=med, ms_std=std, tflops=flops / med / 1e9)
                print(f"{name:16s} triton stages={stages}  {med:8.4f} ms  {flops / med / 1e9:7.1f} TFLOP/s "
                      f"lds={rec['lds_bytes']} ok={rec['ok']} err={err:.2e}", flush=True)
            except Exception as e:  # OutOfResources (LDS) or compile failure: record and continue
                rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
                print(f"{name:16s} triton stages={stages}  FAILED {rec['error']}", flush=True)
            rows.append(rec)
        del a, b, ref
        torch.cuda.empty_cache()

    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(os.path.join(args.out, "gemm_baseline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # Summary: best num_stages per shape (= stock Triton with num_stages autotuned) vs torch.matmul.
    ratios, summary = [], []
    for name, *_ in shapes:
        tri = [r for r in rows if r["shape"] == name and r["impl"] == "triton" and r.get("ok")]
        ref = next(r for r in rows if r["shape"] == name and r["impl"] == "torch.matmul")
        if not tri:
            summary.append(f"{name}: no valid Triton config")
            continue
        best = min(tri, key=lambda r: r["ms_median"])
        ratios.append(ref["ms_median"] / best["ms_median"])
        summary.append(f"{name}: best num_stages={best['num_stages']} {best['ms_median']:.4f} ms "
                       f"({best['tflops']:.1f} TFLOP/s), torch {ref['ms_median']:.4f} ms, "
                       f"triton/torch speed = {ratios[-1]:.3f}")
    if ratios:
        summary.append(f"geomean triton/torch speed = {math.exp(sum(map(math.log, ratios)) / len(ratios)):.3f}")
    print("\n".join(summary))
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(summary) + "\n")


if __name__ == "__main__":
    main()
