"""Experiment 2: is there a regime where deeper buffering pays off?

Smaller tiles make one K iteration shorter, so the load latency (0.4-0.9 us under load, results/
vmem_latency) can exceed it. For each project shape (same M, N, K) and each tile below, sweep
num_stages 1-4 with the stock kernel and record the time. Two questions:
  * gain_from_depth: best time with stages >= 3 vs. stages = 2 (does more buffering help here?)
  * vs_best_overall: that config vs. the fastest config of the shape (is the regime worth it?)
LDS use per config is recorded; configs that do not fit are reported as such.

Usage: python bench/exp_stage_sweep.py --out <dir>
"""
import argparse
import csv
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from gemm_baseline import SHAPES, bench, launch  # noqa: E402

# BLOCK_M, BLOCK_N, BLOCK_K, num_warps
TILES = [(128, 128, 64, 8), (128, 64, 64, 4), (64, 64, 64, 4), (128, 128, 32, 8), (64, 64, 32, 4)]
STAGES = [1, 2, 3, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    torch.manual_seed(0)
    for name, M, N, K, *_ in SHAPES:
        a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.1
        ref = torch.matmul(a, b)
        for bm, bn, bk, warps in TILES:
            for st in STAGES:
                c = torch.empty((M, N), device="cuda", dtype=torch.float16)
                rec = {"shape": name, "tile": f"{bm}x{bn}x{bk}", "warps": warps, "stages": st}
                try:
                    k = launch(a, b, c, bm, bn, bk, warps, st)
                    torch.cuda.synchronize()
                    rec["lds"] = k.metadata.shared
                    rec["ok"] = bool(torch.allclose(c, ref, atol=1e-2, rtol=1e-2))
                    rec["ms"], rec["ms_std"], _ = bench(lambda: launch(a, b, c, bm, bn, bk, warps, st), args.repeats)
                except Exception as e:  # e.g. out of LDS
                    rec.update(lds=None, ok=False, ms=float("nan"), ms_std=float("nan"), error=type(e).__name__)
                rows.append(rec)
                print(json.dumps(rec), flush=True)
    with open(os.path.join(args.out, "stage_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["shape", "tile", "warps", "stages", "lds", "ok", "ms", "ms_std", "error"])
        w.writeheader()
        w.writerows(rows)
    lines = ["shape\ttile\tms@2\tbest_ms@3-4(st)\tgain_from_depth\tvs_best_overall"]
    for name, *_ in SHAPES:
        rs = [r for r in rows if r["shape"] == name and r["ok"]]
        best_all = min(r["ms"] for r in rs)
        for bm, bn, bk, _ in TILES:
            t = [r for r in rs if r["tile"] == f"{bm}x{bn}x{bk}"]
            s2 = [r for r in t if r["stages"] == 2]
            deep = [r for r in t if r["stages"] >= 3]
            if not s2 or not deep:
                lines.append(f"{name}\t{bm}x{bn}x{bk}\tn/a")
                continue
            d = min(deep, key=lambda r: r["ms"])
            best_t = min(r["ms"] for r in t)
            lines.append(f"{name}\t{bm}x{bn}x{bk}\t{s2[0]['ms']:.3f}\t{d['ms']:.3f}({d['stages']})\t"
                         f"{s2[0]['ms'] / d['ms']:.3f}\t{best_t / best_all:.3f}")
    open(os.path.join(args.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
