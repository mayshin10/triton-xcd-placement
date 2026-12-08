"""Measured L2 hit rate (rocprofv3 TCC counters) vs. the hit rate the reuse analysis predicts.

Prediction uses the dispatch probe's per-workgroup XCD and timing (results/dispatch/<run>/<shape>.npy)
and counts only cross-workgroup reuse of A and B inside one XCD's L2:
  * bound_inf : L2 never evicts; every tile is missed once per XCD and hit by every later reader.
  * concurrent: a workgroup hits only if another workgroup reading the same tile runs at the same
                time on the same XCD (hit fraction 1 - 1/(sharers+1)).
Both ignore C stores and intra-workgroup line reuse, which also show up in TCC_REQ.

Usage: python bench/l2_analyze.py <rocprof_out_dir> <dispatch_run_dir> <out_dir>
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from dispatch_xcd import tile_coords  # noqa: E402
from gemm_baseline import SHAPES  # noqa: E402

THREADS_PER_WARP = 64


def read_counters(prof_dir):
    """{dispatch_id: {"grid": int, "kernel": str, counter: value}} from rocprofv3 CSV output."""
    files = glob.glob(os.path.join(prof_dir, "**", "*counter_collection.csv"), recursive=True)
    if not files:
        sys.exit(f"no *counter_collection.csv under {prof_dir}")
    out = {}
    for path in files:
        with open(path) as f:
            for row in csv.DictReader(f):
                r = {k.lower(): v for k, v in row.items()}
                if "matmul_kernel" not in r["kernel_name"]:
                    continue
                d = out.setdefault((path, int(r["dispatch_id"])), {"grid": int(r["grid_size"])})
                d[r["counter_name"]] = d.get(r["counter_name"], 0.0) + float(r["counter_value"])
    return [out[k] for k in sorted(out)]


def predict(meta, npm, npn, a_bytes, b_bytes):
    xcd, t0, t1 = meta[:, 0], meta[:, 2], meta[:, 3]
    pm, pn = tile_coords(npm, npn)
    res = {}
    for kind, f in (("bound_inf", _hits_inf), ("concurrent", _hits_conc)):
        ha, hb = f(xcd, pm, t0, t1), f(xcd, pn, t0, t1)
        res[kind] = {"A": ha, "B": hb, "total": (ha * a_bytes + hb * b_bytes) / (a_bytes + b_bytes)}
    return res


def _hits_inf(xcd, tile, t0, t1):
    reads = len(xcd)
    misses = sum(len(np.unique(tile[xcd == x])) for x in np.unique(xcd))
    return 1.0 - misses / reads


def _hits_conc(xcd, tile, t0, t1):
    sharers = np.zeros(len(xcd))
    for x in np.unique(xcd):
        idx = np.nonzero(xcd == x)[0]
        for tv in np.unique(tile[idx]):
            g = idx[tile[idx] == tv]
            ov = (t0[g][:, None] < t1[g][None, :]) & (t0[g][None, :] < t1[g][:, None])
            sharers[g] = ov.sum(axis=1) - 1
    return float(np.mean(1.0 - 1.0 / (sharers + 1.0)))


def main():
    prof_dir, disp_dir, out_dir = sys.argv[1:4]
    dispatches = read_counters(prof_dir)
    rows = []
    for name, M, N, K, bm, bn, bk, warps in SHAPES:
        npm, npn = -(-M // bm), -(-N // bn)
        grid = npm * npn * warps * THREADS_PER_WARP
        runs = [d for d in dispatches if d["grid"] == grid][1:]  # drop the compile/warm-up run
        if not runs:
            print(f"{name}: no profiled dispatch with grid {grid}")
            continue
        hit = np.array([d.get("TCC_HIT_sum", np.nan) for d in runs])
        miss = np.array([d.get("TCC_MISS_sum", np.nan) for d in runs])
        req = np.array([d.get("TCC_REQ_sum", np.nan) for d in runs])
        pred = predict(np.load(os.path.join(disp_dir, f"{name}.npy")), npm, npn, bm * bk, bk * bn)
        rows.append({
            "shape": name, "runs": len(runs),
            "measured_hit": float(np.median(hit / (hit + miss))),
            "hit_rate_spread": float(np.ptp(hit / (hit + miss))),
            "TCC_REQ": float(np.median(req)), "TCC_HIT": float(np.median(hit)), "TCC_MISS": float(np.median(miss)),
            "pred_concurrent": pred["concurrent"]["total"], "pred_bound_inf": pred["bound_inf"]["total"],
            "pred_conc_A": pred["concurrent"]["A"], "pred_conc_B": pred["concurrent"]["B"],
        })
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "l2.json"), "w") as f:
        json.dump(rows, f, indent=1)
    cols = ["shape", "runs", "measured_hit", "hit_rate_spread", "pred_concurrent", "pred_bound_inf",
            "pred_conc_A", "pred_conc_B", "TCC_REQ", "TCC_HIT", "TCC_MISS"]
    lines = ["\t".join(cols)] + ["\t".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c])
                                           for c in cols) for r in rows]
    open(os.path.join(out_dir, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
