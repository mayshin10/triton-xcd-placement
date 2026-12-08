"""Per-operand L2 hit rates from the pinned-operand variants (bench/l2_split.py) vs. the prediction.

hit(A) = 1 - MISS(pinB) / REQ_A,  hit(B) = 1 - MISS(pinA) / REQ_B,
REQ_X = workgroups * K-iterations * (tile bytes of X) / 128 B (one TCC request per 128 B line,
checked against TCC_REQ of the full kernel). Misses of the pinned operand (one tile per XCD) and of
the C stores are ignored; both are small next to the K loop's reads.

Usage: python bench/l2_split_analyze.py <rocprof_out_dir> <dispatch_run_dir> <out_dir>
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from gemm_baseline import SHAPES  # noqa: E402
from l2_analyze import predict  # noqa: E402

LINE = 128
ELEM = 2  # fp16
THREADS_PER_WARP = 64


def read_counters(prof_dir):
    files = glob.glob(os.path.join(prof_dir, "**", "*counter_collection.csv"), recursive=True)
    if not files:
        sys.exit(f"no *counter_collection.csv under {prof_dir}")
    out = {}
    for path in files:
        with open(path) as f:
            for row in csv.DictReader(f):
                r = {k.lower(): v for k, v in row.items()}
                kn = r["kernel_name"]
                var = next((v for v in ("full", "pinA", "pinB") if f"matmul_{v}_kernel" in kn), None)
                if var is None:
                    continue
                d = out.setdefault((path, int(r["dispatch_id"])), {"grid": int(r["grid_size"]), "var": var})
                d[r["counter_name"]] = d.get(r["counter_name"], 0.0) + float(r["counter_value"])
                for t in ("start_timestamp", "end_timestamp"):
                    if r.get(t):
                        d[t] = int(r[t])
    return [out[k] for k in sorted(out)]


def main():
    prof_dir, disp_dir, out_dir = sys.argv[1:4]
    ds = read_counters(prof_dir)
    rows = []
    for name, M, N, K, bm, bn, bk, warps in SHAPES:
        npm, npn, kit = -(-M // bm), -(-N // bn), -(-K // bk)
        grid = npm * npn * warps * THREADS_PER_WARP
        req_a = npm * npn * kit * bm * bk * ELEM / LINE
        req_b = npm * npn * kit * bk * bn * ELEM / LINE
        med = {}
        for var in ("full", "pinA", "pinB"):
            runs = [d for d in ds if d["grid"] == grid and d["var"] == var][1:]
            if not runs:
                sys.exit(f"{name}/{var}: no profiled dispatches")
            med[var] = {c: float(np.median([d.get(c, np.nan) for d in runs]))
                        for c in ("TCC_HIT_sum", "TCC_MISS_sum", "TCC_REQ_sum")}
            ts = [d["end_timestamp"] - d["start_timestamp"] for d in runs if "start_timestamp" in d]
            med[var]["ms"] = float(np.median(ts)) / 1e6 if ts else float("nan")
        pred = predict(np.load(os.path.join(disp_dir, f"{name}.npy")), npm, npn, bm * bk, bk * bn)
        f = med["full"]
        rows.append({
            "shape": name,
            "hit_A": 1 - med["pinB"]["TCC_MISS_sum"] / req_a, "pred_A": pred["concurrent"]["A"],
            "hit_B": 1 - med["pinA"]["TCC_MISS_sum"] / req_b, "pred_B": pred["concurrent"]["B"],
            "hit_full": f["TCC_HIT_sum"] / (f["TCC_HIT_sum"] + f["TCC_MISS_sum"]),
            # Consistency: misses of the two variants should add up to the full kernel's.
            "miss_sum_over_full": (med["pinA"]["TCC_MISS_sum"] + med["pinB"]["TCC_MISS_sum"]) / f["TCC_MISS_sum"],
            "req_full_over_expected": f["TCC_REQ_sum"] / (req_a + req_b),
            "ms_full": f["ms"], "ms_pinB": med["pinB"]["ms"], "ms_pinA": med["pinA"]["ms"],
            "raw": med,
        })
    os.makedirs(out_dir, exist_ok=True)
    json.dump(rows, open(os.path.join(out_dir, "l2_split.json"), "w"), indent=1)
    cols = ["shape", "hit_A", "pred_A", "hit_B", "pred_B", "hit_full", "miss_sum_over_full",
            "req_full_over_expected", "ms_full", "ms_pinB", "ms_pinA"]
    lines = ["\t".join(cols)] + ["\t".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c])
                                           for c in cols) for r in rows]
    open(os.path.join(out_dir, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
