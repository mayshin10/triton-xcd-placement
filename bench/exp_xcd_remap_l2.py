"""L2 hit rate per config for experiment 1, from the rocprofv3 run of exp_xcd_remap.py --profile.

Dispatches of matmul_remap_kernel are matched to configs by order (profile_order.json lists them,
each with its dispatch count); the first dispatch of each config (compile/warm-up) is dropped.

Usage: python bench/exp_xcd_remap_l2.py <rocprof_dir> <out_dir>
"""
import csv
import glob
import json
import os
import statistics
import sys
from collections import defaultdict


def main():
    prof, out = sys.argv[1:3]
    order = json.load(open(os.path.join(out, "profile_order.json")))
    rows = defaultdict(dict)
    for path in glob.glob(os.path.join(prof, "**", "*counter_collection.csv"), recursive=True):
        for r in csv.DictReader(open(path)):
            r = {k.lower(): v for k, v in r.items()}
            if "matmul_remap_kernel" in r["kernel_name"]:
                d = rows[int(r["dispatch_id"])]
                d[r["counter_name"]] = d.get(r["counter_name"], 0.0) + float(r["counter_value"])
    ds = [rows[k] for k in sorted(rows)]
    expect = sum(o["dispatches"] for o in order)
    if len(ds) != expect:
        sys.exit(f"{len(ds)} profiled dispatches, expected {expect}")
    lines = ["shape\tremap\tgroup\tl2_hit\tTCC_MISS"]
    i = 0
    for o in order:
        runs = ds[i + 1:i + o["dispatches"]]
        i += o["dispatches"]
        hit = statistics.median(d["TCC_HIT_sum"] / (d["TCC_HIT_sum"] + d["TCC_MISS_sum"]) for d in runs)
        miss = statistics.median(d["TCC_MISS_sum"] for d in runs)
        lines.append(f"{o['shape']}\t{o['remap']}\t{o['group']}\t{hit:.3f}\t{miss:.0f}")
    open(os.path.join(out, "l2_hit.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
