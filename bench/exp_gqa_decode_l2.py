"""L2 counters for the best config of each GQA decode variant (rocprofv3 run of exp_gqa_decode.py --profile).

Stage-1 dispatches (head_kernel / packed_kernel) are matched to configs by order (profile_order.json, 3
dispatches each); the first of each config (compile/warm-up) is dropped. TCC_EA0_RDREQ counts L2 read
requests sent to the data fabric (Infinity Cache / HBM).

Usage: python bench/exp_gqa_decode_l2.py <rocprof_dir> <out_dir>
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
            if "head_kernel" in r["kernel_name"] or "packed_kernel" in r["kernel_name"]:
                d = rows[int(r["dispatch_id"])]
                d[r["counter_name"]] = d.get(r["counter_name"], 0.0) + float(r["counter_value"])
    ds = [rows[k] for k in sorted(rows)]
    expect = sum(o["dispatches"] for o in order)
    if len(ds) != expect:
        sys.exit(f"{len(ds)} profiled dispatches, expected {expect}")
    lines = ["shape\tvariant\torder\tl2_hit\tfabric_rdreq_M"]
    i = 0
    for o in order:
        runs = ds[i + 1:i + o["dispatches"]]
        i += o["dispatches"]
        hit = statistics.median(d["TCC_HIT_sum"] / (d["TCC_HIT_sum"] + d["TCC_MISS_sum"]) for d in runs)
        rd = statistics.median(d.get("TCC_EA0_RDREQ_sum", float("nan")) for d in runs)
        lines.append(f"{o['shape']}\t{o['variant']}\t{o['order']}\t{hit:.3f}\t{rd / 1e6:.1f}")
    open(os.path.join(out, "l2.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
