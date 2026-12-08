"""L2 / fabric / MALL counters for flash-attention prefill, pass off vs. auto (best config of each).

  run     : python bench/profile_fa.py run <fa dir>            (under rocprofv3)
  analyze : python bench/profile_fa.py analyze <fa dir> <rocprof dir>
Counters: TCC_HIT/MISS (L2), TCC_EA0_RDREQ (L2 reads to the fabric), MALL hits via
TCC_EA0_RDREQ_DRAM (reads that went on to DRAM).
"""
import csv
import glob
import json
import math
import os
import statistics
import sys
from collections import defaultdict

DISPATCHES = 3


def best_cfgs(fadir):
    best = {}
    for r in csv.DictReader(open(os.path.join(fadir, "eval_fa.csv"))):
        if r.get("ok") == "True" and r.get("ms") and r["variant"] in ("off", "auto"):
            k = (r["workload"], r["variant"])
            if k not in best or float(r["ms"]) < float(best[k]["ms"]):
                best[k] = r
    return [best[k] for k in sorted(best)]


def run(fadir):
    import torch
    sys.path.insert(0, os.path.dirname(__file__))
    from eval_fa_prefill import SHAPES, launch
    shapes = {s[0]: s for s in SHAPES}
    order = []
    for r in best_cfgs(fadir):
        _, B, HQ, HKV, S, D = shapes[r["workload"]]
        q = torch.randn(B, HQ, S, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.float16)
        o = torch.empty_like(q)
        for _ in range(DISPATCHES):
            launch(q, k, v, o, int(r["block_m"]), int(r["block_n"]), int(r["warps"]), r["variant"])
        torch.cuda.synchronize()
        order.append({"workload": r["workload"], "variant": r["variant"], "ms": r["ms"]})
    json.dump(order, open(os.path.join(fadir, "profile_order.json"), "w"), indent=1)


def analyze(fadir, prof):
    order = json.load(open(os.path.join(fadir, "profile_order.json")))
    rows = defaultdict(dict)
    for path in glob.glob(os.path.join(prof, "**", "*counter_collection.csv"), recursive=True):
        for r in csv.DictReader(open(path)):
            r = {k.lower(): v for k, v in r.items()}
            if "fa_fwd" in r["kernel_name"]:
                d = rows[int(r["dispatch_id"])]
                d[r["counter_name"]] = d.get(r["counter_name"], 0.0) + float(r["counter_value"])
    ds = [rows[k] for k in sorted(rows)]
    if len(ds) != DISPATCHES * len(order):
        sys.exit(f"{len(ds)} dispatches, expected {DISPATCHES * len(order)}")
    lines = ["workload\tvariant\tms\tl2_hit\tfabric_rd_M\tdram_rd_M"]
    for i, o in enumerate(order):
        runs = ds[i * DISPATCHES + 1:(i + 1) * DISPATCHES]
        hit = statistics.median(d["TCC_HIT_sum"] / (d["TCC_HIT_sum"] + d["TCC_MISS_sum"]) for d in runs)
        rd = statistics.median(d.get("TCC_EA0_RDREQ_sum", math.nan) for d in runs)
        dram = statistics.median(d.get("TCC_EA0_RDREQ_DRAM_sum", math.nan) for d in runs)
        lines.append(f"{o['workload']}\t{o['variant']}\t{float(o['ms']):.3f}\t{hit:.3f}\t{rd / 1e6:.2f}\t{dram / 1e6:.2f}")
    open(os.path.join(fadir, "fa_counters.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        analyze(sys.argv[2], sys.argv[3])
