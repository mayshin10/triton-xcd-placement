"""L2 hit rate and reads beyond L2 for the best config of every variant in an eval_xcd_placement.py run.

  run     : python bench/profile_xcd_placement.py run <eval dir>      (under rocprofv3, see jobs/19)
            launches the best config of each (workload, variant) 3 times, in the order of
            <eval dir>/profile_order.json
  analyze : python bench/profile_xcd_placement.py analyze <eval dir> <rocprof dir>
            matches dispatches by order, drops the first of each config, writes <eval dir>/l2_counters.txt
TCC_EA0_RDREQ counts L2 read requests sent to the data fabric (Infinity Cache / HBM).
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
GEMM_VARIANTS = ["stock", "pass", "hand", "hand8"]
DEC_VARIANTS = ["head/vllm/off", "head/vllm/force", "head/vllm/auto", "head/inner/off", "head/inner/auto",
                "head/xcd/off", "packed/-/off"]


def best_rows(path, variants):
    best = {}
    for r in csv.DictReader(open(path)):
        if r.get("ok") == "True" and r.get("ms") and r["variant"] in variants:
            k = (r["workload"], r["variant"])
            if k not in best or float(r["ms"]) < float(best[k]["ms"]):
                best[k] = r
    return [best[k] for k in sorted(best, key=lambda k: (k[0], variants.index(k[1])))]


def run(evdir):
    import torch
    import triton  # noqa: F401
    sys.path.insert(0, os.path.dirname(__file__))
    from hwinfo import device_info
    from exp_explore import WORKLOADS
    from exp_gqa_decode import SHAPES
    from eval_xcd_placement import GEMM_VARIANTS as GV, gemm_launch, dec_launch
    nx = int(device_info()["num_xcd"])
    order = []
    gemm = {w[0]: w for part in WORKLOADS for w in part}
    for part in ("gemm0", "gemm1"):
        p = os.path.join(evdir, f"eval_{part}.csv")
        if not os.path.exists(p):
            continue
        for r in best_rows(p, GEMM_VARIANTS):
            _, M, N, K = gemm[r["workload"]]
            a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
            b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.1
            c = torch.empty((M, N), device="cuda", dtype=torch.float16)
            bm = int(r["tile"].split("x")[0])
            tile = (bm, bm, 64, 8)
            remap, nx_over, mode = GV[r["variant"]]
            for _ in range(DISPATCHES):
                gemm_launch(a, b, c, tile, int(r["group"]), remap, nx_over or nx, mode)
            torch.cuda.synchronize()
            order.append({"kind": "gemm", "workload": r["workload"], "variant": r["variant"], "ms": r["ms"]})
    p = os.path.join(evdir, "eval_decode.csv")
    if os.path.exists(p):
        shapes = {s[0]: s for s in SHAPES}
        for r in best_rows(p, DEC_VARIANTS):
            _, B, HQ, HKV, S, D = shapes[r["workload"]]
            q = torch.randn(B, HQ, D, device="cuda", dtype=torch.float16)
            k = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.float16)
            v = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.float16)
            out = torch.empty_like(q)
            kind, ordr, mode = r["variant"].split("/")
            for _ in range(DISPATCHES):
                dec_launch(q, k, v, out, kind, ordr, mode, int(r["splits"]), int(r["block_n"]), nx)
            torch.cuda.synchronize()
            order.append({"kind": "decode", "workload": r["workload"], "variant": r["variant"], "ms": r["ms"]})
    json.dump(order, open(os.path.join(evdir, "profile_order.json"), "w"), indent=1)


def analyze(evdir, prof):
    order = json.load(open(os.path.join(evdir, "profile_order.json")))
    names = {"gemm": ("kern",), "decode": ("head_kernel", "packed_kernel")}
    rows = defaultdict(dict)
    for path in glob.glob(os.path.join(prof, "**", "*counter_collection.csv"), recursive=True):
        for r in csv.DictReader(open(path)):
            r = {k.lower(): v for k, v in r.items()}
            kn = r["kernel_name"]
            if kn.startswith("kern") or "head_kernel" in kn or "packed_kernel" in kn:
                d = rows[int(r["dispatch_id"])]
                d["name"] = kn
                d[r["counter_name"]] = d.get(r["counter_name"], 0.0) + float(r["counter_value"])
    ds = [rows[k] for k in sorted(rows)]
    if len(ds) != DISPATCHES * len(order):
        sys.exit(f"{len(ds)} profiled dispatches, expected {DISPATCHES * len(order)}")
    lines = ["kind\tworkload\tvariant\tms\tl2_hit\tfabric_rdreq_M"]
    for i, o in enumerate(order):
        runs = ds[i * DISPATCHES + 1:(i + 1) * DISPATCHES]
        assert all(any(n in d["name"] for n in names[o["kind"]]) for d in runs), (o, [d["name"] for d in runs])
        hit = statistics.median(d["TCC_HIT_sum"] / (d["TCC_HIT_sum"] + d["TCC_MISS_sum"]) for d in runs)
        rd = statistics.median(d.get("TCC_EA0_RDREQ_sum", math.nan) for d in runs)
        lines.append(f"{o['kind']}\t{o['workload']}\t{o['variant']}\t{float(o['ms']):.3f}\t{hit:.3f}\t{rd / 1e6:.2f}")
    open(os.path.join(evdir, "l2_counters.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        analyze(sys.argv[2], sys.argv[3])
