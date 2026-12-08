"""Average VMEM instruction latency seen by waves, from SQ counters (Little's law).

  VmemLatency = reduce(accumulate(SQ_INST_LEVEL_VMEM, HIGH_RES), sum) / reduce(SQ_INSTS_VMEM, sum)
(rocprofv3 derived counter, cycles; SQ_INST_LEVEL_VMEM = VMEM instructions in flight). The pointer chase is the calibration: its
latency is known from pchase.hip (cycles_per_load), so the ratio printed for it shows whether the
counter units/scaling are right before trusting the GEMM numbers.

Usage: python bench/latency/analyze_vmem.py <run_dir> <dispatch_run_dir> <pchase_csv_with_known_cycles>
"""
import csv
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gemm_baseline import SHAPES  # noqa: E402

CLK_GHZ = 2.1


def read(prof_dir, name_filter):
    rows = defaultdict(dict)
    for path in glob.glob(os.path.join(prof_dir, "**", "*counter_collection.csv"), recursive=True):
        with open(path) as f:
            for r in csv.DictReader(f):
                r = {k.lower(): v for k, v in r.items()}
                if name_filter not in r["kernel_name"]:
                    continue
                d = rows[(path, int(r["dispatch_id"]))]
                d["grid"] = int(r["grid_size"])
                d[r["counter_name"]] = d.get(r["counter_name"], 0.0) + float(r["counter_value"])
    return [rows[k] for k in sorted(rows)]


def main():
    run, disp, known_csv = sys.argv[1:4]
    known = [(int(r["footprint_bytes"]), float(r["cycles_per_load"])) for r in csv.DictReader(open(known_csv))]
    ch = read(os.path.join(run, "prof_pchase"), "chase")
    out = ["== calibration: pointer chase (known latency from pchase.hip) ==",
           "footprint\tknown_cyc\tVmemLatency_cyc\tratio"]
    for (fp, k), d in zip(known, ch):
        lat = d.get("VmemLatency", float("nan"))
        out.append(f"{fp >> 10}KB\t{k:.0f}\t{lat:.0f}\t{lat / k:.2f}")
    out += ["== stock GEMM, stages=2 (median over profiled runs, warm-up dropped) ==",
            "shape\tvmem_lat_cyc\tvmem_lat_us\tK_iter_cyc\tlat/K_iter"]
    disp_rows = {r["shape"]: r for r in json.load(open(os.path.join(disp, "dispatch.json")))["shapes"]}
    gm = read(os.path.join(run, "prof_gemm"), "matmul_kernel")
    for name, M, N, K, bm, bn, bk, warps in SHAPES:
        grid = -(-M // bm) * -(-N // bn) * warps * 64
        v = [d["VmemLatency"] for d in gm if d["grid"] == grid and "VmemLatency" in d][1:]
        if not v:
            out.append(f"{name}\tmissing")
            continue
        lat = statistics.median(v)
        kit_cyc = disp_rows[name]["wg_time_us_median"] / -(-K // bk) * CLK_GHZ * 1e3
        out.append(f"{name}\t{lat:.0f}\t{lat / CLK_GHZ / 1e3:.2f}\t{kit_cyc:.0f}\t{lat / kit_cyc:.2f}")
    open(os.path.join(run, "vmem_latency.txt"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
