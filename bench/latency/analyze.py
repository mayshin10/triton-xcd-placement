"""Summaries for the latency job (jobs/08_latency_loaded.sbatch).

1. per_xcd.txt  : per XCD and footprint, percentiles of per-load cycles (pchase_xcd output) and a
                  coarse histogram, to see XCD-to-XCD differences and multi-modal (local/remote) latency.
2. loaded.txt   : average read latency from hardware counters, unloaded (pchase dispatches) vs. under
                  the stock GEMM (l2_run.py dispatches):
                    L1->L2   = TCP_TCC_READ_REQ_LATENCY_sum / TCP_TCC_READ_REQ_sum
                    L2->EA   = TCC_EA0_RDREQ_LEVEL_sum / TCC_EA0_RDREQ_sum  (L2 miss -> MALL/HBM)
                  plus each GEMM's time per K iteration (dispatch probe) for comparison.

Usage: python bench/latency/analyze.py <run_dir> <dispatch_run_dir>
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

CLK_GHZ = 2.1  # shader clock measured by pchase (clock_mhz column)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def per_xcd(run):
    data = defaultdict(list)
    with open(os.path.join(run, "pchase_xcd.csv")) as f:
        for r in csv.DictReader(f):
            data[(int(r["footprint_bytes"]), int(r["xcd"]))].append(int(r["cycles"]))
    lines = ["footprint\txcd\tn\tp10\tp50\tp90\tp99\tmean_ns\thistogram(cycles: count)"]
    for (fp, x), v in sorted(data.items()):
        lo, hi = pct(v, 1), pct(v, 99)
        width = max(1, (hi - lo) // 8)
        hist = defaultdict(int)
        for c in v:
            hist[lo + (min(c, hi) - lo) // width * width] += 1
        h = " ".join(f"{k}:{n}" for k, n in sorted(hist.items()))
        lines.append(f"{fp >> 20}MB\t{x}\t{len(v)}\t{pct(v, 10)}\t{pct(v, 50)}\t{pct(v, 90)}\t{pct(v, 99)}\t"
                     f"{statistics.mean(v) / CLK_GHZ:.1f}\t{h}")
    return lines


def read_counters(prof_dir, name_filter):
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


def ratio(d, num, den):
    return d[num] / d[den] if d.get(den) and num in d else float("nan")


def loaded(run, disp):
    out = ["== unloaded: pointer chase (one chase dispatch per footprint, in pchase.hip order) =="]
    sizes_kb = [8, 16, 24, 32, 48, 64, 128, 256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 16384, 32768,
                65536, 131072, 196608, 262144, 393216, 524288, 1048576, 2097152]
    for grp in ("tcp", "ea"):
        ds = read_counters(os.path.join(run, f"prof_pchase_{grp}"), "chase")
        for kb, d in zip(sizes_kb, ds):
            if grp == "tcp":
                out.append(f"{kb}KB\tL1->L2 {ratio(d, 'TCP_TCC_READ_REQ_LATENCY_sum', 'TCP_TCC_READ_REQ_sum'):.0f} cyc")
            else:
                out.append(f"{kb}KB\tL2->EA {ratio(d, 'TCC_EA0_RDREQ_LEVEL_sum', 'TCC_EA0_RDREQ_sum'):.0f} cyc "
                           f"(EA reads {d.get('TCC_EA0_RDREQ_sum', 0):.0f})")
    out.append("== loaded: stock GEMM, stages=2 (median over profiled runs, warm-up dropped) ==")
    out.append("shape\tL1->L2_cyc\tL2->EA_cyc\tK_iter_us\tK_iter_cyc")
    for name, M, N, K, bm, bn, bk, warps in SHAPES:
        grid = -(-M // bm) * -(-N // bn) * warps * 64
        vals = {}
        for grp, num, den in (("tcp", "TCP_TCC_READ_REQ_LATENCY_sum", "TCP_TCC_READ_REQ_sum"),
                              ("ea", "TCC_EA0_RDREQ_LEVEL_sum", "TCC_EA0_RDREQ_sum")):
            ds = [d for d in read_counters(os.path.join(run, f"prof_gemm_{grp}"), "matmul_kernel") if d["grid"] == grid][1:]
            vals[grp] = statistics.median(ratio(d, num, den) for d in ds) if ds else float("nan")
        kit = -(-K // bk)
        disp_rows = json.load(open(os.path.join(disp, "dispatch.json")))["shapes"]
        wg_us = next(r["wg_time_us_median"] for r in disp_rows if r["shape"] == name)
        out.append(f"{name}\t{vals['tcp']:.0f}\t{vals['ea']:.0f}\t{wg_us / kit:.2f}\t{wg_us / kit * CLK_GHZ * 1e3:.0f}")
    return out


def main():
    run, disp = sys.argv[1:3]
    a = per_xcd(run)
    open(os.path.join(run, "per_xcd.txt"), "w").write("\n".join(a) + "\n")
    b = loaded(run, disp)
    open(os.path.join(run, "loaded.txt"), "w").write("\n".join(b) + "\n")
    print("\n".join(a + [""] + b))


if __name__ == "__main__":
    main()
