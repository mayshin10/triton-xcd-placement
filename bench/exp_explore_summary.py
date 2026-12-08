"""Summarize exp_explore CSVs: per workload, best baseline vs. best of each technique.

baseline : remap=0, stream=none, best over tiles and GROUP_SIZE_M (an autotuned stock kernel)
remap    : remap=1, stream=none, best over tiles and groups
remap+st : remap=1, best over tiles, groups and stream in {A, B}
Also: torch.matmul time, gain over the stock config (128 tile, g4), and spread = max/min over rounds.

Usage: python bench/exp_explore_summary.py <run_dir>
"""
import csv
import glob
import math
import os
import sys


def best(rs):
    rs = [r for r in rs if r["ok"] == "True" and not math.isnan(float(r["ms"]))]
    return min(rs, key=lambda r: float(r["ms"])) if rs else None


def desc(r):
    return f"{float(r['ms']):.3f}({r['tile'].split('x')[0]},g{r['group']},{r['stream']})"


def main():
    run = sys.argv[1]
    rows = []
    for p in sorted(glob.glob(os.path.join(run, "explore_part*.csv"))):
        rows += list(csv.DictReader(open(p)))
    lines = ["workload\ttorch_ms\tbaseline\tremap\tremap+stream\tgain_remap\tgain_best\tvs_torch\tvs_stock\tspread\tall_ok"]
    gains = []
    for wl in dict.fromkeys(r["workload"] for r in rows):
        rs = [r for r in rows if r["workload"] == wl and not r["tag"]]
        b0 = best([r for r in rs if r["remap"] == "0"])
        b1 = best([r for r in rs if r["remap"] == "1" and r["stream"] == "none"])
        b2 = best([r for r in rs if r["remap"] == "1"])
        t = float(rs[0]["torch_ms"])
        g1, g2 = float(b0["ms"]) / float(b1["ms"]), float(b0["ms"]) / float(b2["ms"])
        gains.append(g2)
        stock = next(r for r in rs if r["tile"].startswith("128x") and r["group"] == "4" and r["remap"] == "0")
        spread = max(float(r["ms_max"]) / float(r["ms_min"]) for r in (b0, b2))
        lines.append(f"{wl}\t{t:.3f}\t{desc(b0)}\t{desc(b1)}\t{desc(b2)}\t{g1:.3f}\t{g2:.3f}\t"
                     f"{t / float(b2['ms']):.2f}\t{float(stock['ms']) / float(b2['ms']):.2f}\t{spread:.2f}\t{all(r['ok'] == 'True' for r in rs if r.get('error') == '')}")
    lines.append(f"geomean gain_best: {math.exp(sum(map(math.log, gains)) / len(gains)):.3f}")
    nt = [r["nt_in_isa"] for r in rows if r.get("nt_in_isa")]
    lines.append(f"nt bit found in ISA for streaming loads: {nt}")
    open(os.path.join(run, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
