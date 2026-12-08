"""Figures for the XCD-placement evaluation (from eval_xcd_placement.py CSVs).

  fig_gemm.pdf   : speedup over the best tuned stock GEMM, per workload: pass, hand (X from device), hand8
  fig_decode.pdf : speedup over the best stock head order, per GQA decode shape: pass on the vLLM order,
                   pass on the head-inner order, hand-written placement, head-packed kernel
Also writes table_gemm.csv / table_decode.csv with the best time of every variant.

Usage: python bench/plot_xcd_placement.py <eval run dir>
"""
import csv
import math
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical palette (slots 1-4, light mode); identity is also in the legend and tables.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, GRID = "#333333", "#d9d9d9"


def best_ms(path):
    best = defaultdict(lambda: math.inf)
    for r in csv.DictReader(open(path)):
        if r.get("ok") == "True" and r.get("ms"):
            k = (r["workload"], r["variant"])
            best[k] = min(best[k], float(r["ms"]))
    return best


def bars(ax, workloads, series, base):
    n = len(series)
    width = 0.8 / n
    for i, (label, variant) in enumerate(series):
        xs, ys = [], []
        for j, w in enumerate(workloads):
            t = variant(w)
            if t < math.inf:
                xs.append(j - 0.4 + (i + 0.5) * width)
                ys.append(base[w] / t)
        ax.bar(xs, [y - 1 for y in ys], bottom=1, width=width * 0.85, color=COLORS[i], label=label)
    ax.axhline(1.0, color=INK, lw=1)
    ax.set_xticks(range(len(workloads)))
    ax.set_xticklabels(workloads, rotation=30, ha="right", fontsize=8, color=INK)
    ax.tick_params(axis="y", labelsize=8, colors=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=n, loc="upper center", bbox_to_anchor=(0.5, 1.13))


def geomean(xs):
    xs = [x for x in xs if x < math.inf and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def main():
    run = sys.argv[1]
    out = []
    # GEMM
    best = {}
    for part in ("gemm0", "gemm1"):
        p = os.path.join(run, f"eval_{part}.csv")
        if os.path.exists(p):
            best.update(best_ms(p))
    if best:
        ws = sorted({w for w, _ in best}, key=lambda w: [k for k, _ in best].index(w))
        base = {w: best[(w, "stock")] for w in ws}
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        series = [("pass", lambda w: best[(w, "pass")]), ("hand (X=6)", lambda w: best[(w, "hand")]),
                  ("hand (X=8)", lambda w: best[(w, "hand8")])]
        bars(ax, ws, series, base)
        ax.set_ylabel("speedup over tuned stock", fontsize=8, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(run, "fig_gemm.pdf"))
        fig.savefig(os.path.join(run, "fig_gemm.png"), dpi=200)
        with open(os.path.join(run, "table_gemm.csv"), "w") as f:
            f.write("workload,stock_ms,pass_ms,hand_ms,hand8_ms,pass_speedup,hand_speedup,hand8_speedup\n")
            for w in ws:
                b = [best[(w, v)] for v in ("stock", "pass", "hand", "hand8")]
                f.write(f"{w},{b[0]:.4f},{b[1]:.4f},{b[2]:.4f},{b[3]:.4f},"
                        f"{b[0] / b[1]:.3f},{b[0] / b[2]:.3f},{b[0] / b[3]:.3f}\n")
        for v in ("pass", "hand", "hand8"):
            out.append(f"GEMM geomean {v}: {geomean([base[w] / best[(w, v)] for w in ws]):.3f}, "
                       f"min {min(base[w] / best[(w, v)] for w in ws):.3f}")
    # decode
    p = os.path.join(run, "eval_decode.csv")
    if os.path.exists(p):
        best = best_ms(p)
        ws = sorted({w for w, _ in best}, key=lambda w: (int(w.split("_")[0][1:]), w))  # by group size
        base = {w: min(best[(w, "head/vllm/off")], best[(w, "head/inner/off")]) for w in ws}
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        series = [("pass, vLLM order", lambda w: best[(w, "head/vllm/auto")]),
                  ("pass, inner order", lambda w: best[(w, "head/inner/auto")]),
                  ("hand-written", lambda w: best[(w, "head/xcd/off")]),
                  ("head-packed", lambda w: best[(w, "packed/-/off")])]
        bars(ax, ws, series, base)
        ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02))
        ax.set_ylabel("speedup over best stock order", fontsize=8, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(run, "fig_decode.pdf"))
        fig.savefig(os.path.join(run, "fig_decode.png"), dpi=200)
        variants = sorted({v for _, v in best})
        with open(os.path.join(run, "table_decode.csv"), "w") as f:
            f.write("workload,best_stock_ms," + ",".join(variants) + "\n")
            for w in ws:
                f.write(f"{w},{base[w]:.4f}," + ",".join(f"{base[w] / best[(w, v)]:.3f}" for v in variants) + "\n")
        for v in variants:
            out.append(f"decode geomean {v}: {geomean([base[w] / best[(w, v)] for w in ws]):.3f}")
    open(os.path.join(run, "summary_figures.txt"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
