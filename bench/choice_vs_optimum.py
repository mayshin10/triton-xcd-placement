"""Was the pass's mapping the measured best among the candidates it chooses from?

Candidates per kernel: identity (off), XCD chunks only (force), chunks + digit reordering (reorder for
GEMM; for decode the pass's own choice in vLLM order). For each eval run, workload and kernel order:
best candidate, the pass's time, and pass/best. Usage: python bench/choice_vs_optimum.py <eval dir>...
"""
import csv
import math
import sys
from collections import defaultdict


def best(path):
    b = defaultdict(lambda: math.inf)
    for r in csv.DictReader(open(path)):
        if r.get("ok") == "True" and r.get("ms"):
            b[(r["workload"], r["variant"])] = min(b[(r["workload"], r["variant"])], float(r["ms"]))
    return b


rows = []
for run in sys.argv[1:]:
    for part, cands, pas in [("gemm0", ["stock", "pass", "reorder"], "pass"),
                             ("gemm1", ["stock", "pass", "reorder"], "pass")]:
        try:
            b = best(f"{run}/eval_{part}.csv")
        except FileNotFoundError:
            continue
        for w in sorted({w for w, _ in b}):
            cs = {c: b[(w, c)] for c in cands if b[(w, c)] < math.inf}
            if len(cs) == len(cands):
                rows.append((run[-8:], "gemm", w, min(cs, key=cs.get), cs[pas] / min(cs.values())))
    b = best(f"{run}/eval_decode.csv")
    for w in sorted({w for w, _ in b}):
        for order in ("vllm", "inner"):
            cs = {m: b[(w, f"head/{order}/{m}")] for m in ("off", "force", "auto")}
            rows.append((run[-8:], f"decode/{order}", w, min(cs, key=cs.get), cs["auto"] / min(cs.values())))
print("run\tkernel\tworkload\tbest_candidate\tpass/best")
for r in rows:
    print(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]:.3f}")
within = [r for r in rows if r[4] <= 1.02]
print(f"pass within 2% of the best candidate: {len(within)}/{len(rows)}; worst {max(r[4] for r in rows):.3f}")
