"""Compile-time and code-size cost of the XCD-placement pass (gfx942, no GPU needed).

For every kernel of compile_xcd_placement.CASES, compiles with xcd_placement=off and =auto (num_xcds=6),
cache bypassed (TRITON_ALWAYS_COMPILE), in ROUNDS shuffled interleaved rounds, and reports the median
end-to-end triton.compile time. TIMING_ROUNDS further rounds run with MLIR_ENABLE_TIMING=1 to read the
wall time of the pass itself and of all MLIR passes. Code size: AMDGCN instruction count, .text bytes of
the code object, VGPR/SGPR counts.

Usage: python bench/compile_time_xcd.py --out <dir> [--rounds 7] [--timing-rounds 3]
"""
import argparse
import json
import os
import random
import re
import statistics
import sys
import tempfile
import time

import triton
from triton import knobs
from triton.compiler import ASTSource

sys.path.insert(0, os.path.dirname(__file__))
from compile_xcd_placement import CASES, TARGET, field  # noqa: E402

MODES = ("off", "auto")


def compile_once(case, mode):
    name, fn, sig, cx, opts = case
    src = ASTSource(fn, sig, constexprs=cx)
    t0 = time.perf_counter()
    k = triton.compile(src, target=TARGET, options=dict(opts, xcd_placement=mode, num_xcds=6))
    return time.perf_counter() - t0, k


def code_size(k):
    isa = k.asm["amdgcn"]
    # Instruction lines: indented mnemonic, not a directive or label.
    n_inst = sum(1 for l in isa.splitlines() if re.match(r"^\s+[a-z][a-z0-9_]*(\s|$)", l))
    text = None
    try:
        from elftools.elf.elffile import ELFFile
        import io
        sec = ELFFile(io.BytesIO(k.asm["hsaco"])).get_section_by_name(".text")
        text = sec.data_size if sec else None
    except Exception:
        pass
    return dict(inst=n_inst, text_bytes=text, hsaco_bytes=len(k.asm["hsaco"]),
                vgpr=field(isa, "vgpr_count"), sgpr=field(isa, "sgpr_count"))


def timed_with_mlir(case, mode):
    """Compile with MLIR_ENABLE_TIMING=1, capturing the C++ stderr (fd 2)."""
    os.environ["MLIR_ENABLE_TIMING"] = "1"
    tmp = tempfile.TemporaryFile(mode="w+")
    saved = os.dup(2)
    sys.stderr.flush()
    os.dup2(tmp.fileno(), 2)
    try:
        compile_once(case, mode)
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)
        del os.environ["MLIR_ENABLE_TIMING"]
    tmp.seek(0)
    txt = tmp.read()
    # Lines look like "  0.0012 (  0.1%)  TritonAMDGPUXCDPlacement"; one report per pass-manager run.
    pass_s, total_s = 0.0, 0.0
    for l in txt.splitlines():
        m = re.match(r"\s*([0-9.]+)\s+\(\s*[0-9.]+%\)\s+(.*\S)\s*$", l)
        if not m:
            continue
        t, what = float(m.group(1)), m.group(2)
        if "XCDPlacement" in what:
            pass_s += t
        elif what == "Total":
            total_s += t
    return pass_s, total_s, txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--timing-rounds", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    knobs.compilation.always_compile = True
    random.seed(0)

    jobs = [(c, m) for c in CASES for m in MODES]
    size, wall = {}, {}
    for c, m in jobs:  # warm-up (imports, LLVM init) and code size
        _, k = compile_once(c, m)
        size[(c[0], m)] = code_size(k)
    for r in range(args.rounds):
        random.shuffle(jobs)
        for c, m in jobs:
            t, _ = compile_once(c, m)
            wall.setdefault((c[0], m), []).append(t)
        print(f"round {r} done", flush=True)

    pass_t, mlir_t = {}, {}
    sample = None
    for r in range(args.timing_rounds):
        random.shuffle(jobs)
        for c, m in jobs:
            p, tot, txt = timed_with_mlir(c, m)
            pass_t.setdefault((c[0], m), []).append(p)
            mlir_t.setdefault((c[0], m), []).append(tot)
            if sample is None and m == "auto" and c[0] == "gemm_g4":
                sample = txt
    with open(os.path.join(args.out, "mlir_timing_gemm_g4_auto.txt"), "w") as f:
        f.write(sample or "")

    rows = []
    for c in CASES:
        n = c[0]
        row = {"kernel": n}
        for m in MODES:
            row[f"compile_ms_{m}"] = 1e3 * statistics.median(wall[(n, m)])
            row[f"compile_ms_{m}_all"] = [round(1e3 * x, 2) for x in wall[(n, m)]]
            row[f"mlir_ms_{m}"] = 1e3 * statistics.median(mlir_t[(n, m)])
            row[f"pass_ms_{m}"] = 1e3 * statistics.median(pass_t[(n, m)])
            row.update({f"{k}_{m}": v for k, v in size[(n, m)].items()})
        rows.append(row)
    json.dump(rows, open(os.path.join(args.out, "compile_time.json"), "w"), indent=1)

    hdr = (f"{'kernel':17s} {'off ms':>8s} {'auto ms':>8s} {'ratio':>6s} {'pass ms':>8s} {'pass%':>6s} "
           f"{'inst off':>8s} {'inst auto':>9s} {'d_inst':>6s} {'vgpr':>9s} {'sgpr':>9s}")
    lines = [hdr]
    ratios, fracs = [], []
    for r in rows:
        ratio = r["compile_ms_auto"] / r["compile_ms_off"]
        frac = r["pass_ms_auto"] / r["compile_ms_auto"]
        ratios.append(ratio)
        fracs.append(frac)
        lines.append(f"{r['kernel']:17s} {r['compile_ms_off']:8.1f} {r['compile_ms_auto']:8.1f} {ratio:6.3f} "
                     f"{r['pass_ms_auto']:8.3f} {100 * frac:5.2f}% {r['inst_off']:8d} {r['inst_auto']:9d} "
                     f"{r['inst_auto'] - r['inst_off']:+6d} {r['vgpr_off']:>4}/{r['vgpr_auto']:<4} "
                     f"{r['sgpr_off']:>4}/{r['sgpr_auto']:<4}")
    geo = statistics.geometric_mean(ratios)
    lines.append(f"geomean compile-time ratio auto/off: {geo:.3f}; pass share of compile time: "
                 f"{100 * min(fracs):.2f}-{100 * max(fracs):.2f}%")
    spread = max(max(r[f"compile_ms_{m}_all"]) / min(r[f"compile_ms_{m}_all"]) for r in rows for m in MODES)
    lines.append(f"max/min over rounds of one config (noise): up to {spread:.3f}x; rounds={args.rounds}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
