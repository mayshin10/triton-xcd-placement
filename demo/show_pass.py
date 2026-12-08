"""Demo: what the XCD-placement pass sees and does for one kernel (compile only, no GPU needed).

Compiles the kernel for gfx942 with the pass off and on, and prints
  1. the pass's remarks (per load: which program_id digits it uses, who shares it) and its decision,
  2. the scalar index computation from program_id before and after the rewrite (TTGIR).

Usage: MLIR_ENABLE_DIAGNOSTICS=remarks python demo/show_pass.py <kernel> [--xcds 6]
       kernels: see bench/compile_xcd_placement.py CASES (gemm_g4, gqa_decode, gqa_decode_headinner, vecadd, ...)
"""
import argparse
import os
import re
import sys

# Remarks are printed only when the pass runs: skip Triton's on-disk cache, or a second run shows none.
os.environ.setdefault("TRITON_ALWAYS_COMPILE", "1")
import triton  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
from compile_xcd_placement import CASES, TARGET  # noqa: E402

LOC = re.compile(r"\s+loc\([^()]*(\([^()]*\))?[^()]*\)")


def index_block(ttgir):
    """Scalar i32 ops from program_id up to the first loop or tensor op that uses them."""
    out, started = [], False
    for line in ttgir.splitlines():
        s = LOC.sub("", line).rstrip()
        if "tt.get_program_id" in s:
            started = True
        if not started:
            continue
        if "scf.for" in s or "tt.func" in s or "tt.return" in s:
            break
        if re.search(r": i32$", s) and "tensor" not in s:
            out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel")
    ap.add_argument("--xcds", type=int, default=6)
    args = ap.parse_args()
    name, fn, sig, cx, opts = next(c for c in CASES if c[0] == args.kernel)
    ks = {}
    for mode in ("off", "auto"):
        if mode == "auto":
            print(f"==== pass remarks ({name}, X={args.xcds}) ====", flush=True)
        ks[mode] = triton.compile(ASTSource(fn, sig, constexprs=cx), target=TARGET,
                                  options=dict(opts, xcd_placement=mode, num_xcds=args.xcds))
    m = re.search(r'amdgpu\.xcd_placement = "([^"]*)"', ks["auto"].asm["ttgir"])
    print(f"\n==== decision ====\n{m.group(1) if m else '-'}")
    for mode in ("off", "auto"):
        print(f"\n==== program_id index computation, pass {mode} ====")
        print("\n".join(index_block(ks[mode].asm["ttgir"])))


if __name__ == "__main__":
    main()
