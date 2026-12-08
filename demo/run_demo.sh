#!/bin/bash
# Live demo of the XCD-placement pass. Run inside the container:
#   apptainer exec -e [--rocm] $SIF bash demo/run_demo.sh [--gpu]
# Part 1 is compile-only (any node); part 2 needs one MI300A.
set -uo pipefail
source "$(dirname "$0")/../scripts/env.sh"
cd "$PROJ"
export MLIR_ENABLE_DIAGNOSTICS=remarks
for k in gemm_g4 gqa_decode fa_prefill_gqa4 gqa_decode_packed vecadd spin_lock; do
  echo; echo "################ $k ################"
  python demo/show_pass.py "$k" 2>&1 | grep -v "^ *\^$\|note: see current operation\|^\s*$"
done
if [ "${1:-}" = "--gpu" ]; then
  unset MLIR_ENABLE_DIAGNOSTICS   # remarks were shown above; keep the GPU output readable
  echo; echo "################ GPU: bijection + correctness ################"
  python bench/test_xcd_placement.py --out "${TMPDIR:-/tmp}/demo-test"
  echo; echo "################ GPU: speed (off / placebo / pass / hand) ################"
  python demo/bench_demo.py
fi
