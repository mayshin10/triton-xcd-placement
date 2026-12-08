#!/bin/bash
# Runs inside the rocm/pytorch container: incremental rebuild of Triton (libtriton.so + triton-opt)
# after compiler changes, then the XCD-placement lit test.
set -euo pipefail
source "$(dirname "$0")/env.sh"
BUILD=$TRITON_SRC/build/cmake.linux-x86_64-cpython-3.12
LLVM_BIN=$(ls -d $TRITON_HOME/.triton/llvm/llvm-*/bin | head -1)
export PATH=$VENV/bin:$PATH

time cmake --build "$BUILD" -j "${MAX_JOBS:-8}"

T=$TRITON_SRC/test/TritonGPU/amd/amd-xcd-placement.mlir
OPT=$BUILD/bin/triton-opt
echo "== lit: $T"
$OPT "$T" -split-input-file -tritonamdgpu-xcd-placement="num-xcds=6" 2>$PROJ/logs/xcd_remarks.txt \
    | $LLVM_BIN/FileCheck "$T"
$OPT "$T" -split-input-file -tritonamdgpu-xcd-placement="num-xcds=6 mode=analyze" 2>/dev/null \
    | $LLVM_BIN/FileCheck "$T" --check-prefix=ANALYZE
echo "== lit PASSED"
