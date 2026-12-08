# Demo commands, in order: copy and paste one at a time (not a script to run as a whole).
# On u6 (inside the salloc), from ~/compiler.

# 0. Host -> container
source scripts/env.sh
apptainer exec -e --rocm -B /scratch -B "$SLURM_TMPDIR" \
  -B /usr/share/libdrm/amdgpu.ids:/opt/amdgpu/share/libdrm/amdgpu.ids $SIF bash

# 1. Inside the container
rocm-smi --showproductname
source scripts/env.sh                      # prompt must show (venv-triton)
export MLIR_ENABLE_DIAGNOSTICS=remarks     # pass remarks on (show_pass only)

# 2. The pass on unmodified kernels (compile only)
python demo/show_pass.py vecadd 2>&1 | less
python demo/show_pass.py gemm_g4 2>&1 | less
python demo/show_pass.py gqa_decode 2>&1 | less
python demo/show_pass.py fa_prefill_gqa4 2>&1 | less
python demo/show_pass.py spin_lock 2>&1 | grep -E "remark|decision|skip"

unset MLIR_ENABLE_DIAGNOSTICS              # GPU part without remarks

# 3. Correctness (permutation, guard, GEMM/decode vs PyTorch) -> ALL OK
python bench/test_xcd_placement.py --out /tmp/t 2>&1 | tail -30

# 4. Speed: off / placebo / pass / hand (1-2 min)
python demo/bench_demo.py

# 5. Done: leave the container and release the GPU
exit
exit
