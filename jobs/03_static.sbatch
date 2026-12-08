#!/bin/bash
# Compile-only stock-Triton baseline for gfx942 on a CPU node (no GPU needed).
# Submit: sbatch --account=def-aamodt jobs/03_static.sbatch
#SBATCH --job-name=gemm-static
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
source scripts/env.sh
module load apptainer/1.4.5

RUN=results/static/$(date +%Y%m%d-%H%M)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache
apptainer exec -e -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -euo pipefail
  source scripts/env.sh
  python bench/gemm_compile_static.py --out $RUN
"
echo "results in $RUN"
