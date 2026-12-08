#!/bin/bash
# Compile-only check of the XCD-placement pass for gfx942 on a CPU node (no GPU).
#   sbatch --account=def-aamodt jobs/16_compile_pass.sbatch
#SBATCH --job-name=compile-pass
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
source scripts/env.sh
module load apptainer/1.4.5
RUN=results/xcd_pass/compile-$(date +%Y%m%d-%H%M)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache
apptainer exec -e -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -euo pipefail
  source scripts/env.sh
  python bench/compile_xcd_placement.py --out $RUN
"
echo "results in $RUN"
