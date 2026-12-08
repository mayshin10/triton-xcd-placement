#!/bin/bash
# Compile-time and code-size cost of the XCD-placement pass, gfx942 compile only (CPU node, no GPU).
#   sbatch --account=def-aamodt jobs/24_compile_time.sbatch
#SBATCH --job-name=compile-time
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
source scripts/env.sh
module load apptainer/1.4.5
RUN=results/xcd_pass/ctime-$(date +%Y%m%d)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache
export APPTAINERENV_OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
apptainer exec -e -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -euo pipefail
  source scripts/env.sh
  python bench/compile_time_xcd.py --out $RUN
"
echo "results in $RUN"
