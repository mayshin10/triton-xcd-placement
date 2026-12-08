#!/bin/bash
# Dispatch order of 2-D/3-D grids (XCD id per program). 1 MI300A, < 1 min.
#   sbatch --account=rrg-aamodt jobs/20_dispatch_2d.sbatch
#SBATCH --job-name=dispatch_2d
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=mi300a:1
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/slurm/%x-%j.out
set -uo pipefail
source scripts/env.sh
module load apptainer/1.4.5 2>/dev/null
command -v apptainer >/dev/null || export PATH=/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/apptainer/1.4.5/bin:$PATH
RUN=results/dispatch_2d/$(date +%Y%m%d)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache
apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  source scripts/env.sh
  python bench/dispatch_2d.py --out $RUN
"
