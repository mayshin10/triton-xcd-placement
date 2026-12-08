#!/bin/bash
# Incremental Triton rebuild after compiler changes + lit test. CPU only.
# Submit: sbatch --account=def-aamodt jobs/14_build_pass.sbatch
#SBATCH --job-name=build-pass
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
source scripts/env.sh
module load apptainer/1.4.5
export APPTAINERENV_MAX_JOBS=$SLURM_CPUS_PER_TASK
apptainer exec -e "$SIF" bash scripts/build_incremental.sh
