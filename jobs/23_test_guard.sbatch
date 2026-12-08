#!/bin/bash
#SBATCH --job-name=test_guard
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=mi300a:1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/slurm/%x-%j.out
source scripts/env.sh
module load apptainer/1.4.5 2>/dev/null
command -v apptainer >/dev/null || export PATH=/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/apptainer/1.4.5/bin:$PATH
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache
apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "source scripts/env.sh; python bench/test_guard.py"
