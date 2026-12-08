#!/bin/bash
# Dry run of the compile-only part of the demo on a CPU node.
#   sbatch --account=def-aamodt jobs/18_demo_cpu.sbatch
#SBATCH --job-name=demo-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/slurm/%x-%j.out
source scripts/env.sh
module load apptainer/1.4.5
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache
apptainer exec -e -B "$SLURM_TMPDIR" "$SIF" bash demo/run_demo.sh
