#!/bin/bash
# Experiment 2: smaller tiles x num_stages 1-4, to find where deeper buffering pays off.
# Submit: sbatch --account=rrg-aamodt jobs/11_stage_sweep.sbatch   (one MI300A, a few minutes of GPU time)
#SBATCH --job-name=stage-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=mi300a:1
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
source scripts/env.sh
module load apptainer/1.4.5

RUN=results/stage_sweep/$(date +%Y%m%d-%H%M)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache

apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -euo pipefail
  source scripts/env.sh
  export PATH=/opt/rocm/bin:\$PATH
  python bench/exp_stage_sweep.py --out $RUN
"
echo "results in $RUN"
