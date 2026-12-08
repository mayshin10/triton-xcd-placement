#!/bin/bash
# Exploration across 8 workloads: XCD remap x GROUP_SIZE_M x streaming hint per operand x 2 tiles.
# Two halves so each job stays well under 10 min of MI300A time (est. 4-6 min each):
#   sbatch --account=rrg-aamodt --export=ALL,PART=0 jobs/12_explore.sbatch
#   sbatch --account=rrg-aamodt --export=ALL,PART=1 jobs/12_explore.sbatch
#SBATCH --job-name=explore
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=mi300a:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
source scripts/env.sh
module load apptainer/1.4.5

RUN=results/explore/$(date +%Y%m%d)-part${PART}-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache

apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -euo pipefail
  source scripts/env.sh
  python bench/hwinfo.py $RUN/hwinfo.json > /dev/null
  python bench/exp_explore.py --out $RUN --part $PART
  python bench/exp_explore_summary.py $RUN
"
echo "results in $RUN"
