#!/bin/bash
# Dispatch-order probe: which XCD runs each GEMM workgroup, and the per-operand reuse that implies.
# One MI300A APU only (see ~/.claude/CLAUDE.md); a few seconds of GPU time.
# Submit: sbatch --account=rrg-aamodt jobs/04_dispatch.sbatch
#SBATCH --job-name=dispatch-xcd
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

RUN=results/dispatch/$(date +%Y%m%d-%H%M)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache

apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -euo pipefail
  source scripts/env.sh
  python bench/hwinfo.py $RUN/hwinfo.json
  python bench/dispatch_xcd.py --out $RUN --stages 2
"
echo "results in $RUN"
