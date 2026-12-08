#!/bin/bash
# XCD-placement pass on 2-D grids: GPU tests (incl. linearized-grid bijection) + flash-attention prefill eval.
# 1 MI300A, est. 5-10 min:  sbatch --account=rrg-aamodt jobs/21_fa_pass.sbatch
#SBATCH --job-name=fa_pass
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=mi300a:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/%x-%j.out
set -uo pipefail
source scripts/env.sh
module load apptainer/1.4.5 2>/dev/null
command -v apptainer >/dev/null || export PATH=/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/apptainer/1.4.5/bin:$PATH
RUN=results/xcd_pass/fa-$(date +%Y%m%d)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache
apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  source scripts/env.sh
  python bench/test_xcd_placement.py --out $RUN
  python bench/eval_fa_prefill.py --out $RUN
"
echo "results in $RUN"
