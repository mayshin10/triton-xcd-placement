#!/bin/bash
# Experiment 1: XCD-aware workgroup placement (pid remap x GROUP_SIZE_M): time, then L2 hit rate.
# Submit: sbatch --account=rrg-aamodt jobs/10_xcd_remap.sbatch   (one MI300A, a few minutes of GPU time)
#SBATCH --job-name=xcd-remap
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

RUN=results/xcd_remap/$(date +%Y%m%d-%H%M)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache

apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -euo pipefail
  source scripts/env.sh
  export PATH=/opt/rocm/bin:\$PATH
  python bench/exp_xcd_remap.py --out $RUN
  rocprofv3 --pmc TCC_HIT_sum TCC_MISS_sum --kernel-include-regex matmul_remap_kernel --output-format csv -d $RUN/rocprof -- python bench/exp_xcd_remap.py --out $RUN --profile
  python bench/exp_xcd_remap_l2.py $RUN/rocprof $RUN
"
echo "results in $RUN"
