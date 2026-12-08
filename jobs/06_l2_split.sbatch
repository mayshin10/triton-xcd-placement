#!/bin/bash
# Per-operand L2 hit rate: GEMM variants with A or B pinned (bench/l2_split.py), rocprofv3 TCC counters,
# compared with the reuse analysis per operand. One MI300A; about a minute of GPU time.
# Submit: sbatch --account=rrg-aamodt jobs/06_l2_split.sbatch
#SBATCH --job-name=l2-split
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

DISPATCH=${DISPATCH:-results/dispatch/20261113-0731-27144275}
RUN=results/l2_split/$(date +%Y%m%d-%H%M)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache

apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -euo pipefail
  source scripts/env.sh
  export PATH=/opt/rocm/bin:\$PATH
  which rocprofv3 && rocprofv3 --version 2>&1 | head -3 || true
  rocprofv3 -L 2>/dev/null | grep -o -E 'TCC_(HIT|MISS|REQ)_sum' | sort -u > $RUN/avail_counters.txt || true
  rocprofv3 --pmc TCC_HIT_sum TCC_MISS_sum TCC_REQ_sum --kernel-include-regex 'matmul_(full|pinA|pinB)_kernel' \
            --output-format csv -d $RUN/rocprof -- python bench/l2_split.py --stages 2 --runs 3
  python bench/l2_split_analyze.py $RUN/rocprof $DISPATCH $RUN
"
echo "results in $RUN"
