#!/bin/bash
# GQA decode attention: head-to-XCD placement vs. stock orders vs. head-packed kernel (6 shapes).
# Tuned over splits x BLOCK_N x warps, then rocprofv3 L2 counters for the best config of each variant.
# Est. 5-8 min of MI300A time:
#   sbatch --account=rrg-aamodt jobs/13_gqa_decode.sbatch
#SBATCH --job-name=gqa_decode
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=mi300a:1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
source scripts/env.sh
module load apptainer/1.4.5

RUN=results/gqa_decode/$(date +%Y%m%d)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache

apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -euo pipefail
  source scripts/env.sh
  python bench/hwinfo.py $RUN/hwinfo.json > /dev/null
  export PATH=/opt/rocm/bin:\$PATH
  python bench/exp_gqa_decode.py --out $RUN
  rocprofv3 --pmc TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum --kernel-include-regex 'head_kernel|packed_kernel' --output-format csv -d $RUN/rocprof -- python bench/exp_gqa_decode.py --out $RUN --profile
  python bench/exp_gqa_decode_l2.py $RUN/rocprof $RUN
"
echo "results in $RUN"
