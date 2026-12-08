#!/bin/bash
# XCD-placement pass evaluation: GEMM (8 workloads, 2 parts) and GQA decode (6 shapes); 1 MI300A.
# Est. 10-20 min:  sbatch --account=rrg-aamodt jobs/17_eval_pass.sbatch
#SBATCH --job-name=eval_pass
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=mi300a:1
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=logs/slurm/%x-%j.out

set -uo pipefail
source scripts/env.sh
# u6 (2026-12-01) has CVMFS but no lmod; `module` then fails silently, so check for the binary.
module load apptainer/1.4.5 2>/dev/null
command -v apptainer >/dev/null || export PATH=/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/apptainer/1.4.5/bin:$PATH
RUN=results/xcd_pass/eval-$(date +%Y%m%d)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache
for part in decode gemm0 gemm1; do
  apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
    source scripts/env.sh
    python bench/hwinfo.py $RUN/hwinfo.json > /dev/null
    python bench/eval_xcd_placement.py --out $RUN --part $part
  " || echo "part $part FAILED"
done
echo "results in $RUN"
