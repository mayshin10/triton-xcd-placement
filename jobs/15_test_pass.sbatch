#!/bin/bash
# XCD-placement pass: bijection, correctness vs PyTorch, decisions, memory-op counts. Est. 1-3 min:
#   sbatch --account=rrg-aamodt jobs/15_test_pass.sbatch
#SBATCH --job-name=test_pass
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=mi300a:1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
source scripts/env.sh
# u6 (2026-12-01) has CVMFS but no lmod; `module` then fails silently, so check for the binary.
module load apptainer/1.4.5 2>/dev/null
command -v apptainer >/dev/null || export PATH=/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/apptainer/1.4.5/bin:$PATH
echo "node $(hostname): $(apptainer --version), rocm $(cat /opt/rocm/.info/version 2>/dev/null)"

RUN=results/xcd_pass/test-$(date +%Y%m%d)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache

apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -euo pipefail
  source scripts/env.sh
  python bench/hwinfo.py $RUN/hwinfo.json > /dev/null
  python bench/test_xcd_placement.py --out $RUN
"
echo "results in $RUN"
