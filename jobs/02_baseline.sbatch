#!/bin/bash
# Environment check + stock-Triton GEMM baseline on one MI300A (full node per Nibi.md).
# Submit: sbatch --account=rrg-aamodt jobs/02_baseline.sbatch
#SBATCH --job-name=gemm-baseline
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=24
#SBATCH --gpus=mi300a:4
#SBATCH --mem=100G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
source scripts/env.sh
module load apptainer/1.4.5

RUN=results/baseline/$(date +%Y%m%d-%H%M)-$SLURM_JOB_ID
mkdir -p "$RUN"
/opt/rocm/bin/rocm-smi --showproductname --showdriverversion > "$RUN/rocm-smi.txt" 2>&1 || true

# Kernel cache on node-local disk so stale cached kernels never mix into a run.
# Passed explicitly because of exec -e (clean environment), see Apptainer.md.
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache
export APPTAINERENV_HIP_VISIBLE_DEVICES=0   # measure on one APU; the other three stay idle

apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -euo pipefail
  source scripts/env.sh
  pip list 2>/dev/null | grep -i -E '^(torch|triton|pytorch-triton|numpy) ' > $RUN/pip_list.txt || true
  python bench/hwinfo.py $RUN/hwinfo.json
  python bench/gemm_baseline.py --out $RUN --repeats 5
"
echo "results in $RUN"
