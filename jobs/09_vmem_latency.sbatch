#!/bin/bash
# Average VMEM latency seen by waves (rocprofv3 derived counter VmemLatency), calibrated on
# the pointer chase, then measured under the stock GEMM. One MI300A; about a minute of GPU time.
# Submit: sbatch --account=rrg-aamodt jobs/09_vmem_latency.sbatch
#SBATCH --job-name=vmem-latency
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
KNOWN=${KNOWN:-results/latency/20261113-1715-27209868/pchase_run1.csv}
RUN=results/vmem_latency/$(date +%Y%m%d-%H%M)-$SLURM_JOB_ID
mkdir -p "$RUN"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache

apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -euo pipefail
  source scripts/env.sh
  export PATH=/opt/rocm/bin:\$PATH
  # VmemLatency is rocprofv3's derived counter:
  #   reduce(accumulate(SQ_INST_LEVEL_VMEM, HIGH_RES), sum) / reduce(SQ_INSTS_VMEM, sum), in cycles.
  # (Listing SQ_INST_LEVEL_VMEM + SQ_ACCUM_PREV_HIRES by hand returned 0 for the accumulator: job 27220717.)
  rocprofv3 --pmc VmemLatency --kernel-include-regex chase --output-format csv -d $RUN/prof_pchase -- \$WORK/bin/pchase 20000 > $RUN/pchase.csv
  rocprofv3 --pmc VmemLatency --kernel-include-regex matmul_kernel --output-format csv -d $RUN/prof_gemm -- python bench/l2_run.py --stages 2 --runs 3
  python bench/latency/analyze_vmem.py $RUN $DISPATCH $KNOWN
"
echo "results in $RUN"
