#!/bin/bash
# (1) Per-XCD latency distribution (pchase_xcd) and (2) average read latency from hardware counters,
# unloaded (pchase) vs. under the stock GEMM (l2_run.py). One MI300A; about a minute of GPU time.
# Build first (login node, ~10 s each):
#   apptainer exec -e $SIF /opt/rocm/bin/hipcc -O2 --offload-arch=gfx942 bench/latency/pchase.hip -o $WORK/bin/pchase
#   apptainer exec -e $SIF /opt/rocm/bin/hipcc -O2 --offload-arch=gfx942 bench/latency/pchase_xcd.hip -o $WORK/bin/pchase_xcd
# Submit: sbatch --account=rrg-aamodt jobs/08_latency_loaded.sbatch
#SBATCH --job-name=latency-loaded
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
RUN=results/latency_loaded/$(date +%Y%m%d-%H%M)-$SLURM_JOB_ID
mkdir -p "$RUN"
cp bench/latency/pchase.hip bench/latency/pchase_xcd.hip "$RUN/"
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache

apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  set -uo pipefail
  source scripts/env.sh
  export PATH=/opt/rocm/bin:\$PATH
  rocprofv3 -L > $RUN/avail_counters_full.txt 2>&1
  grep -o -E '(TCP_TCC_READ_REQ(_LATENCY)?|TCC_EA0_RDREQ(_LEVEL)?)_sum' $RUN/avail_counters_full.txt | sort -u > $RUN/avail_counters.txt
  cat $RUN/avail_counters.txt
  set -e
  \$WORK/bin/pchase_xcd > $RUN/pchase_xcd.csv
  # Two counter groups, one run each (keeps each run to a single counter pass).
  for grp in tcp ea; do
    if [ \$grp = tcp ]; then pmc='TCP_TCC_READ_REQ_LATENCY_sum TCP_TCC_READ_REQ_sum'; else pmc='TCC_EA0_RDREQ_LEVEL_sum TCC_EA0_RDREQ_sum'; fi
    rocprofv3 --pmc \$pmc --kernel-include-regex chase --output-format csv -d $RUN/prof_pchase_\$grp -- \$WORK/bin/pchase 20000 > $RUN/pchase_\$grp.csv
    rocprofv3 --pmc \$pmc --kernel-include-regex matmul_kernel --output-format csv -d $RUN/prof_gemm_\$grp -- python bench/l2_run.py --stages 2 --runs 3
  done
  python bench/latency/analyze.py $RUN $DISPATCH
"
echo "results in $RUN"
