#!/bin/bash
# Load latency per memory level (pointer chasing, bench/latency/pchase.hip) on one MI300A.
# Build first (login node is fine, ~10 s):
#   apptainer exec -e $SIF /opt/rocm/bin/hipcc -O2 --offload-arch=gfx942 bench/latency/pchase.hip -o $WORK/bin/pchase
# Submit: sbatch --account=rrg-aamodt jobs/07_latency.sbatch   (well under a minute of GPU time)
#SBATCH --job-name=latency
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=mi300a:1
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
source scripts/env.sh
module load apptainer/1.4.5

RUN=results/latency/$(date +%Y%m%d-%H%M)-$SLURM_JOB_ID
mkdir -p "$RUN"
cp bench/latency/pchase.hip "$RUN/"   # the exact source measured
for r in 1 2 3; do
  apptainer exec -e --rocm "$SIF" "$WORK/bin/pchase" 20000 > "$RUN/pchase_run$r.csv"
done
paste -d, "$RUN"/pchase_run{1,2,3}.csv | cut -d, -f1,3,8,13,4 > "$RUN/summary.csv"
cat "$RUN/summary.csv"
echo "results in $RUN"
