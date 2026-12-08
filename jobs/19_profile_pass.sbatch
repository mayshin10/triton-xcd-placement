#!/bin/bash
# L2 counters (rocprofv3) for the best config of every variant of an eval run, then figures. 1 MI300A.
#   sbatch --account=rrg-aamodt --export=ALL,EVAL=results/xcd_pass/eval-<date>-<job> jobs/19_profile_pass.sbatch
#SBATCH --job-name=profile_pass
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=mi300a:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/%x-%j.out

set -uo pipefail
source scripts/env.sh
# u6 (2026-12-01) has CVMFS but no lmod; `module` then fails silently, so check for the binary.
module load apptainer/1.4.5 2>/dev/null
command -v apptainer >/dev/null || export PATH=/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/apptainer/1.4.5/bin:$PATH
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache
apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  source scripts/env.sh
  export PATH=/opt/rocm/bin:\$PATH
  rocprofv3 --pmc TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum --kernel-include-regex '^kern|head_kernel|packed_kernel' \
    --output-format csv -d $EVAL/rocprof -- python bench/profile_xcd_placement.py run $EVAL
  python bench/profile_xcd_placement.py analyze $EVAL $EVAL/rocprof
  python bench/plot_xcd_placement.py $EVAL
"
