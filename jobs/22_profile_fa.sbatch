#!/bin/bash
# Counters for FA prefill, pass off vs auto.  sbatch --account=rrg-aamodt --export=ALL,FA=<fa dir> jobs/22_profile_fa.sbatch
#SBATCH --job-name=profile_fa
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=mi300a:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x-%j.out
set -uo pipefail
source scripts/env.sh
module load apptainer/1.4.5 2>/dev/null
command -v apptainer >/dev/null || export PATH=/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/apptainer/1.4.5/bin:$PATH
export APPTAINERENV_TRITON_CACHE_DIR=$SLURM_TMPDIR/triton-cache
apptainer exec -e --rocm -B "$SLURM_TMPDIR" "$SIF" bash -c "
  source scripts/env.sh
  export PATH=/opt/rocm/bin:\$PATH
  rocprofv3 -L 2>/dev/null | grep -o 'TCC_EA0_RDREQ_DRAM[A-Za-z_]*' | sort -u | head
  rocprofv3 --pmc TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum TCC_EA0_RDREQ_DRAM_sum --kernel-include-regex 'fa_fwd' \
    --output-format csv -d $FA/rocprof -- python bench/profile_fa.py run $FA
  python bench/profile_fa.py analyze $FA $FA/rocprof
"
