#!/bin/bash
# Build the rocm/pytorch SIF (matched to the host ROCm from 00_probe) and Triton from source.
# CPU only. Submit: sbatch --account=def-aamodt jobs/01_build.sbatch
#SBATCH --job-name=build-env
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
source scripts/env.sh
module load python/3.12.4 apptainer/1.4.5

python3 scripts/pick_image.py results/host_probe/rocm_version.txt > env/image_tag.txt
source scripts/env.sh   # picks up IMAGE_TAG / SIF
echo "host ROCm $(cat results/host_probe/rocm_version.txt) -> rocm/pytorch:$IMAGE_TAG"

mkdir -p "$SIF_DIR" "$TRITON_HOME"
# Apptainer.md: cache/tmp on a non-networked filesystem.
export APPTAINER_CACHEDIR=$SLURM_TMPDIR/apptainer-cache
export APPTAINER_TMPDIR=$SLURM_TMPDIR/apptainer-tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
if [ ! -f "$SIF" ]; then
    apptainer build "$SIF" "docker://rocm/pytorch:$IMAGE_TAG"
fi

# Apptainer.md: -e (clean env) so host PYTHONPATH/PIP_CONFIG_FILE/SSL_CERT_FILE do not leak in;
# forward only what the build needs.
export APPTAINERENV_MAX_JOBS=$SLURM_CPUS_PER_TASK
apptainer exec -e "$SIF" bash scripts/build_triton_in_container.sh
