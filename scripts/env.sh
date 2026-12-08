# Shared paths. Sourced on the host (by job scripts) and inside the container.
export PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)   # repo root
export TRITON_SRC=$PROJ/triton
export WORK=/scratch/$(id -un)/compiler           # reproducible, large: SIF, venv, LLVM cache
export SIF_DIR=$WORK/containers
export VENV=$WORK/venv-triton                   # --system-site-packages: torch comes from the image
export TRITON_HOME=$WORK/triton_home            # Triton's LLVM download + kernel cache
# The image tag chosen by the build job; the SIF is $SIF_DIR/$IMAGE_TAG.sif
[ -f "$PROJ/env/image_tag.txt" ] && export IMAGE_TAG=$(cat "$PROJ/env/image_tag.txt")
export SIF=$SIF_DIR/${IMAGE_TAG:-unset}.sif

# Inside the container: use the source-built Triton ahead of the image's pytorch-triton-rocm.
if [ -n "${APPTAINER_CONTAINER:-}" ]; then
    [ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
    export PYTHONPATH=$TRITON_SRC/python${PYTHONPATH:+:$PYTHONPATH}
fi
