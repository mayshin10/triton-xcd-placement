#!/bin/bash
# Runs inside the rocm/pytorch container: build Triton from source against the image's Python.
set -euo pipefail
source "$(dirname "$0")/env.sh"

if [ ! -f "$VENV/bin/activate" ]; then
    python3 -m venv --system-site-packages "$VENV"
fi
source "$VENV/bin/activate"
export PYTHONPATH=   # build against a clean path; env.sh adds the source tree at run time

# The image's Python is itself a venv (/opt/venv, holding torch); --system-site-packages only
# reaches /usr, so expose /opt/venv's packages after ours with a .pth file.
python - <<'EOF'
import glob, site
img = glob.glob("/opt/venv/lib/python3*/site-packages")
if img:
    open(f"{site.getsitepackages()[0]}/zz_image_venv.pth", "w").write(img[0] + "\n")
EOF

python -m pip install --upgrade pip
python -m pip install -r "$TRITON_SRC/python/requirements.txt"

cd "$TRITON_SRC"
# --no-build-isolation: use the pinned build deps above; --no-deps: keep the image's torch untouched.
MAX_JOBS=${MAX_JOBS:-8} TRITON_BUILD_PROTON=OFF \
    python -m pip install --no-build-isolation --no-deps -v -e . 2>&1 | tail -n 40

# Sanity: the source tree must win over the image's pytorch-triton-rocm.
PYTHONPATH=$TRITON_SRC/python python -c "import triton, torch; print('triton', triton.__version__, triton.__file__); print('torch', torch.__version__, 'hip', torch.version.hip)"
