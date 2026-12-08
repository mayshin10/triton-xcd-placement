#!/bin/bash
# Record the host ROCm stack and GPU topology on an MI300A node (no container).
# Submit: sbatch --account=rrg-aamodt jobs/00_probe.sbatch
#SBATCH --job-name=mi300a-probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=mi300a:4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/slurm/%x-%j.out

set -u
OUT=results/host_probe
mkdir -p "$OUT"
hostname > "$OUT/hostname.txt"
uname -r > "$OUT/kernel.txt"
cat /opt/rocm/.info/version > "$OUT/rocm_version.txt" 2>&1
ls -d /opt/rocm* > "$OUT/rocm_dirs.txt" 2>&1
cat /sys/module/amdgpu/version > "$OUT/amdgpu_driver_version.txt" 2>&1
/opt/rocm/bin/amd-smi version > "$OUT/amd-smi_version.txt" 2>&1
/opt/rocm/bin/rocm-smi --showdriverversion --showproductname > "$OUT/rocm-smi.txt" 2>&1
/opt/rocm/bin/rocminfo > "$OUT/rocminfo.txt" 2>&1
ls /opt/rocm/bin | grep -E 'rocprof' > "$OUT/rocprof_tools.txt" 2>&1

# KFD topology: one properties file per agent (CPU and GPU nodes).
for n in /sys/class/kfd/kfd/topology/nodes/*; do
    echo "== $n"
    cat "$n/properties"
done > "$OUT/kfd_topology.txt" 2>&1

echo "host ROCm: $(cat "$OUT/rocm_version.txt")"
echo "driver:    $(cat "$OUT/amdgpu_driver_version.txt")"
