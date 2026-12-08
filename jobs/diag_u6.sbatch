#!/bin/bash
# Diagnose the software environment of a GPU node (CVMFS / lmod / ROCm). 1 MI300A, seconds.
#SBATCH --job-name=diag-node
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=mi300a:1
#SBATCH --mem=2G
#SBATCH --time=00:02:00
#SBATCH --output=logs/slurm/%x-%j.out
echo "node $(hostname)"
echo "cvmfs mounts:"; findmnt -t fuse,cvmfs2 -o TARGET 2>&1 | grep -i cvmfs || echo "  none"
ls /cvmfs/soft.computecanada.ca/ 2>&1 | head -3
ls -d /usr/share/lmod 2>&1
ls /opt/rocm/.info/version && cat /opt/rocm/.info/version
