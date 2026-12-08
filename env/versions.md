# Versions (task 1)

| Component | Version | Source |
| --- | --- | --- |
| Triton | 3.9.0, `main` @ `1d503a35275625d2c236605a42855bfd81267047` (2026-10-23), built from source, Proton off | `env/triton_commit.txt`, build job 24906652 |
| PyTorch | 2.10.0+rocm7.2.4.git3d3aa833 (from the image) | `torch.__version__` |
| HIP (PyTorch) | 7.2.53211 | `torch.version.hip` |
| Container | `rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0` (Apptainer SIF, 10.3 GB) | `env/image_tag.txt` |
| Python | 3.12.3 (image `/opt/venv`) | venv `pyvenv.cfg` |
| Triton build deps | from `python/requirements.txt` via PyPI inside the container (nanobind 2.10.2, cmake <4, ninja, lit) | |
| Host ROCm | 7.2.0 (`/opt/rocm` on u[1-6]) | `results/host_probe/rocm_version.txt` |
| amdgpu driver | 6.16.13 | `results/host_probe/amdgpu_driver_version.txt` |
| amd-smi | 26.2.1 | `results/host_probe/amd-smi_version.txt` |
| Apptainer | 1.4.5 (Alliance module) | |
| GPU | AMD Instinct MI300A, gfx942, 6 XCDs, 228 CUs, 64 KB LDS/CU | KFD topology |
