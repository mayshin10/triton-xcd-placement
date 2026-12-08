# Compile-only baseline, stock Triton 1d503a35, target gfx942 (MI300), 2026-10-24 02:21

Job 24906827 (CPU node, no GPU). fp16 GEMM, num_warps=8, matrix_instr_nonkdim=16, GROUP_SIZE_M=4.
No run times: every MI300A/H100 was allocated (earliest MI300A start ~03:10).

| Shape | Tile | num_stages 1-4 | LDS bytes | LDS buffers (A, B) | VGPR | VGPR spills |
| --- | --- | --- | --- | --- | --- | --- |
| small_n 32768x256x4096 | 128x128x64 | identical IR | 16384 | 1, 1 | 166 | 0 |
| gqa_kv_proj 32768x1024x4096 | 128x128x64 | identical IR | 16384 | 1, 1 | 166 | 0 |
| square 8192^3 | 128x128x64 | identical IR | 16384 | 1, 1 | 166 | 0 |
| square 8192^3 | 256x256x64 | identical IR | 32768 | 1, 1 | 256 | 132 |

Findings (preliminary):
- For this kernel, num_stages has NO effect: the TTGIR for num_stages=1 and 4 is byte-identical,
  and the `ttg.local_alloc`s stay inside the loop (no multi-buffering, no stream ops).
  Either the AMD pipeliner bails out on this loop (e.g. `isSafeToPipeline` or the masked loads),
  or the offline-compile options do not reach the pass. Not yet diagnosed.
- Uniform LDS use is 16 KB of 64 KB for the 128 tiles, so 48 KB is unused headroom.
- The 256x256 tile spills 132 VGPRs at num_warps=8.

**Correction (02:46, after GPU run 24906653):** this compile-only result is wrong about num_stages.
On the GPU the same kernels use 16/32/64 KB of LDS at num_stages 1/2/3 (128 tiles), and
num_stages=4 does not fit. So the offline `triton.compile` path in `gemm_compile_static.py` did not
apply num_stages; the "identical IR" finding is an artifact of my script, not of Triton.
