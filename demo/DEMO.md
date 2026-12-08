# Demo (10 min) and questions (10 min)

## Before class
- ~40 min before: `salloc --account=rrg-aamodt --gpus=mi300a:1 --cpus-per-task=4 --mem=32G --time=0:45:00`
  (one GPU only). If it does not start, run part 1 on a CPU allocation
  (`salloc --account=def-aamodt --cpus-per-task=2 --mem=8G --time=0:45:00`) and show the recorded GPU
  results (`results/xcd_pass/eval-*`, `logs/slurm/test_pass-*.out`).
- In the allocation: `source scripts/env.sh; apptainer exec -e --rocm -B /usr/share/libdrm/amdgpu.ids:/opt/amdgpu/share/libdrm/amdgpu.ids $SIF bash`,
  then `source scripts/env.sh` again inside (without it the stock Triton loads: `xcd_placement ... unrecognised`) (on a node without lmod,
  put `/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/apptainer/1.4.5/bin` on PATH).

## Flow
Commands in order, to copy and paste: `demo/demo_commands.sh`.

1. Problem (1 min). MI300A: 6 XCDs, private 4 MB L2 each; workgroup h runs on XCD h mod 6 (measured).
   Programs that share a tile land on different dies -> each die fetches it over the fabric.
   Today: hand-written renumbering per kernel, with 8 XCDs hard-coded (wrong on MI300A).
2. The pass on an unmodified kernel (3 min):
   `MLIR_ENABLE_DIAGNOSTICS=remarks python demo/show_pass.py gqa_decode`
   - remarks at the Python lines: K/V "shared by programs that differ in digits {d1}", Q outside the loop
   - digits [d0:1, d1:B, d2:4*B, d3:B*HQ] = batch, head-in-group, KV group, split
   - index computation before/after
   Then `gemm_g4` (A and B shared, chunks only), `fa_prefill_gqa4` (2-D grid linearized, run-time guard
   "only if num_programs(0) <= 50"), and `vecadd`, `spin_lock`, `gqa_decode_packed` (left alone).
3. Correctness (1 min): `python bench/test_xcd_placement.py --out /tmp/t` -> ALL OK
   (permutation for N<=2000, guard case, GEMM/decode vs PyTorch).
4. Live speed (1-2 min): `python demo/bench_demo.py` (or `--only decode` if short on time)
   - fixed config per workload, so only placement differs; outputs checked vs PyTorch first
   - expected from the eval runs: decode_ffn ~1.13x, small_n ~1.05x, decode G=4 ~1.4x, G=7 ~1.06x;
     placebo ~1.00x; hand8 <= 1.00x
5. Results (3 min): `results/xcd_pass/eval-*/fig_gemm.png`, `fig_decode.png`, `l2_counters.txt`.
   - GEMM 1.00-1.13x (geomean 1.03), never slower, = hand; 8-XCD hand remap 0.98-1.00x
   - decode 1.24x / 1.26x, within 2% of hand; fabric reads 6.5-12.9M -> 2.1M (= packed minimum)
   - chunking alone 1.14x, one shape 0.93x -> the reordering decision matters
   - FA prefill (2-D grid): 1.02-1.04x with 32 query blocks/head; long S guarded (compute bound, L2 hit 0.95)
   - placebo (same code, identity mapping) 0.999-1.003x -> the gains are placement, not code
6. Limits (1 min): guard threshold fitted to the sweeps; no explicit concurrency model; packed kernel still
   faster for G>=6.

## Likely questions
- **Why is the rewrite legal?** f is a bijection of [0, N): chunking is a bijection, the reordering is a
  mixed-radix decode/encode with the same radices, applied only to full blocks and only when the radix
  product equals the top boundary (checked at run time; divisors clamped to >= 1). Triton promises no order
  among programs, so any permutation preserves the result unless programs wait on each other -> skipped:
  compare-and-swap, used atomic results, while loops (spin-waits), persistent loops over num_programs.
  2-D/3-D grids are linearized x-fastest (measured: XCD = (x + y*nx + z*nx*ny + r) mod 6) and split back. Range facts about program_id stay true (same interval); buffer loads unchanged.
- **What if the analysis is wrong?** Only performance changes, never the result. Unknown patterns are
  treated as private (no rewrite); boundaries that cannot be ordered -> no rewrite.
- **Different input / grid size?** Grid size is read at run time (num_programs); N not a multiple of 6 is
  handled (first `tall` XCDs get one more). Radices that do not divide -> guard falls back to chunking.
- **Different GPU?** XCD count from KFD (`num_xcc`); MI300X -> 8; CPX partition mode -> 1 -> no rewrite.
  Hard-coding 8 on MI300A: 0.98-1.00x and up to 1.6x more fabric reads.
- **Why is square8k not faster?** fabric reads halved (32.4M -> 15.3M) but its misses are served by the
  256 MB Infinity Cache in time; the GEMM is compute bound. decode_ffn (memory bound) gains 1.13x.
- **Why does the packed kernel win for G>=6?** Same fabric traffic (2.1M) but it computes all G heads of a
  group with matrix instructions; placement fixes traffic, not arithmetic efficiency.
- **Why only innermost-loop loads?** They carry the traffic (K/V tiles vs one query vector); without this
  rule the packed kernel would be remapped because of its query load.
- **Why not reorder GEMM digits?** B's sharers are already consecutive (digit 0 unused); measured
  alternative: `reorder` variant in eval run 2.
- **What would you change?** Measure load latency under load before designing the per-operand buffering
  cost model (the original idea); model concurrency explicitly instead of the structural reorder rule.
- **Why the guard (r0 <= 50)?** If sharers are already consecutive over r0 programs, round robin already puts
  r0/6 of them on each die; chunking lowers that load's miss fraction by only ~5/r0. Per-config GEMM data:
  r0 <= 16 gains, r0 >= 64 up to -5%. Fitted threshold (stated as such); verified on the GPU with an XCD
  probe (<= 50 remapped, >= 51 identity).
- **Is the gain from the code or the placement?** placebo mode (all the code, identity selected at run time):
  0.999-1.003x. Same binary with/without loop alignment differs 0.7%; 4 runs agree within 0.025 geomean.
