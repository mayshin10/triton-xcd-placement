# Agent log (for the AI-use report)

Tool: Claude Code (claude-opus-5-5). Times are cluster local time.

## 2026-10-24

- Read the Nibi docs (`Nibi.md` "AMD MI300A nodes"): MI300A must be scheduled as full nodes
  (4 APUs, 96 cores); code must be built with ROCm; no ROCm modules, toolkit at `/opt/rocm` on
  the u[1-6] nodes only (not on login nodes).
- User asked to "reserve one MI300A" with no job yet. Declined to hold an idle node (full-node
  only, 6 nodes total, idle hold wastes shared resources); suggested allocating when the job is ready.
- Cancelled stuck array 24754135 (`DependencyNeverSatisfied`) at the user's request.
- Project spec received. `reuse_model.py` was mentioned as attached but is NOT present in
  `~/compiler` -> needed for task 4, asked the user.
- Environment decision:
  - Wheelhouse has only `+computecanada` (CUDA) torch; no ROCm torch.
  - First plan (user approved): pip-install `torch+rocm` from download.pytorch.org.
  - Found in `Python.md` that the Alliance Python discards `manylinux` wheels and they "might not
    function correctly" -> plan not compliant. Switched (user approved) to the documented
    Apptainer route (`Apptainer.md`: build SIF from `docker://`, run with `--rocm`).
  - Host driver/kernel on u1 is el9_6 (Sep 2025); container ROCm must match host `/opt/rocm`, which
    is only visible on the node -> added a 10-min probe job before picking the image.
- Triton cloned at main `1d503a35` (2026-10-23). `python/requirements.txt` pins
  `nanobind==2.10.2` (installed from PyPI inside the container, not the Alliance wheelhouse).
- Job chain: probe (MI300A, rrg-aamodt) -> build SIF + Triton (CPU, def-aamodt) -> baseline
  (MI300A, rrg-aamodt), connected with `--dependency=afterok`.
probe=24905161 build=24905162 baseline=24905163
- Probe 24905161 (u6, 2 s): host ROCm 7.2.0, amdgpu 6.16.13, amd-smi 26.2.1. KFD: 4 GPU agents,
  each num_xcc=6, simd_count=912 / simd_per_cu=4 = 228 CU, LDS 64 KB. Image picked:
  rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0.
- Bug found in own code: hwinfo matched KFD node by PCI bus/device only, but the 4 APUs share bus
  numbers and differ by PCI domain -> added domain to the match (values identical across APUs, so
  no result would have changed on MI300A, but would matter on mixed systems).
- Wrote proposal/proposal.md from Course_Project_Guidelines.pdf (sections 1-6); baseline numbers and build status left blank until jobs finish. References listed from memory: verify bibliographic details before submitting.
- Build 24905162 FAILED after 11 min: SIF built OK (10.3 GB), but in-container pip failed with
  "Could not find a suitable TLS CA certificate bundle, invalid path: /etc/pki/tls/certs/ca-bundle.crt".
  Cause (own mistake): host env leaked into the Ubuntu container (SSL_CERT_FILE, CURL_CA_BUNDLE,
  PIP_CONFIG_FILE, PYTHONPATH=/cvmfs/.../site-packages). Fix: `apptainer exec -e` with
  APPTAINERENV_* forwarding, as in Apptainer.md; bind $SLURM_TMPDIR for the kernel cache.
  Note: batch MaxRSS was 33.5 GB on a 32 GB request during SIF creation.
- Cancelled baseline 24905163 (DependencyNeverSatisfied). Resubmitted: build=24905751 baseline=24905752.
- Proposal moved to LaTeX (`proposal/proposal.tex` -> `proposal.pdf`, article class; acmart is not
  installed on Nibi and is only required for the final report). Body is 3 pages + references.
  Fixed two overfull lines (long container tag, long code names). Removed proposal.md (tex is the source).
- Remote: origin = https://github.com/mayshin10/triton-software-pipelining.git (as requested);
  push URL set to SSH because no HTTPS credentials exist on Nibi and the SSH key authenticates.
  User asked to push after every commit.
- Build 24905751 FAILED, but Triton itself built (triton-3.9.0+git1d503a35, editable). Only the
  sanity check failed: "No module named 'torch'". Cause (own mistake): the image's Python is a venv
  (/opt/venv); my venv's --system-site-packages reaches /usr only. Fix: .pth file in our venv
  pointing to /opt/venv site-packages. Cancelled baseline 24905752; resubmitted build=24906652 baseline=24906653.
- Build 24906652 COMPLETED: triton 3.9.0 from /home/myshin/compiler/triton/python, torch 2.10.0+rocm7.2.4, HIP 7.2.53211. Wrote env/versions.md.
- User needed benchmark output within 10 min; all MI300A GPUs allocated (earliest ~03:10), H100 est.
  03:51. Fallback: compile-only benchmark on a CPU node (job 24906827, 50 s): stock Triton for gfx942,
  LDS/VGPR/spills per config. Surprise: num_stages 1-4 give identical TTGIR (not pipelined). Not
  yet diagnosed whether it is the kernel or my offline-compile path. proposal.tex left untouched
  (user is editing it).
- Proposal pass 2 (on top of user's edits, commit 9d52017): fixed duplicate Introduction heading and three undefined citations (mowry1992, ding97, csms; details from memory, to verify); added the measurement paragraph to the intro; rewrote Idea onward as prose; tighter spacing/indent. 3 pages incl. refs. Runtime baseline table still blank (MI300A job 24906653 queued). Fetch URL switched to SSH (HTTPS pull failed: no credentials).
- Proposal pass 3 (user feedback): simpler words, no formula in intro, dropped MI300X and asides, Problem in plain text + 'Measures of success', ALCOP unbolded, indentfirst, 'software pipelining depth' in Problem.
- Baseline 24906653 ran on u6 at 02:44 (<2 min). All configs that fit in LDS match torch.matmul. Best is 2 stages for every shape; Triton/torch geomean 0.80. Filled proposal Table 2. The earlier compile-only 'num_stages has no effect' finding was my script's bug (offline compile ignored num_stages); corrected in results/static summary.

## 2026-11-13

- Schedule check: the Oct 30 item (dispatch-order kernel) had not been started. Wrote
  `bench/dispatch_xcd.py`: the baseline GEMM plus HW_REG_XCC_ID / HW_REG_HW_ID / s_memrealtime
  per workgroup; reports the match to xcd = pid % num_xcd and per-operand reuse within an XCD
  (predicted by round-robin vs measured, and among workgroups that overlap in time).
- New user rule: one MI300A only. Nibi.md still says "full nodes"; `sbatch --test-only` accepted
  `--gpus=mi300a:1` (4 CPUs, 24G, 15 min). Submitted job 27137641 (est. start ~08:11).
- Could not unit-test the analysis on the login node: numpy from scipy-stack/2026a fails with
  "OSError: [Errno 5] Input/output error" on its `__config__.py` (CVMFS), twice.
- Job 27137641 FAILED after 22 s on u4: hwinfo.py read every KFD topology node, and with a
  1-GPU allocation the other three GPUs' `properties` files raise PermissionError (EPERM; the
  full-node jobs never hit this). Fix: skip unreadable nodes. Resubmitted as job 27144275.
- Job 27144275 COMPLETED (22 s, u4, 1 GPU). All 4 shapes correct. Workgroup->XCD is exactly
  pid % 6 (rr_match = 1.0 everywhere), so per-XCD reuse is computable at compile time. Finding:
  with GROUP_SIZE_M=4, square_tile128 is not "balanced" in L2: ~20 concurrent same-XCD sharers per
  A tile but ~1 per B tile (4 consecutive pids sharing a B tile land on 4 different XCDs).
- User asked for measured L2 hit rates. Wrote bench/l2_run.py (stock GEMM, stages=2, L2+MALL flushed
  before each run), bench/l2_analyze.py (TCC_HIT/(HIT+MISS) vs. prediction from the dispatch probe),
  jobs/05_l2_profile.sbatch (rocprofv3 --pmc TCC_HIT_sum TCC_MISS_sum TCC_REQ_sum, 1 GPU).
  Alliance docs have no rocprof page. Submitted job 27207873.
- Job 27207873 COMPLETED (37 s, u2, 1 GPU). rocprofv3 counters work with a 1-GPU allocation.
  Sanity: TCC_HIT+TCC_MISS = TCC_REQ, and TCC_REQ ~= A+B read bytes / 128 B (e.g. small_n 8.9M vs
  8.4M expected), so the counters cover all XCDs. Measured vs predicted ('concurrent') L2 hit:
  small_n 0.481/0.488, gqa 0.668/0.775, square128 0.446/0.710, square256 0.515/0.569.
  Model is right when sharers run in lockstep (small_n) and too optimistic when sharers on an XCD
  overlap in time but are at different K positions -> the cost model needs a K-phase/capacity term.
- User asked to split L2 hit rate by operand. bench/l2_split.py: GEMM variants where one operand is
  pinned (same tile for all workgroups and K, via runtime 0/1 multipliers so loads are not hoisted);
  hit(X) = 1 - MISS(pin other) / REQ_X expected. Check: MISS(pinA)+MISS(pinB) vs MISS(full).
  jobs/06_l2_split.sbatch submitted as job 27208826.
- Job 27208826 COMPLETED (42 s, u1). Split is consistent: MISS(pinA)+MISS(pinB) = 0.98-0.995 x
  MISS(full); pinned variants' kernel time within ~25% of full. Per operand (measured/predicted):
  A: small_n ~0/0, gqa 0.55/0.63, sq128 0.89/0.95, sq256 0.82/0.88 (A model is good, ~0.06 high).
  B: small_n 0.93/0.98, gqa 0.76/0.93, sq128 ~0/0.47, sq256 0.16/0.25.
  CORRECTION of my earlier guess: the square128 gap is B, not A. bench/sharer_lag.py: same-XCD B
  sharers of square128 start a median 0.55 WG-durations apart (only 5% within 0.1) -> different K
  positions -> no L2 hit; A sharers mostly near lockstep. Small negative hit values (-0.03) are the
  ignored pinned-operand/C-store misses (TCC_REQ is ~6% above the A+B estimate).
- User: latency per level first; cost-model variants can wait (agreed: sweep/oracle comes first).
  bench/latency/pchase.hip: one-thread random-cycle pointer chase over 128 B lines, inline-asm
  global_load_dword (checked in the .s: dependent vector loads, no s_load), footprint 8 KB..2 GB,
  warm-up by parallel touch (MALL) + same-thread walk (L1/L2). Built on the login node with the
  container's hipcc (10 s). jobs/07_latency.sbatch (1 GPU, 3 runs) submitted as job 27209868.
- Job 27209868 COMPLETED (14 s, u1). Unloaded latency plateaus (3 runs agree within ~5%), clock 2.1 GHz:
  <=32 KB 72 ns (152 cyc, vL1D); 48 KB-4 MB 118 ns (250 cyc, L2); 6-64 MB 230 ns (485 cyc, MALL);
  128-200 MB ~255 ns; 256 MB-2 GB rising 290->400 ns (HBM, plus TLB misses at large footprints).
  Caveat noted for user: these are unloaded latencies; GEMM per-K-iteration time is ~1.7-3 us
  (WG time / K iterations), far above 0.4 us, so loaded latency under GEMM traffic needs measuring.
- User agreed to do loaded latency + per-XCD latency together. bench/latency/pchase_xcd.hip: chase
  on each XCD (blocks self-select via HW_REG_XCC_ID), 4096 per-load s_memtime samples kept in LDS,
  1 MB / 32 MB / 2 GB. Loaded latency from counters (TCP_TCC_READ_REQ_LATENCY/REQ, TCC_EA0_RDREQ_LEVEL/RDREQ)
  for pchase (unloaded) and the stock GEMM; bench/latency/analyze.py. Job 27210823 (1 GPU).
- Job 27210823 "FAILED" only in the final analysis: TCP_TCC_READ_REQ_LATENCY_sum does not exist on
  gfx942 (my assumption from memory was wrong; avail list saved). Data complete; fixed analyze.py to
  tolerate a missing counter and re-ran it on the login node in the container (no GPU rerun).
  Per XCD: identical within ~2% (L2 116 ns, MALL 230 ns, HBM ~399 ns). Spread per load: L2 tight
  (228-268 cyc), MALL wide (p10 380 / p90 596 cyc), HBM main peak 730-870 cyc, tail to ~1550 (p99).
  Loaded L2->EA latency (TCC_EA0_RDREQ_LEVEL/RDREQ): GEMM 497-1030 vs unloaded MALL 468 / HBM(2 GB) 1003,
  i.e. not far above unloaded. K-iteration time 1.7-5.2 us >> ~0.4 us -> raised with the user that
  these GEMMs look bandwidth/compute-limited rather than latency-limited (inference).
- User: run the wave-level VMEM latency measurement. jobs/09_vmem_latency.sbatch: pass 1
  SQ_INST_LEVEL_VMEM + SQ_ACCUM_PREV_HIRES, pass 2 SQ_INSTS_VMEM(_RD) + SQ_WAVE_CYCLES; pointer chase
  as calibration (known cycles/load), then stock GEMM. bench/latency/analyze_vmem.py. Job 27220717.
- Job 27220717: SQ_ACCUM_PREV_HIRES was 0 in every dispatch (hand-listed LEVEL + ACCUM_PREV does not
  accumulate). rocprofv3 -L has a derived counter VmemLatency =
  accumulate(SQ_INST_LEVEL_VMEM, HIGH_RES)/SQ_INSTS_VMEM (cycles). Switched job/analysis to it; job 27221320.
- Job 27221320 COMPLETED (21 s, u6). Calibration VmemLatency/known: 0.82-0.97 on the MALL/HBM
  plateaus, 0.6 at L1, up to 1.26 at 2-4 MB (warm-up walk mixes in misses) -> credible within ~20%,
  slightly low. Under the stock GEMM: small_n 1969 cyc (0.94 us), gqa 871 (0.41), sq128 967 (0.46),
  sq256 1289 (0.61); latency / K-iteration = 0.55, 0.21, 0.15, 0.12. Average latency is below one
  iteration everywhere, so two stages hide it on average; only small_n is close.
- User: leave the documents, run both directions. Exp 1 (bench/exp_xcd_remap.py, job 27222522): kernel
  remaps hardware pid so each XCD gets a contiguous logical-pid range (num_xcd from hwinfo), then the
  GROUP_SIZE_M swizzle; remap {0,1} x group {1,4,8,16}, stages=2; time + L2 hit (rocprofv3).
  Exp 2 (bench/exp_stage_sweep.py, job 27222524): 5 tiles x stages 1-4 per shape; gain from stages>=3 vs 2,
  and vs the shape's best config. Split into two jobs to stay under 10 min GPU each (est. 2-3 min).
- Jobs 27222522 / 27222524 COMPLETED (38 s / 50 s, u6). All configs correct.
  Exp 1 (remap): L2 hit at group 4, stock -> remap: small_n 0.48->0.70, gqa 0.67->0.75 (0.82 at g1),
  sq128 0.46->0.80 (misses 74.8M->27.3M), sq256 0.52->0.75. Time: vs stock (g4, no remap) 1.03-1.16x;
  vs the best group without remap 1.00-1.04x (sq128 3.227 -> 3.116 ms). Repeat std < 0.6%.
  Caveat: stock sq128 measured 3.61 ms here vs 3.27 ms in the baseline job -> compare within a job only.
  Exp 2 (stages): stages 3-4 beat 2 only for slow configs (gqa 128x128x32: 1.16x, but 1.22x slower than
  the shape's best); for the fastest tile depth always hurts (0.85-0.92x). No regime found where deeper
  buffering pays off among competitive configs. (256x256 tile not in this sweep.)

## 2026-11-13 Exploration across 8 workloads (remap x GROUP_SIZE_M x per-operand streaming hint x 2 tiles)
- First run (jobs 27231191/2) used 2 back-to-back repeats per config; round-to-round spread up to 2 ms on 6 ms and stock drift 0.93-1.38, so it was discarded. Rerun with all configs + torch.matmul timed in 7 shuffled interleaved rounds (median).
- Result (27231787/8): gain of best remap config over best non-remap config (both tuned over tile and group): small_n 1.05, gqa 1.04, square8k 1.00, square4k 1.02, wide_mn 1.05, decode_ffn 1.09, wide_n 1.01, tall_m 1.07; geomean ~1.04. Streaming hint (.cg -> nt) is in the ISA but never part of the best config.
- Conclusion: placement order + cache hints in a data-parallel GEMM cap near 5%; L2 misses are mostly absorbed by MALL.

## 2026-11-13 GQA decode attention: head-to-XCD placement (bench/exp_gqa_decode.py)
- Split-KV decode, 6 shapes (G = 4, 6, 7, 8; K/V 256-512 MB), variants: per-head kernel in vLLM order / sharers-consecutive order / XCD-remapped order, and a head-packed kernel (all G heads per program, tl.dot). 7 interleaved shuffled rounds; all outputs match a PyTorch reference.
- XCD placement vs best stock per-head order: 1.37, 0.93 (G=8), 1.21, 1.09, 1.64, 1.43. Against the packed kernel it wins for G=4 (1.16-1.37x) and loses for G>=6.
- Caveat: effective K/V bandwidth is only 0.6-1.5 TB/s (HBM peak ~5.3), so kernels are untuned; the gains must be rechecked with tuned BLOCK_N / warps before being claimed.
- Tuned rerun (splits x BLOCK_N x warps per variant) + rocprofv3: XCD placement vs vLLM order 1.08-1.49x; vs packed 1.14-1.27x for G=4, 0.71-0.89x for G>=6. Fabric read requests: vLLM order 6.4-14.3M, XCD placement 2.1-4.2M = exactly the packed kernel (K/V read once); L2 hit 0.15-0.60 -> 0.75-0.87. Bandwidth still <= 1.6 TB/s for all kernels.

## 2026-12-01 Post-midterm: XCD-placement pass (Claude Code session)
- Prior-work survey (web search; SwizzlePerf paper read in full by a sub-agent): hand-written XCD swizzles
  (SHFM, HipKittens, triton_kernels with 8 XCDs hard-coded, Iris, Meta), LLM search (SwizzlePerf: source
  edits ranked by profiled L2 hit rate, tested only), GEMM-only model (tritonBLAS/Origami), HW/driver
  schedulers in simulation (MCM-GPU, NUMA GPUs, LADM), CTA clustering. Plan: final/plan.tex.
- Pass tritonamdgpu-xcd-placement (patches/xcd-placement.patch): program_id div/rem chains as mixed-radix
  digits, per-load used digits, chunked remap + guarded digit reordering, legality skips, KFD XCD count.
- Errors and fixes: SmallVector static assertion (build 29180967); pass missing from triton-opt registration
  (29181264); test kernels with `k*0` let the compiler delete the load (bijection test tested nothing);
  out-of-bounds helper array in the guard-case test looked like a pass failure; GEMM kwarg names in the
  test; the packed decode kernel was remapped because of a shared query load outside the loop -> decide on
  innermost-loop loads only; zsh broke the bash job watcher (scripts/watch_jobs.sh); node u6 has CVMFS but
  no lmod (`module` fails silently) -> apptainer by absolute path; `--nodelist=u6` rejected (job spans
  gpubackfill). Wrong claim "fastest in 31/32" corrected (inner-order differences are noise between
  identical code). FA long-S 0.98x first attributed to placement; placebo mode + guard XCD probe showed
  it is run-to-run noise between binaries.
- Measured: 2-D/3-D dispatch is x-fastest linear round-robin (dispatch_2d, 8 grids x 4 launches).
  Added multi-dimensional grids, a run-time guard ((X-1)/r0 >= 0.1), modes force/reorder/placebo.
- Results (1 MI300A, 4 evaluation runs): GEMM 1.00-1.13x (geomean ~1.03), never slower, = hand; 8-XCD
  hand remap 0.99x; decode 1.24-1.29x geomean, within 2% of hand; fabric reads to the packed minimum;
  pass within 2% of the best candidate in 32/32; placebo 0.999-1.003x; FA prefill 1.02-1.04x (32 blocks),
  long S within noise.
