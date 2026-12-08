# Reuse-Aware Workgroup Placement for Chiplet-based GPUs

EECE 578A (2026W) course project, Minyoung Shin. Report: [`final/final.pdf`](final/final.pdf).

A pass in Triton's AMD backend, `tritonamdgpu-xcd-placement`, reads the div/rem chains on
`program_id` as mixed-radix digits, finds which programs read the same data, and remaps
`program_id` so that those programs run on the same XCD (die) of an MI300. The whole compiler
change is [`patches/xcd-placement.patch`](patches/xcd-placement.patch) (pass, options, lit test),
on Triton commit [`env/triton_commit.txt`](env/triton_commit.txt).

| Path | What |
| --- | --- |
| `patches/` | The compiler change (`XCDPlacement.cpp` and its registration) |
| `bench/` | Tests, evaluation and plotting scripts |
| `jobs/` | Slurm jobs (Nibi, Alliance Canada); `scripts/` holds paths and build scripts |
| `results/` | Raw measurements (CSV) and IR of every run |
| `final/` | Report (`final.tex`, `final.pdf`, figures) |
| `demo/` | Live demo (`DEMO.md`) |
| `logs/` | AI session logs (`ai_sessions/`) and agent log (`agent_log.md`) |

Jobs 00-13 and `results/{baseline,static,l2,latency,...}` belong to the first idea
(per-operand pipelining buffers), a negative result explained in the report.

## Reproduce

**1. Main figures from the raw data (no GPU, seconds).** Figures 3 and 4 of the report:

```sh
pip install matplotlib
python bench/plot_xcd_placement.py results/xcd_pass/eval-20261201-29188991
# -> fig_gemm.pdf, fig_decode.pdf, table_gemm.csv, table_decode.csv in that directory
```

**2. Rebuild the compiler and rerun on an MI300A (Nibi).** Runs in AMD's `rocm/pytorch`
container (tag in `env/image_tag.txt`); large files go to `/scratch/$USER/compiler`.
Replace `<acct>` with your Slurm account.

```sh
git clone https://github.com/triton-lang/triton.git triton
git -C triton checkout $(cat env/triton_commit.txt)
git -C triton apply ../patches/xcd-placement.patch
sbatch --account=<acct> jobs/01_build.sbatch        # container + patched Triton (CPU, ~1-2 h)
sbatch --account=<acct> jobs/14_build_pass.sbatch   # lit test of the pass (CPU)
sbatch --account=<acct> jobs/15_test_pass.sbatch    # bijection + correctness vs PyTorch (1 GPU, ~3 min)
sbatch --account=<acct> jobs/17_eval_pass.sbatch    # GEMM + GQA decode evaluation (1 GPU, ~20 min)
python bench/plot_xcd_placement.py results/xcd_pass/eval-<date>-<jobid>
```

Other results of the report: pass decisions (`jobs/16_compile_pass.sbatch`), flash attention
(`jobs/21_fa_pass.sbatch`), hardware counters (`jobs/19_profile_pass.sbatch`), compile time
(`jobs/24_compile_time.sbatch`). The pass is on per launch with
`kernel[grid](..., xcd_placement="auto")` (`off`, `analyze`, `auto`, `force`, `placebo`).

**Report:** `cd final && latexmk -pdf final.tex`.

## AI Usage

Claude Code was used throughout (see the AI Use section of the report). Full session logs:
[`logs/ai_sessions/`](logs/ai_sessions/). Token counts from the logs (`scripts/ai_usage.py exact logs/ai_sessions/*.jsonl`):

| session | started | model(s) | API calls | input | cache write | cache read | output |
|---|---|---|---:|---:|---:|---:|---:|
| 1c8b8446 | 2026-11-13 10:35 | claude-opus-5-5 | 239 | 608 | 607,961 | 32,360,518 | 240,872 |
| 113d96be | 2026-12-08 02:00 | claude-opus-5-5 | 113 | 294 | 174,584 | 14,739,717 | 88,629 |
| 6e632cae | 2026-12-04 10:35 | claude-opus-5-5 | 13 | 30 | 37,330 | 687,589 | 6,293 |
| 8e496d0c | 2026-12-01 05:18 | claude-haiku-5-5, claude-opus-5-5 | 293 | 700 | 677,714 | 97,644,388 | 350,273 |
| 91b39965 | 2026-12-04 09:00 | claude-opus-5-5 | 45 | 116 | 100,903 | 3,657,520 | 31,165 |
| 95c03c89 | 2026-12-04 02:51 | claude-opus-5-5 | 58 | 144 | 369,774 | 6,873,841 | 48,149 |
| 9a59ff58 | 2026-11-14 00:13 | ? | 0 | 0 | 0 | 0 | 0 |
| aad89b4d | 2026-11-14 00:15 | claude-opus-5-5 | 2 | 6 | 18,930 | 65,618 | 1,585 |
| bc680f21 | 2026-12-04 08:49 | claude-opus-5-5 | 6 | 12 | 25,622 | 251,519 | 3,568 |
| c79e2356 | 2026-12-01 06:48 | claude-opus-5-5 | 4 | 8 | 26,328 | 166,032 | 2,127 |
| d03b88c6 | 2026-12-07 11:36 | claude-opus-5-5 | 9 | 18 | 55,334 | 533,881 | 4,630 |
| e2655509 | 2026-12-04 08:57 | claude-opus-5-5 | 4 | 8 | 23,525 | 157,233 | 1,460 |
| f5bae56b | 2026-12-04 02:33 | claude-opus-5-5 | 68 | 154 | 267,356 | 7,587,101 | 46,449 |
| fe19f6a0 | 2026-10-24 04:53 | claude-opus-5-5 | 181 | 382 | 250,210 | 29,932,492 | 143,322 |
| **total** | | | 1035 | 2,480 | 2,635,571 | 194,657,449 | 968,522 |
