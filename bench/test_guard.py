"""Does the run-time guard pick the identity mapping when the consecutive sharers span > 10(X-1) programs?

2-D kernel: program (x, y) reads X[y] (shared by all x) and records the XCD it ran on. Under the identity
mapping, logical (x, y) runs on XCD (x + y*nx + r) mod X; under the remap, logical programs are in
contiguous chunks per XCD. For nx = 8 (remap expected) and nx = 64 (identity expected), print the
fraction of programs whose XCD matches the identity prediction for the best r.
Usage: python bench/test_guard.py
"""
import torch
import triton
import triton.language as tl


@triton.jit
def k(X, OUT):
    x = tl.program_id(0)
    y = tl.program_id(1)
    nx = tl.num_programs(0)
    v = tl.load(X + y)
    xcc = tl.inline_asm_elementwise("s_getreg_b32 $0, hwreg(20, 0, 4)", "=r", [], dtype=tl.int32, is_pure=False,
                                    pack=1)
    tl.store(OUT + y * nx + x, xcc + v)  # X is all zeros


X = torch.zeros(4096, device="cuda", dtype=torch.int32)
for nx, ny in [(8, 300), (32, 100), (50, 60), (51, 60), (64, 60), (128, 30)]:
    for mode in ("off", "auto", "force"):
        out = torch.empty(nx * ny, device="cuda", dtype=torch.int32)
        h = k[(nx, ny)](X, out, xcd_placement=mode)
        lin = torch.arange(nx * ny, device="cuda")
        ident = max(float(((lin + r) % 6 == out).float().mean()) for r in range(6))
        print(f"nx={nx:4d} mode={mode:5s} identity-match={ident:.3f}")
