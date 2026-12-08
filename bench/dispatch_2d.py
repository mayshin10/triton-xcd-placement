"""Dispatch order of 2-D and 3-D grids: which XCD runs program (x, y, z)?

Each program records HW_REG_XCC_ID. For every grid, tests the hypothesis that the hardware linearizes the
grid x-fastest, h = x + y*gx + z*gx*gy, and dispatches round-robin, XCD = (h + r) mod X for one offset r
per launch, against the alternatives that only x (or x + y) decide. Several launches per grid show whether
r changes between launches.

Usage: python bench/dispatch_2d.py --out <dir>
"""
import argparse
import json
import os
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(__file__))
from hwinfo import device_info  # noqa: E402

GRIDS = [(7, 5, 1), (64, 3, 1), (5, 4, 3), (1, 10, 1), (13, 1, 7), (100, 37, 1), (6, 6, 6), (1000, 2, 1)]
LAUNCHES = 4


@triton.jit
def probe(out, gx, gy):
    x = tl.program_id(0)
    y = tl.program_id(1)
    z = tl.program_id(2)
    xcc = tl.inline_asm_elementwise("s_getreg_b32 $0, hwreg(20, 0, 4)", "=r", [], dtype=tl.int32, is_pure=False,
                                    pack=1)
    tl.store(out + (z * gy + y) * gx + x, xcc)


def best_match(xcc, key, nx):
    return max(float(((key + r) % nx == xcc).float().mean()) for r in range(nx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    nx = int(device_info()["num_xcd"])
    res = []
    for gx, gy, gz in GRIDS:
        n = gx * gy * gz
        z, y, x = torch.meshgrid(torch.arange(gz), torch.arange(gy), torch.arange(gx), indexing="ij")
        lin = (x + y * gx + z * gx * gy).flatten().cuda()
        for launch in range(LAUNCHES):
            out = torch.full((n, ), -1, device="cuda", dtype=torch.int32)
            probe[(gx, gy, gz)](out, gx, gy)
            torch.cuda.synchronize()
            offs = [r for r in range(nx) if bool(((lin + r) % nx == out).all())]
            rec = {"grid": [gx, gy, gz], "launch": launch, "linear_xfastest": best_match(out, lin, nx),
                   "x_only": best_match(out, x.flatten().cuda(), nx),
                   "x_plus_y": best_match(out, (x + y).flatten().cuda(), nx),
                   "exact_offset": offs[0] if offs else None, "first_xcds": out[:12].tolist()}
            res.append(rec)
            print(json.dumps(rec), flush=True)
    json.dump(res, open(os.path.join(args.out, "dispatch_2d.json"), "w"), indent=1)
    ok = all(r["linear_xfastest"] == 1.0 for r in res)
    print("hypothesis XCD = (x + y*gx + z*gx*gy + r) mod X holds for every launch:", ok)


if __name__ == "__main__":
    main()
