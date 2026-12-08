"""Start-time lag between workgroups that share a tile on the same XCD (from the dispatch probe).

For each pair of same-XCD workgroups that read the same A (or B) tile and overlap in time, the
start-time difference divided by the median workgroup duration. Near 0 = the two run their K loops
in lockstep (the second can hit in L2); near 0.5+ = they are at different K positions.

Usage: python bench/sharer_lag.py <dispatch_run_dir>
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from gemm_baseline import SHAPES  # noqa: E402
from dispatch_xcd import tile_coords  # noqa: E402


def main():
    d = sys.argv[1]
    print("shape\toperand\tpairs\tlag_median\tfrac_lag_lt_0.1")
    for name, M, N, K, bm, bn, bk, warps in SHAPES:
        m = np.load(os.path.join(d, f"{name}.npy"))
        x, t0, t1 = m[:, 0], m[:, 2], m[:, 3]
        dur = np.median(t1 - t0)
        pm, pn = tile_coords(-(-M // bm), -(-N // bn))
        for lab, tile in (("A", pm), ("B", pn)):
            lags = []
            for xx in np.unique(x):
                idx = np.nonzero(x == xx)[0]
                for tv in np.unique(tile[idx]):
                    g = idx[tile[idx] == tv]
                    s, e = t0[g], t1[g]
                    ov = (s[:, None] < e[None, :]) & (s[None, :] < e[:, None])
                    np.fill_diagonal(ov, False)
                    lags.extend((np.abs(s[:, None] - s[None, :])[ov] / dur).tolist())
            lags = np.array(lags)
            med = np.median(lags) if len(lags) else float("nan")
            fr = np.mean(lags < 0.1) if len(lags) else float("nan")
            print(f"{name}\t{lab}\t{len(lags)}\t{med:.2f}\t{fr:.2f}")


if __name__ == "__main__":
    main()
