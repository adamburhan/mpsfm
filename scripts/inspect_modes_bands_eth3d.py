"""Follow-up tables from inspect_modes_eth3d.py's labels_<scene>.npz: second-mode match at several bands, which mode
is closer to the reference, and the read error of unflagged keypoints.

Usage: python scripts/inspect_modes_bands_eth3d.py <dir with labels_*.npz> [--scenes]
"""
import glob, sys
import numpy as np

d = sys.argv[1]
L = {f.split("labels_")[1][:-4]: dict(np.load(f)) for f in sorted(glob.glob(f"{d}/labels_*.npz"))}
P = {k: np.concatenate([l[k] for l in L.values()]) for k in next(iter(L.values()))}
GROUPS = [(0.05, 0.10, "5-10 %"), (0.10, 0.20, "10-20 %"), (0.20, np.inf, ">20 %"), (0.05, np.inf, "all misreads")]

def pct(m, among):
    return f"{100 * m[among].mean():5.1f}" if among.any() else "    -"

def table(lab, name):
    a, e2, f = np.abs(lab["e_read"]), np.abs(np.nan_to_num(lab["e_m2"], nan=np.inf)), lab["flagged"]
    n = len(a)
    print(f"\n{name}: {n} valid keypoints, misread {100 * (a > 0.05).mean():.1f} %, flagged {100 * f.mean():.1f} %")
    print("group            n  share  flagged | of flagged: m2 within 5/10/20 %  m2 closer than read | of all: within 5/10/20 % | ref in patch/full")
    for lo, hi, g in GROUPS:
        m = (a >= lo) & (a < hi)
        mf = m & f
        print(f"{g:12s} {m.sum():7d} {100 * m.mean():5.1f}  {pct(f, m)}   |   {pct(e2 < 0.05, mf)} {pct(e2 < 0.10, mf)} {pct(e2 < 0.20, mf)}    {pct(e2 < a, mf)}"
              f"   |  {pct(e2 < 0.05, m)} {pct(e2 < 0.10, m)} {pct(e2 < 0.20, m)}  | {pct(lab['in_patch'], m)} {pct(lab['in_full'], m)}")
    ok = a <= 0.05
    print(f"read correctly: flagged {pct(f, ok)} %; of those the second mode is also within 5 %: {pct(e2 < 0.05, ok & f)}")
    # read accuracy away from flagged keypoints: the prior's own error under one scale per image
    q = np.quantile(a[~f], [0.5, 0.75, 0.9])
    print(f"unflagged keypoints |read error|: median {100*q[0]:.1f} %, p75 {100*q[1]:.1f} %, p90 {100*q[2]:.1f} %; beyond 5/10/20 %: {pct(a > 0.05, ~f)} {pct(a > 0.10, ~f)} {pct(a > 0.20, ~f)}")

table(P, f"pooled over {len(L)} scenes ({', '.join(L)})")
if "--scenes" in sys.argv:
    for s, l in L.items():
        table(l, s)
