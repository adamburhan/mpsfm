"""Median depth error against the distance to the nearest depth boundary, from analyze_replica.py's boundary table.

Usage: python scripts/fig_boundary_replica.py --csv <dir>/replica_check_boundary.csv --out <file stem>

One panel for the monocular arms and one for the true-depth arms (gt_*), one line per arm. Each bin's median
is pooled over scenes and modes as the mean of their medians weighted by their point counts.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def pooled(rows):
    """arm -> (bins, n-weighted mean of the bin medians)."""
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    bins = list(dict.fromkeys(r["bin"] for r in rows))
    for r in rows:
        if r["err_median"]:
            a = acc[r["arm"]][r["bin"]]
            a[0] += float(r["err_median"]) * int(r["n"])
            a[1] += int(r["n"])
    return bins, {arm: [v[b][0] / v[b][1] if v[b][1] else np.nan for b in bins] for arm, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True, help="<experiment>_boundary.csv")
    ap.add_argument("--out", type=Path, required=True, help="output file stem")
    args = ap.parse_args()

    with open(args.csv) as f:
        bins, curves = pooled(list(csv.DictReader(f)))
    fig, axes = plt.subplots(1, 2, figsize=(6, 3), sharey=True)
    x = np.arange(len(bins))
    for ax, title, true_depth in zip(axes, ["monocular prior", "true depth prior"], [False, True]):
        for arm, y in sorted(curves.items()):
            if arm.startswith("gt_") == true_depth:
                ax.plot(x, y, "o-", ms=3, lw=1.2, label=arm[3:] if true_depth else arm)
        ax.set_yscale("log")
        ax.set_xticks(x, [b.replace("-inf", "+") for b in bins], fontsize=7)
        ax.set_xlabel("distance to depth boundary [px]", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6)
    axes[0].set_ylabel("median |log depth error|", fontsize=8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
