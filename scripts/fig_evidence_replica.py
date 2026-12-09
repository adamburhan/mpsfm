"""Depth error of misread keypoints against the widest triangulation angle of their track, from analyze_replica.py's
evidence table.

Usage: python scripts/fig_evidence_replica.py --csv <dir>/replica_check_evidence.csv --out <file stem>
           [--pair gt_unimodal gt_maxmix]

Left: median depth error of the unimodal arm and its two-mode partner; right: share of keypoints where the two-mode
arm selects the right mode. Each bin is pooled over scenes, modes and repeats as the mean of their medians (and
shares) weighted by their point counts; bins with fewer than MIN_N pooled points are skipped.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MIN_N = 30
COLUMNS = ["err_median_unimodal", "err_median_two_modes", "share_improved", "share_selected_right"]


def pooled(rows):
    """bin -> (total n, n-weighted mean of each column, nan where no row has a value)."""
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    total = defaultdict(int)
    for r in rows:
        total[r["bin"]] += int(r["n"])
        for c in COLUMNS:
            if r[c]:
                a = acc[r["bin"]][c]
                a[0] += float(r[c]) * int(r["n"])
                a[1] += int(r["n"])
    bins = list(dict.fromkeys(r["bin"] for r in rows))
    return {b: (total[b], [acc[b][c][0] / acc[b][c][1] if acc[b][c][1] else np.nan for c in COLUMNS]) for b in bins}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True, help="<experiment>_evidence.csv")
    ap.add_argument("--out", type=Path, required=True, help="output file stem")
    ap.add_argument("--pair", nargs=2, default=["gt_unimodal", "gt_maxmix"], help="unimodal and two-mode arm")
    args = ap.parse_args()

    with open(args.csv) as f:
        rows = [r for r in csv.DictReader(f) if [r["unimodal"], r["two_modes"]] == args.pair]
    table = pooled(rows)
    print("bin n " + " ".join(COLUMNS) + f" (pooled, {' vs '.join(args.pair)})")
    for b, (n, v) in table.items():
        print(b, n, " ".join("" if np.isnan(x) else f"{x:.4f}" for x in v))
    bins = [b for b, (n, _) in table.items() if n >= MIN_N]
    x = np.arange(len(bins))
    v = np.array([table[b][1] for b in bins]).reshape(-1, len(COLUMNS))
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.8))
    axes[0].plot(x, 100 * (np.exp(v[:, 0]) - 1), "o-", ms=3, lw=1.2, label="unimodal")
    axes[0].plot(x, 100 * (np.exp(v[:, 1]) - 1), "o-", ms=3, lw=1.2, label="max-mixture")
    axes[0].set_ylabel("median depth error of\nmisread keypoints [%]", fontsize=8)
    axes[0].legend(fontsize=6)
    axes[1].plot(x, 100 * v[:, 3], "o-", ms=3, lw=1.2)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("right mode chosen [%]", fontsize=8)
    for ax in axes:
        ax.set_xticks(x, [b.replace("-inf", "+") for b in bins], fontsize=7)
        ax.set_xlabel("widest triangulation angle [deg]", fontsize=8)
        ax.tick_params(labelsize=7)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
