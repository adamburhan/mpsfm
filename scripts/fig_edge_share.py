"""Pose AUC and depth error against the share of edge tracks (experiments edge_p000 ... edge_p100).

Usage: python scripts/fig_edge_share.py --root <dir> --out <file stem>

<dir> holds, per level, table.py's <experiment>.csv (pose AUC at 1 degree, mean over repeats) and analyze_replica.py's
<experiment>_geometry.csv (median depth error over all keypoints of a run, averaged over scenes and repeats).
Arms missing from an input are skipped.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LEVELS = ["000", "025", "050", "075", "100"]


def read_rows(path):
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output file stem")
    args = ap.parse_args()

    auc, err = defaultdict(dict), defaultdict(dict)
    for lv in LEVELS:
        for r in read_rows(args.root / f"edge_p{lv}.csv"):
            if r["AUC-mmax@1_mean"]:
                auc[r["config"]][lv] = float(r["AUC-mmax@1_mean"])
        per_run = defaultdict(list)
        for r in read_rows(args.root / f"edge_p{lv}_geometry.csv"):
            if r["subset"] == "all" and r["err_median"]:
                per_run[r["config"]].append(float(r["err_median"]))
        for arm, v in per_run.items():
            err[arm][lv] = np.mean(v)
    x = [int(lv) for lv in LEVELS]
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    colour = {arm: f"C{i}" for i, arm in enumerate(sorted(set(auc) | set(err)))}  # same arm, same colour
    for ax, data, ylabel in zip(axes, (auc, err), ("pose AUC@1° [%]", "median |log depth error|")):
        for arm in sorted(data):
            y = [data[arm].get(lv, np.nan) for lv in LEVELS]
            ax.plot(x, y, "o-", ms=3, lw=1.2, color=colour[arm], label=arm.removeprefix("gt_"))
        ax.set_xticks(x)
        ax.set_xlabel("edge tracks [%]", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6)
    axes[0].set_title("pose", fontsize=9)
    axes[1].set_title("depth", fontsize=9)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
