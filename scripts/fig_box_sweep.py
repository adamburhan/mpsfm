"""Box scene angle sweep: edge depth error and pose against the median triangulation angle.

Usage: python scripts/fig_box_sweep.py --tables <dir> --out <file stem>

<dir> holds analyze_synthetic.py's box_layouts_common.csv (five layouts, cameras 0.01 m apart) and
box_sweep_common.csv (scene boxes, cameras 0.07 m apart), both written with --common gt_masked gt_maxmix_free_lift.
One point per camera spacing and frame step: the mean over layouts of the per-layout mean over repeats, with the range
over layouts as a bar. An arm is drawn at a point only if it has rows for every layout there. Arms are shifted
sideways a little so the bars can be told apart.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = {  # config -> (label, colour, marker)
    "colmap": ("COLMAP (no depth)", "0.5", "x"),
    "gt_unimodal_robust": ("unimodal robust", "#009E73", "s"),
    "gt_masked": ("masked", "#0072B2", "o"),
    "gt_maxmix_robust_free_lift": ("unpinned robust + lift", "#CC79A7", "^"),
    "gt_maxmix_free_lift": ("unpinned + lift", "#D55E00", "D"),
}
PANELS = [  # (subset, column, factor, title, y label)
    ("edge", "err_median", 100, "edge keypoints", "median depth error [%]"),
    ("edge", "share_err_gt_0.05", 100, "edge keypoints", "more than 5 % off [%]"),
    ("all", "auc@5", 1, "cameras", "pose AUC@5° [%]"),
]
DODGE = 0.035  # arms are shifted sideways by this factor per arm so the bars do not overlap
SOURCES = [("box_layouts_common.csv", None), ("box_sweep_common.csv", "boxes")]  # (file, only this scene)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output file stem")
    args = ap.parse_args()

    runs = defaultdict(list)  # (source, mode, scene, config, subset) -> rows
    for i, (name, only) in enumerate(SOURCES):
        with open(args.tables / name) as f:
            for r in csv.DictReader(f):
                if only is None or r["scene"] == only:
                    runs[(i, r["mode"], r["scene"], r["config"], r["subset"])].append(r)
    points = sorted({k[:2] for k in runs})
    scenes = {p: sorted({k[2] for k in runs if k[:2] == p}) for p in points}

    def per_scene(p, config, subset, col, factor=1.0):
        vals = [[float(r[col]) * factor for r in runs.get((*p, s, config, subset), []) if r[col]] for s in scenes[p]]
        return [np.mean(v) for v in vals] if all(vals) else None

    angle = {p: np.mean([per_scene(p, c, "all", "tri_angle_median_deg") for c in ("gt_masked", "gt_maxmix_free_lift")])
             for p in points}
    points.sort(key=angle.get)
    for p in points:
        print(f"{angle[p]:5.2f} deg: {SOURCES[p[0]][0]} {p[1]}, {len(scenes[p])} layout(s)")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
    for ax, (subset, col, factor, title, ylabel) in zip(axes, PANELS):
        for i, (config, (label, colour, marker)) in enumerate(ARMS.items()):
            pts = [(angle[p], per_scene(p, config, subset, col, factor)) for p in points]
            pts = [(x, v) for x, v in pts if v is not None]
            if not pts:
                continue
            x = [a * (1 + DODGE * (i - (len(ARMS) - 1) / 2)) for a, _ in pts]
            mean = [np.mean(v) for _, v in pts]
            err = [[m - min(v) for m, (_, v) in zip(mean, pts)], [max(v) - m for m, (_, v) in zip(mean, pts)]]
            ax.errorbar(x, mean, yerr=err, color=colour, marker=marker, ms=3, lw=1.1, elinewidth=0.6, label=label)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20], labels=["1", "2", "5", "10", "20"])
        ax.set_xticks([], minor=True)
        ax.set_xlabel("median triangulation angle [°]", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    axes[2].legend(fontsize=6.5, frameon=False, loc="lower right")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
