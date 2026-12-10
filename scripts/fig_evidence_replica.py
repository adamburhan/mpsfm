"""Depth error of misread keypoints against the widest triangulation angle of their track, from analyze_replica.py's
evidence table.

Usage: python scripts/fig_evidence_replica.py --csv <dir>/replica_check_evidence.csv --out <file stem>
           [--pair gt_unimodal gt_maxmix] [--robust gt_unimodal_robust gt_maxmix_robust]

(a) median depth error of the one-mode arm and its two-mode partner; (b) share of keypoints where the two-mode arm
selects the right mode. Each bin is pooled over scenes, modes and repeats as the mean of their medians (and shares)
weighted by their point counts; the first two bins of the table are drawn as one. Bins with fewer than MIN_N pooled
points are skipped. --robust adds the one-mode arm of a second pair to (a).
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np

MIN_N = 30
COLUMNS = ["err_median_unimodal", "err_median_two_modes", "share_improved", "share_selected_right"]
MERGE = {"0-1": "0-2", "1-2": "0-2"}  # table bin -> drawn bin
DARK, MIX, GREY = "#1F2A33", "#7B4B7F", "#6B7780"  # as in fig_method.py
LABEL, ANNOT = 7.5, 7  # pt: axis labels, annotations and ticks

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "DejaVu Serif"], "mathtext.fontset": "cm",
    "font.size": LABEL, "axes.labelsize": LABEL, "xtick.labelsize": ANNOT, "ytick.labelsize": ANNOT,
    "axes.linewidth": 0.6, "pdf.fonttype": 42,
})


def pooled(rows):
    """drawn bin -> (points per run, n-weighted mean of each column, nan where no row has a value)."""
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    total = defaultdict(int)
    for r in rows:
        b = MERGE.get(r["bin"], r["bin"])
        total[b] += int(r["n"])
        for c in COLUMNS:
            if r[c]:
                a = acc[b][c]
                a[0] += float(r[c]) * int(r["n"])
                a[1] += int(r["n"])
    bins = list(dict.fromkeys(MERGE.get(r["bin"], r["bin"]) for r in rows))
    repeats = max(len({r["repeat"] for r in rows}), 1)
    return {
        b: (total[b] / repeats, [acc[b][c][0] / acc[b][c][1] if acc[b][c][1] else np.nan for c in COLUMNS])
        for b in bins
    }


def read(path, pair):
    with open(path) as f:
        table = pooled([r for r in csv.DictReader(f) if [r["unimodal"], r["two_modes"]] == pair])
    print("bin n_per_run " + " ".join(COLUMNS) + f" (pooled, {' vs '.join(pair)})")
    for b, (n, v) in table.items():
        print(b, f"{n:.0f}", " ".join("" if np.isnan(x) else f"{x:.4f}" for x in v))
    return table


def percent(log_err):
    return 100 * (np.exp(log_err) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True, help="<experiment>_evidence.csv")
    ap.add_argument("--out", type=Path, required=True, help="output file stem")
    ap.add_argument("--pair", nargs=2, default=["gt_unimodal", "gt_maxmix"], help="one-mode and two-mode arm")
    ap.add_argument("--robust", nargs=2, help="second pair; its one-mode arm is added to (a)")
    args = ap.parse_args()

    table = read(args.csv, args.pair)
    bins = [b for b, (n, _) in table.items() if n >= MIN_N]
    x = np.arange(len(bins))
    v = np.array([table[b][1] for b in bins]).reshape(-1, len(COLUMNS))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5))
    one, two = percent(v[:, 0]), percent(v[:, 1])
    axes[0].plot(x, one, "o--", ms=3, lw=1.2, color=DARK)
    axes[0].plot(x, two, "o-", ms=3, lw=1.2, color=MIX)
    axes[0].annotate("one mode", (x[1], one[1]), (6, 4), textcoords="offset points", color=DARK, fontsize=ANNOT)
    axes[0].annotate("two modes", (x[0], two[0]), (6, 8), textcoords="offset points", color=MIX, fontsize=ANNOT)
    if args.robust:
        rob = read(args.csv, args.robust)
        y = percent(np.array([rob[b][1][0] if b in rob else np.nan for b in bins]))
        axes[0].plot(x, y, "o:", ms=3, lw=1.2, color=GREY)
        axes[0].annotate("robust configuration", (x[0], y[0]), (6, 5), textcoords="offset points", color=GREY, fontsize=ANNOT)
    axes[0].set_ylim(0, None)
    axes[0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    axes[0].set_ylabel("median depth error [%]")
    for i, b in enumerate(bins):  # keypoints behind each point
        axes[0].text(i, -0.15, f"{table[b][0]:,.0f}", transform=axes[0].get_xaxis_transform(), ha="center", va="top",
                     fontsize=ANNOT - 1, color=GREY)
    axes[0].text(-0.02, -0.15, "keypoints", transform=axes[0].transAxes, ha="right", va="top", fontsize=ANNOT - 1,
                 color=GREY)
    axes[1].plot(x, 100 * v[:, 3], "o-", ms=3, lw=1.2, color=MIX)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("correct mode chosen [%]")
    for ax, tag in zip(axes, "ab"):
        ax.set_xticks(x, [b.replace("-inf", "+").replace("-", "\u2013") for b in bins])
        ax.set_xlabel("widest triangulation angle [deg]", labelpad=17)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#E3E6E9", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(f"({tag})", loc="left", fontsize=LABEL + 0.5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(w_pad=2)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
