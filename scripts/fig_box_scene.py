"""Box scene overview: the middle frame, its true depth, and a top view of the layout with the cameras.

Usage: python scripts/fig_box_scene.py --scene <raw scene dir> [--close <raw scene dir>] --out <file stem>

<raw scene dir> is the output of make_box_scene.py (scene.json, traj.txt, results/). --close adds the camera line of a
second scene with the same layout to the top view, drawn below the first.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def cam_xy(scene):
    traj = np.loadtxt(scene / "traj.txt").reshape(-1, 4, 4)
    return traj[:, 0, 3], traj[:, 1, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--close", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="output file stem")
    args = ap.parse_args()

    meta = json.loads((args.scene / "scene.json").read_text())
    mid = meta["n_frames"] // 2
    rgb = Image.open(args.scene / "results" / f"frame{mid:06d}.jpg")
    depth = np.array(Image.open(args.scene / "results" / f"depth{mid:06d}.png")) / meta["intrinsics"]["scale"]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.9), width_ratios=[1, 1.07, 0.9], constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title("image", fontsize=9)
    im = axes[1].imshow(depth, cmap="viridis_r")
    axes[1].set_title("true depth", fontsize=9)
    cb = fig.colorbar(im, ax=axes[1], fraction=0.03, pad=0.02)
    cb.set_label("m", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    for ax in axes[:2]:
        ax.set_xticks([])
        ax.set_yticks([])

    ax = axes[2]
    wall, half = meta["wall_dist"], 3.0
    ax.plot([-half, half], [wall, wall], color="k", lw=2.5)
    ax.text(-half + 0.1, wall - 0.12, "wall", fontsize=7, va="top")
    for b in meta["boxes"]:
        x0, x1, y0, y1 = b["extent"][:4]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc="0.75" if b["on"] is None else "0.45", ec="k", lw=0.5))
    x, y = cam_xy(args.scene)
    f, w = meta["intrinsics"]["fx"], meta["intrinsics"]["w"]
    reach = wall * (w / 2) / f
    for side in (-1, 1):
        ax.plot([x[mid], x[mid] + side * reach], [y[mid], wall], color="0.5", lw=0.6, ls=":")
    lines = [(x, y, meta["spacing"], "C0")]
    if args.close:  # drawn below the first line
        xc, yc = cam_xy(args.close)
        lines.append((xc, yc - 0.3, json.loads((args.close / "scene.json").read_text())["spacing"], "C1"))
    for cx, cy, spacing, colour in lines:
        ax.plot(cx, cy, "o", ms=1.6, color=colour)
        ax.text(cx.max() + 0.15, cy[0], f"{len(cx)} cameras, {spacing:g} m apart", fontsize=6, color=colour, va="center")
    ax.set_xlim(-half, half)
    ax.set_ylim(-0.6, wall + 0.15)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]", fontsize=8)
    ax.set_ylabel("distance [m]", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("top view", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
