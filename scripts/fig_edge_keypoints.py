"""One image with its keypoints, those at a depth edge marked (the edge label of the analysis: prep_edge_share.edge_flags).

Usage: python scripts/fig_edge_keypoints.py --model <sparse model dir> --images <dir> --name <image name>
           --depth-scale <png units per metre> --out <file stem>

<sparse model dir> is a run's saved model (its images carry every keypoint); <dir> holds the frame and its true depth
map in the raw Replica layout (frameNNNNNN.jpg, depthNNNNNN.png).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
from PIL import Image

from prep_edge_share import edge_flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--depth-scale", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output file stem")
    args = ap.parse_args()

    rec = pycolmap.Reconstruction(args.model)
    image = next(im for im in rec.images.values() if im.name == args.name)
    xy = np.array([p.xy for p in image.points2D])
    depth_name = args.name.replace("frame", "depth").replace(".jpg", ".png")
    depth = np.array(Image.open(args.images / depth_name)) / args.depth_scale
    edge = edge_flags(xy - 0.5, depth)[0]  # COLMAP pixel coordinates have the pixel centre at 0.5
    print(f"{args.name}: {len(xy)} keypoints, {edge.sum()} ({100 * edge.mean():.1f} %) at a depth edge")

    rgb = Image.open(args.images / args.name)
    fig, ax = plt.subplots(figsize=(6, 6 * rgb.height / rgb.width))
    ax.imshow(rgb, extent=(0, rgb.width, rgb.height, 0))
    ax.scatter(*xy[~edge].T, s=2.5, color="#56B4E9", lw=0, label="other keypoints")
    ax.scatter(*xy[edge].T, s=9, fc="none", ec="#D55E00", lw=0.6, label="keypoints at a depth edge")
    ax.set_xlim(0, rgb.width)
    ax.set_ylim(rgb.height, 0)
    ax.axis("off")
    ax.legend(fontsize=7, loc="upper right", framealpha=0.9, markerscale=1.5)
    fig.subplots_adjust(0, 0, 1, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.01)


if __name__ == "__main__":
    main()
