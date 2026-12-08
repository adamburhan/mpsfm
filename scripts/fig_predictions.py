"""Three-panel figure of one image and its cached Metric3D v2 predictions: image | depth | normals.

Usage (inside the container):
    python scripts/fig_predictions.py --dataset eth3d --scene kicker --out <file stem> [--image <imid or name>]

Predictions are read from <cache_dir>/<scene>/metric3dv2.h5 and drawn at their own resolution over the image's extent.
Normals are coloured as ((nx, -ny, -nz) + 1) / 2 for the OpenCV camera frame (x right, y down, z forward): red to the
right, green up, blue towards the camera; --flip-normals negates them first.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image as PILImage


def normal_colours(normals, flip=False):
    """Unit normals to RGB in [0, 1]; zero-length normals are black."""
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    n = np.where(norm > 0, normals / np.where(norm > 0, norm, 1), 0) * (-1 if flip else 1)
    rgb = (np.stack([n[..., 0], -n[..., 1], -n[..., 2]], axis=-1) + 1) / 2
    return np.where(norm > 0, rgb.clip(0, 1), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["replica", "eth3d"], default="eth3d")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--mode", help="test-set file (default sparse for replica, all for eth3d)")
    ap.add_argument("--image", help="image id or name (default: middle image of set 0)")
    ap.add_argument("--flip-normals", action="store_true")
    ap.add_argument("--out", type=Path, required=True, help="output file stem")
    args = ap.parse_args()
    mode = args.mode or ("sparse" if args.dataset == "replica" else "all")

    # mpsfm imports after numpy and matplotlib: pycolmap loaded first makes matplotlib's ft2font abort
    from mpsfm.utils.io import get_mono_map

    if args.dataset == "replica":
        from mpsfm.data_proc.replica import ReplicaDataset as Dataset
        from mpsfm.data_proc.replica import ReplicaParser as Parser
    else:
        from mpsfm.data_proc.eth3d import ETH3DDataset as Dataset
        from mpsfm.data_proc.eth3d import ETH3DParser as Parser
    parser = Parser(args.scene)
    with open(Dataset.testsets / args.scene / f"{mode}.yaml") as f:
        ref_imids = yaml.safe_load(f)[0]
    if args.image is None:
        name = parser.image_name(ref_imids[len(ref_imids) // 2])
    else:
        name = parser.image_name(int(args.image)) if args.image.isdigit() else args.image

    rgb = np.array(PILImage.open(parser.rgb_dir / name).convert("RGB"))
    pred = get_mono_map(Dataset.default_cache_dir / args.scene / "metric3dv2.h5", name)
    print(f"{name}: " + ", ".join(f"{k} {v.shape}" for k, v in pred.items()))
    print(f"median cached n_z {np.median(pred['normals'][..., 2]):.3f} (negative: surfaces face the camera)")

    h, w = rgb.shape[:2]
    extent = (0, w, h, 0)  # every panel over the image's extent, each map at its own resolution
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 1.9))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.88, wspace=0.42)  # room for the colourbar
    axes[0].imshow(rgb, extent=extent)
    im = axes[1].imshow(pred["depth"], extent=extent, interpolation="nearest", cmap="viridis")
    cbar = fig.colorbar(im, cax=axes[1].inset_axes([1.03, 0.0, 0.05, 1.0]))
    cbar.set_label("depth [m]", fontsize=7)
    cbar.ax.tick_params(labelsize=7)
    axes[2].imshow(normal_colours(pred["normals"], args.flip_normals), extent=extent, interpolation="nearest")
    for ax, title in zip(axes, ["image", "predicted depth", "predicted normals"]):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=9)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
