"""Two-panel figure of depth ambiguity at one keypoint: image crop and the predicted depth the pipeline reads.

Usage (inside the container):
    python scripts/fig_discontinuity.py --key office3:1121:321 --labels chair floor --out <file stem>

Replica, sparse set 0, monocular prior (thesis/maxmix). A and B are the depth-map pixels inside the mixture patch,
nearest to the keypoint, on the near and far fitted mode.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image as PILImage

CROP = 120  # image pixels shown around the keypoint
MODE_TOL = 0.05  # a pixel is on a mode if its depth is within 5 % of it
LABEL_OFFSET = 30  # image pixels from a dot to its label


def pick_pixels(dmap, valid, kp_map, radius, modes):
    """(row, col, depth) of the patch pixel nearest the keypoint on each mode, near mode first, or None.
    Interior pixels (all 8 neighbours valid and on the same mode) are preferred, so A and B sit off the edge."""
    u, v = int(np.floor(kp_map[0])), int(np.floor(kp_map[1]))
    d = np.arange(-radius, radius + 1)
    dv, du = np.meshgrid(d, d, indexing="ij")
    disk = dv**2 + du**2 <= radius**2
    rows, cols = v + dv[disk], u + du[disk]
    inb = (rows >= 0) & (rows < dmap.shape[0]) & (cols >= 0) & (cols < dmap.shape[1])
    rows, cols = rows[inb], cols[inb]
    ok = valid[rows, cols] & (dmap[rows, cols] > 0)
    rows, cols = rows[ok], cols[ok]
    dist = np.hypot(cols + 0.5 - kp_map[0], rows + 0.5 - kp_map[1])
    h, w = dmap.shape
    on_map = {m: valid & (dmap > 0) & (np.abs(dmap / m - 1) <= MODE_TOL) for m in modes}
    out = []
    for m in sorted(modes):
        on = np.flatnonzero(on_map[m][rows, cols])
        if not len(on):
            return None
        inner = (rows[on] > 0) & (rows[on] < h - 1) & (cols[on] > 0) & (cols[on] < w - 1)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                inner &= on_map[m][(rows[on] + dr).clip(0, h - 1), (cols[on] + dc).clip(0, w - 1)]
        if inner.any():
            on = on[inner]
        i = on[np.argmin(dist[on])]
        out.append((int(rows[i]), int(cols[i]), float(dmap[rows[i], cols[i]])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, help="scene:imid:p2d")
    ap.add_argument("--labels", nargs=2, required=True, help="near and far surface")
    ap.add_argument("--out", type=Path, required=True, help="output file stem")
    args = ap.parse_args()

    # mpsfm imports after numpy and matplotlib: pycolmap loaded first makes matplotlib's ft2font abort
    from mpsfm.data_proc.replica import ReplicaDataset, ReplicaParser
    from mpsfm.sfm.mapper import MpsfmMapper
    from mpsfm.utils.tools import load_cfg
    from mpsfm.vars import gvars

    scene, imid, p2d = args.key.split(":")
    imid, p2d = int(imid), int(p2d)
    parser = ReplicaParser(scene)
    with open(ReplicaDataset.testsets / scene / "sparse.yaml") as f:
        ref_imids = yaml.safe_load(f)[0]
    conf = load_cfg(gvars.SFM_CONFIG_DIR / "thesis/maxmix.yaml", return_name=False)
    conf.verbose = 0
    conf.extract = []
    MpsfmMapper.freeze_conf = False
    mapper = MpsfmMapper(
        conf=conf,
        references=[parser.rec.images[i].name for i in ref_imids],
        cache_dir=parser.dataset.default_cache_dir / scene,
        sfm_outputs_dir=args.out.parent / "sfm_tmp" / scene,
        scene_parser=parser,
        ref_imids=ref_imids,
    )
    image = mapper.mpsfm_rec.images[imid]
    if image.name != parser.image_name(imid):
        sys.exit(f"mapper image {image.name} is not {parser.image_name(imid)}")
    depth = image.depth
    modes = depth.mixture["modes"][p2d]
    if abs(np.log(modes[1]) - np.log(modes[0])) <= 1e-9:
        sys.exit(f"{args.key}: the keypoint has no second mode")

    kp = depth.kps[p2d]  # COLMAP coordinates: pixel i spans [i, i + 1)
    sx, sy = depth.camera.sx, depth.camera.sy
    dmap = depth.data_prior
    picks = pick_pixels(dmap, depth.valid, (kp[0] * sx, kp[1] * sy), depth.conf.mixture_radius, modes)
    if picks is None:
        sys.exit(f"{args.key}: no patch pixel within {MODE_TOL:.0%} of both modes {modes}")

    rgb = np.array(PILImage.open(parser.rgb_dir / image.name).convert("RGB"))
    h, w = rgb.shape[:2]
    x0 = int(np.clip(np.floor(kp[0]) - CROP // 2, 0, w - CROP))
    y0 = int(np.clip(np.floor(kp[1]) - CROP // 2, 0, h - CROP))
    x1, y1 = x0 + CROP, y0 + CROP
    c0, c1 = int(np.floor(x0 * sx)), int(np.ceil(x1 * sx))
    r0, r1 = int(np.floor(y0 * sy)), int(np.ceil(y1 * sy))
    crop = dmap[r0:r1, c0:c1]

    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    fig.subplots_adjust(left=0.01, right=0.86, bottom=0.02, top=0.9, wspace=0.06)  # equal panels, bar outside
    axes[0].imshow(rgb[y0:y1, x0:x1], extent=(x0, x1, y1, y0), interpolation="nearest")
    im = axes[1].imshow(
        crop, extent=(c0 / sx, c1 / sx, r1 / sy, r0 / sy), interpolation="nearest", cmap="viridis",
        vmin=crop[crop > 0].min(), vmax=crop.max(),
    )
    fig.colorbar(im, cax=axes[1].inset_axes([1.04, 0.0, 0.05, 1.0]), label="depth [m]")
    outline = [pe.withStroke(linewidth=2, foreground="black")]
    texts = []
    for ax, title in zip(axes, ["image", "predicted depth"]):
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=9)
        ax.plot(kp[0], kp[1], "+", color="white", ms=10, mew=1.5)
        dots = np.array([[(c + 0.5) / sx, (r + 0.5) / sy] for r, c, _ in picks])
        for k, (letter, label, (_, _, d)) in enumerate(zip("AB", args.labels, picks)):
            ax.plot(*dots[k], "o", ms=4, mfc="white", mec="black", mew=0.6)
            # label on the dot's own side: away from the other dot, with a leader line
            u = (dots[k] - dots[1 - k]) / np.linalg.norm(dots[k] - dots[1 - k])
            ha = "left" if u[0] > 0.3 else "right" if u[0] < -0.3 else "center"
            va = "top" if u[1] > 0.3 else "bottom" if u[1] < -0.3 else "center"  # image y points down
            texts.append(ax.annotate(
                f"{letter}: {label}, {d:.2f} m", dots[k], xytext=dots[k] + LABEL_OFFSET * u, ha=ha, va=va,
                color="white", fontsize=8, path_effects=outline,
                arrowprops=dict(arrowstyle="-", color="white", lw=0.8),
            ))
    print(f"{args.key}: modes {np.round(modes, 3).tolist()}; " + "; ".join(
        f"{letter} map pixel (row {r}, col {c}) {d:.3f} m" for letter, (r, c, d) in zip("AB", picks)))
    # keep every label inside its panel
    fig.canvas.draw()
    for t in texts:
        box, panel = t.get_window_extent(), t.axes.get_window_extent()
        shift = np.array([max(0, panel.x0 + 2 - box.x0) - max(0, box.x1 - panel.x1 + 2),
                          max(0, panel.y0 + 2 - box.y0) - max(0, box.y1 - panel.y1 + 2)])
        t.xyann = t.axes.transData.inverted().transform(t.axes.transData.transform(t.xyann) + shift)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
