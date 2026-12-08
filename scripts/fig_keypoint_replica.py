"""Single-keypoint sheets for the true-depth arms of a Replica experiment.

Usage (inside the container):
    python scripts/fig_keypoint_replica.py <experiment> --out <dir> [--keys scene:imid:p2d ...]

One row per observation: image crop | prior depth crop | patch log-depth histogram with the fitted modes, the
shared reference depth, the depth map at the pixel and where each true-depth arm put the final 3D point.
Labels are analyze_replica.py's shared labels over every run of the scene's sparse mode.
Without --keys: one sheet per scene and class, classes from the gt_maxmix run's labels.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image as PILImage

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from analyze_replica import collect_runs, last_global_dumps, match, priors, shared_labels  # noqa: E402
from table import parse_experiment  # noqa: E402

ARMS = {  # stem -> (marker, colour)
    "gt_unimodal": ("o", "#6b7280"),
    "gt_maxmix": ("s", "#7c3aed"),
    "gt_unimodal_robust": ("^", "#0891b2"),
    "gt_maxmix_robust": ("D", "#db2777"),
}
MODE, REPEAT, PER_CLASS = "sparse", 0, 6
GT_C = "#16a34a"
SEP_TOL = 1e-4  # mapper vs dump log mode separation; larger means keypoint ids or config do not match


def classes(uni, mx):
    """Class letter -> keys, from the gt_maxmix flags on observations also in the gt_unimodal run."""
    ia, ib = match(uni["key"], mx["key"])
    mis, two, truth = (mx[k][ib] for k in ("misread", "two_modes", "truth_in_modes"))
    masks = {"A": mis & two & truth, "B": mis & two & ~truth, "C": mis & ~two, "D": ~mis & two}
    out = {}
    for letter, m in masks.items():
        sel = np.flatnonzero(m)
        sel = sel[np.argsort(uni["err"][ia[sel]], kind="stable")]
        picks = sel[np.linspace(0, len(sel) - 1, min(PER_CLASS, len(sel))).astype(int)] if len(sel) else sel
        out[letter] = [mx["key"][ib[j]] for j in picks]
    return out


def check_modes(name, depth_obj, dump, p2d):
    """Exit unless the mapper's mixture and the gt_maxmix dump agree on the log mode separation."""
    row = np.flatnonzero(dump["p2Ds"] == p2d)
    if len(row) != 1:
        sys.exit(f"{name}: p2D {p2d} found {len(row)} times in the gt_maxmix dump")
    dm, mm = dump["modes"][row[0]], depth_obj.mixture["modes"][p2d]
    if abs(np.log(dm[1] / dm[0]) - np.log(mm[1] / mm[0])) > SEP_TOL:
        sys.exit(f"{name}: mode separation differs between the mapper and the gt_maxmix dump; ids or config mismatch")


def render(axes, key, parser, images, obs, idx, plot_sample):
    _, imid, p2d = key
    image = images[imid]
    depth_obj = image.depth
    rgb = np.array(PILImage.open(parser.rgb_dir / image.name).convert("RGB"))
    plot_sample(axes, rgb, depth_obj, p2d, depth_obj.conf.mixture_radius)
    ax = axes[2]
    xs = list(ax.get_xlim())

    z_ref = obs["gt_maxmix"]["z_ref"][idx["gt_maxmix"][key]]
    ax.axvline(np.log(z_ref), color=GT_C, lw=2, label="reference")
    xs.append(np.log(z_ref))
    # depth map at the pixel and its 3x3 min/max, as in viz_mixture_replica.py
    gt = parser.gt_depth(imid)
    H, W = gt.shape
    u = int(np.clip(np.floor(depth_obj.kps[p2d][0]), 0, W - 1))  # COLMAP coordinates: pixel centres at +0.5
    v = int(np.clip(np.floor(depth_obj.kps[p2d][1]), 0, H - 1))
    patch = gt[max(v - 1, 0) : v + 2, max(u - 1, 0) : u + 2]
    patch = patch[patch > 0]
    if gt[v, u] > 0:
        ax.axvline(np.log(gt[v, u]), color=GT_C, lw=1, ls=":", label="depth map @px")
        xs.append(np.log(gt[v, u]))
    if len(patch):
        ax.axvspan(np.log(patch.min()), np.log(patch.max()), color=GT_C, alpha=0.15)
        xs += [np.log(patch.min()), np.log(patch.max())]
    # final point of each arm, staggered along the bottom
    for j, (arm, (marker, colour)) in enumerate(ARMS.items()):
        if arm in idx and key in idx[arm]:
            x = np.log(obs[arm]["z_est"][idx[arm][key]])
            ax.plot(x, 0.05 + 0.07 * j, marker, color=colour, ms=7, transform=ax.get_xaxis_transform(), label=arm)
            xs.append(x)
    ax.set_xlim(min(xs) - 0.05, max(xs) + 0.05)
    ax.legend(fontsize=6, loc="upper right")

    err = {arm: obs[arm]["err"][idx[arm][key]] for arm in ("gt_unimodal", "gt_maxmix") if key in idx.get(arm, {})}
    pct = {arm: f"{100 * (np.exp(e) - 1):.1f}%" for arm, e in err.items()}
    axes[0].set_ylabel(
        f"{image.name} kp {p2d}\nuni {pct.get('gt_unimodal', 'n/a')}  mm {pct.get('gt_maxmix', 'n/a')}", fontsize=8
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keys", nargs="+", help="scene:imid:p2d; renders exactly these into selected.png")
    args = ap.parse_args()

    # mpsfm imports after numpy and matplotlib: pycolmap loaded first makes matplotlib's ft2font abort
    from viz_mixture import plot_sample

    from mpsfm.data_proc.replica import ReplicaDataset, ReplicaParser
    from mpsfm.sfm.mapper import MpsfmMapper
    from mpsfm.utils.tools import load_cfg
    from mpsfm.vars import gvars

    exp = parse_experiment(REPO / "experiments" / f"{args.experiment}.sh")
    wanted = defaultdict(list)
    for k in args.keys or []:
        scene, imid, p2d = k.split(":")
        wanted[scene].append((int(imid), int(p2d)))
    if args.keys:
        fig_sel, axes_sel = plt.subplots(len(args.keys), 3, figsize=(11, 3.2 * len(args.keys)), squeeze=False)
        row_sel = 0
    args.out.mkdir(parents=True, exist_ok=True)

    for scene in exp["SCENES"]:
        if args.keys and scene not in wanted:
            continue
        parser = ReplicaParser(scene)
        with open(ReplicaDataset.testsets / scene / f"{MODE}.yaml") as f:
            testsets = yaml.safe_load(f)
        run_root = ReplicaDataset.default_exp_dir / "reconstruction" / MODE / scene
        sm = collect_runs(exp, scene, MODE, parser, ReplicaDataset, defaultdict(int), [])
        shared = shared_labels(sm, priors(exp), parser.gt_depth)[0] if sm else {}
        obs = {arm: shared[(arm, REPEAT)] for arm in ARMS if (arm, REPEAT) in shared}
        if "gt_unimodal" not in obs or "gt_maxmix" not in obs:
            print(f"{scene}: gt_unimodal or gt_maxmix run missing, skipped")
            continue
        idx = {arm: {k: i for i, k in enumerate(o["key"])} for arm, o in obs.items()}

        if args.keys:
            by_obs = {k[1:]: k for k in obs["gt_maxmix"]["key"]}
            missing = [w for w in wanted[scene] if w not in by_obs]
            if missing:
                sys.exit(f"{scene}: not in the gt_maxmix run: {missing}")
            sheets = {"selected": [by_obs[w] for w in wanted[scene]]}
        else:
            sheets = classes(obs["gt_unimodal"], obs["gt_maxmix"])

        # mapper without mapping, as in viz_mixture_replica.py: image.depth holds the prior and the fitted mixture
        ref_imids = sorted({i for ims in testsets.values() for i in ims})
        conf = load_cfg(gvars.SFM_CONFIG_DIR / "thesis/gt_maxmix.yaml", return_name=False)
        conf.verbose = 0
        conf.extract = []
        MpsfmMapper.freeze_conf = False
        mapper = MpsfmMapper(
            conf=conf,
            references=[parser.rec.images[i].name for i in ref_imids],
            cache_dir=parser.dataset.default_cache_dir / scene,
            sfm_outputs_dir=args.out / "sfm_tmp" / scene,
            scene_parser=parser,
            ref_imids=ref_imids,
        )
        images = mapper.mpsfm_rec.images
        dumps = {s: last_global_dumps(run_root / str(s) / f"gt_maxmix_r{REPEAT}" / "diag") for s in testsets}

        for letter, keys in sheets.items():
            for key in keys:
                set_id, imid, p2d = key
                name = f"{scene}:{imid}:{p2d}"
                if images[imid].name != parser.image_name(imid):
                    sys.exit(f"{name}: mapper image {images[imid].name} is not parser image {parser.image_name(imid)}")
                check_modes(name, images[imid].depth, dumps[set_id][imid], p2d)
            print(f"{scene} {letter}: " + " ".join(f"{scene}:{k[1]}:{k[2]}" for k in keys))
            if args.keys:
                for key in keys:
                    render(axes_sel[row_sel], key, parser, images, obs, idx, plot_sample)
                    row_sel += 1
                continue
            if not keys:
                continue
            fig, axes = plt.subplots(len(keys), 3, figsize=(11, 3.2 * len(keys)), squeeze=False)
            for row, key in enumerate(keys):
                render(axes[row], key, parser, images, obs, idx, plot_sample)
            fig.tight_layout()
            fig.savefig(args.out / f"{scene}_{letter}.png", dpi=130)
            plt.close(fig)

    if args.keys:
        fig_sel.tight_layout()
        fig_sel.savefig(args.out / "selected.png", dpi=130)


if __name__ == "__main__":
    main()
