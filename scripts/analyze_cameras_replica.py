"""Camera-position error and per-image depth-scale spread of the edge-share runs.

Usage: python scripts/analyze_cameras_replica.py --out <csv> [--levels 000 075 100] [--arms ...] [--repeat 0]
       python scripts/analyze_cameras_replica.py <experiment> --out <csv>

Per level and arm, averaged over the six derived scenes (room0, office3 x seeds 0-2): camera position error after a
similarity alignment to the true centres (total, along the true view axis, sideways), the spread of the per-image
depth scales of the last global bundle adjustment (max/min - 1, from the diag dumps), mean scale times the alignment
scale, the mean baseline between consecutive cameras, and the median position error, also as a percentage of the
set's mean spacing between consecutive frames. With an experiment name: one row per run (scene, mode, set, arm,
repeat) of experiments/<experiment>.sh. Reads binary/text COLMAP files directly (no pycolmap).
"""

import argparse
import csv
import glob
import os
import struct
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from mpsfm.vars import lvars  # noqa: E402
from table import parse_experiment  # noqa: E402  (scripts/ is on sys.path when run as a script)


def qvec2R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def read_images_bin(p):
    b = open(p, "rb").read()
    n = struct.unpack_from("<Q", b, 0)[0]
    off, out = 8, {}
    for _ in range(n):
        iid = struct.unpack_from("<I", b, off)[0]
        off += 4
        q = struct.unpack_from("<4d", b, off)
        off += 32
        t = struct.unpack_from("<3d", b, off)
        off += 24 + 4  # camera id
        while b[off] != 0:  # name
            off += 1
        off += 1
        n2 = struct.unpack_from("<Q", b, off)[0]
        off += 8 + 24 * n2
        out[iid] = (qvec2R(q), np.array(t))
    return out


def read_images_txt(p):
    out = {}
    lines = [ln for ln in open(p) if not ln.startswith("#")]
    for ln in lines[0::2]:
        e = ln.split()
        if len(e) < 9:
            continue
        out[int(e[0])] = (qvec2R(list(map(float, e[1:5]))), np.array(list(map(float, e[5:8]))))
    return out


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    cs, cd = src - mu_s, dst - mu_d
    U, Sg, Vt = np.linalg.svd(cd.T @ cs / len(src))
    D = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    s = np.trace(np.diag(Sg) @ D) / (cs**2).sum() * len(src)
    R = U @ D @ Vt
    return s, R, mu_d - s * R @ mu_s


def run_metrics(run, gt, set_imids):
    """Camera and depth-scale numbers of one run (see the module docstring), or None if its model is missing."""
    if not (run / "sparse" / "0" / "images.bin").exists():
        print(f"missing {run}")
        return None
    est = read_images_bin(run / "sparse" / "0" / "images.bin")
    ids = sorted(est)
    Ce = np.array([-est[i][0].T @ est[i][1] for i in ids])
    Cg = np.array([-gt[i][0].T @ gt[i][1] for i in ids])
    sc, R, t = umeyama(Ce, Cg)
    d = (sc * (R @ Ce.T).T + t) - Cg
    fwd = np.array([gt[i][0][2] for i in ids])  # optical axis in world
    along = np.abs((d * fwd).sum(1))
    lat = np.sqrt(np.maximum((d**2).sum(1) - along**2, 0))
    base = np.linalg.norm(Cg[1:] - Cg[:-1], axis=1).mean()
    Cs = np.array([-gt[i][0].T @ gt[i][1] for i in set_imids])
    spacing = np.linalg.norm(Cs[1:] - Cs[:-1], axis=1).mean()  # the whole set, registered or not
    # per-image depth scale from the last global dump
    scales = {}
    for f in sorted(glob.glob(f"{run}/diag/*_ba_*.npz")):
        z = np.load(f, allow_pickle=True)
        if str(z["ba_mode"]) == "global":
            scales[int(os.path.basename(f)[:-4].split("_ba_")[1])] = float(z["depth_scale"])
    sv = np.array([scales[i] for i in ids if i in scales])
    err = np.linalg.norm(d, axis=1)
    return (
        1000 * err.mean(), 1000 * along.mean(), 1000 * lat.mean(), 100 * (sv.max() / sv.min() - 1), sc * sv.mean(),
        1000 * base, 1000 * np.median(err), 100 * np.median(err) / spacing,
    )


METRICS = ["pos_err_mm", "pos_err_along_mm", "pos_err_sideways_mm", "scale_spread_pct", "mean_scale_x_alignment",
           "baseline_mm", "pos_err_median_mm", "pos_err_median_pct_spacing"]


def testsets(scene, mode):
    with open(REPO / "local" / "testsets" / "replica" / scene / f"{mode}.yaml") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", nargs="?", help="experiments/<name>.sh; one row per run instead of the level table")
    ap.add_argument("--out", type=Path, required=True, help="csv file")
    ap.add_argument("--levels", nargs="+", default=["000", "025", "050", "075", "100"])
    arms = ["gt_unimodal", "gt_unimodal_robust", "gt_maxmix", "gt_maxmix_robust"]
    ap.add_argument("--arms", nargs="+", default=arms)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--data", type=Path, default=lvars.REPLICA_DATA_DIR)
    ap.add_argument("--runs", type=Path, default=lvars.REPLICA_EXP_DIR / "reconstruction" / "sparse",
                    help="sparse runs; an experiment reads the sibling directory of each of its modes")
    args = ap.parse_args()

    if args.experiment:
        exp = parse_experiment(REPO / "experiments" / f"{args.experiment}.sh")
        rows = []
        for scene in exp["SCENES"]:
            gt = read_images_txt(args.data / scene / "rec" / "images.txt")
            for mode in exp["MODES"]:
                for set_id, imids in testsets(scene, mode).items():
                    for arm in [Path(c).stem for c in exp["CONFIGS"]]:
                        for r in range(exp["REPEATS"]):
                            run = args.runs.parent / mode / scene / str(set_id) / f"{arm}_r{r}"
                            m = run_metrics(run, gt, imids)
                            if m is not None:
                                rows.append([scene, mode, set_id, arm, r] + [f"{x:.4f}" for x in m])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            csv.writer(f).writerows([["scene", "mode", "set", "arm", "repeat"] + METRICS] + rows)
        return

    agg = {}
    for p in args.levels:
        for b in ("room0", "office3"):
            for s in range(3):
                scene = f"{b}_p{p}_s{s}"
                gt = read_images_txt(args.data / scene / "rec" / "images.txt")
                for arm in args.arms:
                    run = args.runs / scene / "0" / f"{arm}_r{args.repeat}"
                    m = run_metrics(run, gt, testsets(scene, "sparse")[0])
                    if m is not None:
                        agg.setdefault((p, arm), []).append(m)
    header = ["level", "arm", "n_draws"] + METRICS
    rows = []
    print("level arm | camera position error mm (mean over draws): total, along view axis, sideways | per-image depth "
          "scale spread % (max/min-1) | mean(scale)*alignment scale | baseline mm")
    for (p, arm), v in agg.items():
        v = np.array(v)
        m = v.mean(0)
        rows.append([p, arm, len(v)] + [f"{x:.4f}" for x in m])
        print(f" p{p} {arm.removeprefix('gt_'):16s} | {m[0]:5.1f} {m[1]:5.1f} {m[2]:5.1f} | {m[3]:5.2f} (per draw "
              + " ".join(f"{x:.1f}" for x in v[:, 3]) + f") | {m[4]:.4f} | {m[5]:.0f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)


if __name__ == "__main__":
    main()
