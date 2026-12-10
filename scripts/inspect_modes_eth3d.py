"""Why the second mode so rarely matches the laser-scan reference on ETH3D: per-keypoint labels of one mode, kept.

Usage (inside the container, CPU):
    python scripts/inspect_modes_eth3d.py main_table --out <dir> [--scenes ...] [--mode all] [--n 30] [--seed 0]

Same runs, reference and validity rules as scripts/analyze_eth3d.py. For every valid keypoint it asks whether the
reference depth appears anywhere in the pipeline's fitting disk on the internal prior map (in_patch) and in the
cached full-resolution prediction over the same footprint (in_full). Writes misread_groups.csv, validity.csv,
labels_<scene>.npz, examples.csv and sheets of misread, flagged keypoints whose second mode misses the reference (sheet_00.png, ...).
errors.csv and paired.csv hold the landmark depth error per arm, and paired differences, on the misread groups.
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

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from analyze_eth3d import PAIRS, SCENES, delta_stats, group_scale, ref_labels, run_observations  # noqa: E402
from analyze_eth3d import scene_images  # noqa: E402
from analyze_replica import LOG_THRESH, SURF_RADIUS, reference, share, write_csv  # noqa: E402
from table import parse_experiment, read_yaml  # noqa: E402

GROUPS = [(0.05, 0.10, "5-10 %"), (0.10, 0.20, "10-20 %"), (0.20, np.inf, ">20 %")]  # |e_read| of misread keys
STAGES = ("n_keys", "dropped_disagree", "dropped_no_reference", "dropped_surface", "valid")
CROP = 160  # px, side of the image region shown per keypoint
SPAN = 0.4  # log depth around the reference covered by the colour scale
PER_SHEET = 5


# --- numeric core: pure functions of arrays ---


def disk_cells(kp, sx, sy, radius, shape):
    """Rows and columns of the fitting disk's in-bounds cells, as fit_mixture takes them."""
    from mpsfm.sfm.scene.image.mixture import _disk

    h, w = shape
    u = int(np.clip(np.floor(kp[0] * sx), 0, w - 1))
    v = int(np.clip(np.floor(kp[1] * sy), 0, h - 1))
    dv, du = _disk(radius)
    vv, uu = v + dv, u + du
    inb = (vv >= 0) & (vv < h) & (uu >= 0) & (uu < w)
    return vv[inb], uu[inb]


def in_patch(prior, valid, kp, sx, sy, radius, scale, z_ref):
    """Some valid cell of the fitting disk lies on the reference depth (after the scale)."""
    vv, uu = disk_cells(kp, sx, sy, radius, prior.shape)
    d = prior[vv, uu][valid[vv, uu] & (prior[vv, uu] > 0)]
    return bool((np.abs(np.log(scale * d) - np.log(z_ref)) < LOG_THRESH).any())


def footprint(shape, xy, r):
    """Window (row and column slices) around xy and the mask of its pixels whose centres lie within r of xy (map
    coordinates: pixel u spans [u, u + 1))."""
    y0, y1 = max(int(np.floor(xy[1] - r)), 0), min(int(np.ceil(xy[1] + r)) + 1, shape[0])
    x0, x1 = max(int(np.floor(xy[0] - r)), 0), min(int(np.ceil(xy[0] + r)) + 1, shape[1])
    v, u = np.mgrid[y0:y1, x0:x1]
    return (slice(y0, y1), slice(x0, x1)), (u + 0.5 - xy[0]) ** 2 + (v + 0.5 - xy[1]) ** 2 <= r**2


def in_full(depth, valid, xy, r, scale, z_ref):
    """Some valid pixel of the full-resolution map within r of xy lies on the reference depth."""
    w, m = footprint(depth.shape, xy, r)
    d = depth[w][m & valid[w] & (depth[w] > 0)]
    return bool((np.abs(np.log(scale * d) - np.log(z_ref)) < LOG_THRESH).any())


def fuse(pred):
    """Depth and validity of a cached prediction, fused as Depth._init does when it holds two predictions."""
    valid = pred["depth"] > 0
    for k in ("valid", "valid2"):
        if k in pred:
            valid &= pred[k].astype(bool)
    if not all(k in pred for k in ("depth2", "depth_variance", "depth_variance2")):
        return pred["depth"], valid
    pairs = [(pred["depth"], pred["depth_variance"]), (pred["depth2"], pred["depth_variance2"])]
    num = sum(d / (v + 1e-6) for d, v in pairs)
    return num / (sum(1 / (v + 1e-6) for _, v in pairs) + 1e-6), valid


def group_rows(head, lab):
    """Misread keys grouped by |e_read|: shares of flagged, second mode on the reference, reference in the patch
    and in the full-resolution footprint, the last two again among flagged keys whose second mode misses."""
    rows = []
    for lo, hi, name in GROUPS:
        g = lab["misread"] & (np.abs(lab["e_read"]) >= lo) & (np.abs(lab["e_read"]) < hi)
        f, miss = lab["flagged"], lab["flagged"] & ~lab["m2_match"]
        row = head + [name, int(g.sum()), share(f, g), share(lab["m2_match"], g), share(lab["m2_match"], g & f)]
        row += [share(lab["in_patch"], g), share(lab["in_full"], g)]
        rows.append(row + [share(lab["in_patch"], g & miss), share(lab["in_full"], g & miss)])
    return rows


def validity_rows(head, counts):
    """One row per flag value: keys and the stage that dropped them; counts: flagged -> stage -> n."""
    return [head + [int(f)] + [counts[f][s] for s in STAGES] for f in (True, False)]


def error_subsets(lab):
    """Masks over the valid keys: read_ok, then per misread group all keys, the flagged ones and the flagged ones
    whose second mode is closer to the reference than the read."""
    out = {"read_ok": ~lab["misread"]}
    closer = np.abs(np.nan_to_num(lab["e_m2"], nan=np.inf)) < np.abs(lab["e_read"])
    for lo, hi, name in GROUPS:
        g = lab["misread"] & (np.abs(lab["e_read"]) >= lo) & (np.abs(lab["e_read"]) < hi)
        f = g & lab["flagged"]
        out.update({name: g, f"{name} flagged": f, f"{name} flagged closer": f & closer})
    return out


def score_runs(runs, keys, z_ref):
    """run -> (indices into keys, |log z_est - log z_ref|) with one scale per run (median z_ref / z_cam over its
    valid keys), as analyze_scene scores runs."""
    index = {k: i for i, k in enumerate(keys)}
    scored = {}
    for run, o in runs.items():
        keep = np.array([k in index for k in o["key"]])
        if keep.any():
            idx = np.array([index[k] for k, kp in zip(o["key"], keep) if kp])
            z_est = np.median(z_ref[idx] / o["z_cam"][keep]) * o["z_cam"][keep]
            scored[run] = (idx, np.abs(np.log(z_est) - np.log(z_ref[idx])))
    return scored


def run_errors(scored, subsets):
    """Errors per (arm, subset) pooled over repeats and sets, and paired differences second - first per
    (first, second, subset) on the same keypoint in the same repeat and set."""
    errs, deltas = defaultdict(list), defaultdict(list)
    for (arm, _, _), (idx, err) in scored.items():
        for sub, m in subsets.items():
            errs[(arm, sub)].append(err[m[idx]])
    for a, c in PAIRS:
        for (arm, r, set_id), (ia_, ea) in scored.items():
            if arm != a or (c, r, set_id) not in scored:
                continue
            ic_, ec = scored[(c, r, set_id)]
            common, ia, ic = np.intersect1d(ia_, ic_, return_indices=True)
            for sub, m in subsets.items():
                deltas[(a, c, sub)].append((ec[ic] - ea[ia])[m[common]])
    return {k: np.concatenate(v) for k, v in errs.items()}, {k: np.concatenate(v) for k, v in deltas.items()}


def error_rows(head, errs, deltas):
    """Rows of errors.csv and paired.csv from the pooled arrays."""
    e_rows = [head + [arm, sub, len(e)] + ([f"{np.median(e):.4f}", f"{np.quantile(e, 0.9):.4f}"] if len(e) else
                                         ["", ""]) for (arm, sub), e in errs.items()]
    d_rows = [head + [a, c, sub, len(d)] + delta_stats(d) for (a, c, sub), d in deltas.items()]
    return e_rows, d_rows


def draw_counts(rng, counts, n):
    """How many sheet examples each scene gives: a uniform draw of n from the pooled candidates."""
    counts = np.asarray(counts, dtype=np.int64)
    return rng.multivariate_hypergeometric(counts, min(n, int(counts.sum())))


def window(arr, xy, half, fx, fy):
    """Sub-array of a map around xy (image coordinates; the map has fx, fy samples per image pixel) and its extent
    in image coordinates."""
    h, w = arr.shape[:2]
    x0, x1 = int(np.clip(np.floor((xy[0] - half) * fx), 0, w)), int(np.clip(np.ceil((xy[0] + half) * fx), 0, w))
    y0, y1 = int(np.clip(np.floor((xy[1] - half) * fy), 0, h)), int(np.clip(np.ceil((xy[1] + half) * fy), 0, h))
    return arr[y0:y1, x0:x1], (x0 / fx, x1 / fx, y1 / fy, y0 / fy)


def laser_span(ref, xy, r):
    """max dmax / min dmin of the reference pixels with laser points within r of xy, nan without any."""
    w, m = footprint(ref["count"].shape, xy, r)
    ok = m & (ref["count"][w] > 0)
    return float(ref["dmax"][w][ok].max() / ref["dmin"][w][ok].min()) if ok.any() else np.nan


def rel_log(d, ok, scale, z_ref):
    """log(scale * depth) - log(z_ref), nan where not ok."""
    return np.where(ok & (d > 0), np.log(scale * np.maximum(d, 1e-9)) - np.log(z_ref), np.nan)


# --- sheets ---


def sheet(examples, path):
    """One row per keypoint: image, full-resolution prediction, internal prior map, laser reference (log depth
    relative to the reference, one colour scale), and the histogram of the fitting disk's cells."""
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.75")
    fig, axes = plt.subplots(len(examples), 5, figsize=(14, 2.9 * len(examples)), squeeze=False)
    for row, ex in zip(axes, examples):
        x, y = ex["kp"]
        for ax, (key, title) in zip(row[:4], [("rgb", "image"), ("full", "full-resolution prediction"),
                                              ("cells", "internal prior map"), ("laser", "laser reference")]):
            img, ext = ex[key]
            if key == "rgb":
                ax.imshow(img, extent=ext)
            else:
                ax.imshow(img, extent=ext, cmap=cmap, vmin=-SPAN, vmax=SPAN, interpolation="nearest")
            ax.plot(x, y, "+", color="k", ms=10, mew=1.2)
            if key != "laser":
                ax.add_patch(plt.Circle((x, y), ex["r_img"], fill=False, ec="k", lw=0.8))
            ax.set_xlim(x - CROP / 2, x + CROP / 2)
            ax.set_ylim(y + CROP / 2, y - CROP / 2)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=8)
        ax = row[4]
        s = ex["samples"]
        if len(s):
            ax.hist(s, bins=20, color="0.7")
        lz = np.log(ex["z_ref"])
        ax.axvspan(lz - LOG_THRESH, lz + LOG_THRESH, color="g", alpha=0.15)
        for v, c, label in ((lz, "g", "reference"), (np.log(ex["read_m"]), "k", "read (mode 1)"),
                            (np.log(ex["mode2_m"]), "r", "mode 2")):
            ax.axvline(v, color=c, lw=1.2, label=label)
        vals = np.r_[s, lz, np.log(ex["read_m"]), np.log(ex["mode2_m"])]
        vals = vals[np.isfinite(vals)]
        ax.set_xlim(vals.min() - 0.1, vals.max() + 0.1)
        ax.set_xlabel("log(scale x depth) of the disk cells", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6)
        row[0].text(0, 1.12, f"{ex['scene']}  {ex['name']}  p2d {ex['p2d']}  read {100 * ex['e_read']:+.0f} %  "
                    f"mode 2 {100 * ex['e_m2']:+.0f} %  in_patch {int(ex['in_patch'])}  in_full {int(ex['in_full'])}",
                    transform=row[0].transAxes, fontsize=9, va="bottom")
    fig.subplots_adjust(left=0.02, right=0.92, top=1 - 0.5 / fig.get_figheight(), hspace=0.45, wspace=0.25)
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-SPAN, SPAN), cmap), cax=fig.add_axes([0.94, 0.3, 0.01, 0.4]),
                 label="log depth - log reference")
    fig.savefig(path, dpi=100)
    plt.close(fig)


# --- per scene ---


def inspect_scene(scene, mode, exp, arms, parser, images, dataset, n, rng):
    """Validity counts, labels of the valid keys, the number of sheet candidates and a random min(n, count) of
    them with their crops, for one (scene, mode)."""
    import h5py
    from PIL import Image as PILImage

    from mpsfm.utils.io import get_mono_map

    exp_dir = dataset.default_exp_dir / "reconstruction"
    ref_path = dataset.default_cache_dir / scene / "refdepth.h5"
    if not ref_path.exists():
        sys.exit(f"{ref_path} missing: run scripts/write_ref_depth_eth3d.py first")
    with open(dataset.testsets / scene / f"{mode}.yaml") as f:
        testsets = yaml.safe_load(f)
    runs, missing = {}, 0
    for set_id in testsets:
        for arm in arms:
            for r in range(exp["REPEATS"]):
                obs = run_observations(exp_dir / mode / scene / str(set_id) / f"{arm}_r{r}", set_id, parser)
                if obs is None:
                    missing += 1
                else:
                    runs[(arm, r, set_id)] = obs
    ref = reference(runs.values())
    pix = {}
    for o in runs.values():
        pix.update(zip(o["key"], map(tuple, o["pix"])))
    counts = {f: dict.fromkeys(STAGES, 0) for f in (True, False)}
    refs, valid = {}, []
    for imid in sorted({k[1] for k in ref}):
        depth, name = images[imid].depth, images[imid].name
        with h5py.File(ref_path, "r") as f:
            refs[imid] = {k: f[name][k][()] for k in ("depth", "dmin", "dmax", "count")} if name in f else None
        ks = [k for k in ref if k[1] == imid]
        lm = np.log(np.maximum(depth.mixture["modes"][[k[2] for k in ks]], 1e-9))
        flag = dict(zip(ks, np.abs(lm[:, 1] - lm[:, 0]) > 1e-9))  # read_labels' rule, for every key
        for k in ks:
            counts[flag[k]]["n_keys"] += 1
        agree = [k for k in ks if ref[k][1]]
        for k in set(ks) - set(agree):
            counts[flag[k]]["dropped_disagree"] += 1
        if refs[imid] is None:
            for k in agree:
                counts[flag[k]]["dropped_no_reference"] += 1
            continue
        if not agree:
            continue
        p = np.array([pix[k] for k in agree])
        if not np.array_equal(np.floor(depth.kps[[k[2] for k in agree]]).astype(int), p):
            sys.exit(f"{scene} {imid}: mapper keypoints differ from the saved models'")
        surface, _ = ref_labels(refs[imid], p, np.array([ref[k][0] for k in agree]))
        for k, s in zip(agree, surface):
            counts[flag[k]]["valid" if s else "dropped_surface"] += 1
            if s:
                valid.append(k)
    if not valid:
        return None
    # labels of the valid keys, one scale per (set, image) as read_labels fits it
    keys = sorted(valid, key=lambda k: k[1])  # grouped by image
    imids = sorted({k[1] for k in keys})
    read = np.concatenate([images[i].depth.data_prior_at_kps(images[i].depth.kps[[k[2] for k in keys if k[1] == i]])
                           for i in imids])
    modes = np.array([images[k[1]].depth.mixture["modes"][k[2]] for k in keys])
    z_ref = np.array([ref[k][0] for k in keys])
    scale = group_scale(read, z_ref, [k[:2] for k in keys])
    lab = {"e_read": np.log(scale * read) - np.log(z_ref)}
    lab["misread"] = np.abs(lab["e_read"]) > LOG_THRESH
    lab["flagged"] = np.abs(np.log(np.maximum(modes[:, 1], 1e-9)) - np.log(np.maximum(modes[:, 0], 1e-9))) > 1e-9
    with np.errstate(invalid="ignore", divide="ignore"):
        lab["e_m2"] = np.where(lab["flagged"], np.log(scale * modes[:, 1]) - np.log(z_ref), np.nan)
    lab["m2_match"] = np.abs(np.nan_to_num(lab["e_m2"], nan=np.inf)) < LOG_THRESH
    lab["in_patch"], lab["in_full"] = np.zeros(len(keys), bool), np.zeros(len(keys), bool)
    cand = np.flatnonzero(lab["misread"] & lab["flagged"] & ~lab["m2_match"])
    kept = set(rng.permutation(cand)[:n].tolist())
    examples, facts = [], None
    for i in imids:
        depth, name = images[i].depth, images[i].name
        cam, radius = depth.camera, depth.conf.mixture_radius
        full, full_valid = fuse(get_mono_map(dataset.default_cache_dir / scene / "metric3dv2.h5", name))
        fx, fy = full.shape[1] / cam.width, full.shape[0] / cam.height  # full-resolution pixels per image pixel
        r_img = (radius + 0.5) / cam.sx
        if facts is None:
            facts = (f"{scene} {name}: image {cam.width}x{cam.height}, internal map {cam.int_width}x{cam.int_height}, "
                     f"{1 / cam.sx:.2f}x{1 / cam.sy:.2f} image px per cell, fitting disk {2 * radius + 1} cells = "
                     f"{(2 * radius + 1) / cam.sx:.1f} image px, full-resolution prediction {full.shape[1]}x"
                     f"{full.shape[0]}")
            if (fx, fy) != (1.0, 1.0):
                facts += f" (keypoints rescaled by {fx:.3f}x{fy:.3f} onto it)"
        rgb = None
        for j in [j for j, k in enumerate(keys) if k[1] == i]:
            kp = depth.kps[keys[j][2]]
            lab["in_patch"][j] = in_patch(depth.data_prior, depth.valid, kp, cam.sx, cam.sy, radius, scale[j],
                                          z_ref[j])
            lab["in_full"][j] = in_full(full, full_valid, kp * [fx, fy], r_img * fx, scale[j], z_ref[j])
            if j not in kept:
                continue
            rgb = np.array(PILImage.open(parser.rgb_dir / name).convert("RGB")) if rgb is None else rgb
            vv, uu = disk_cells(kp, cam.sx, cam.sy, radius, depth.data_prior.shape)
            ok = depth.valid[vv, uu] & (depth.data_prior[vv, uu] > 0)
            lr = refs[i]
            fr = lr["depth"].shape[1] / cam.width, lr["depth"].shape[0] / cam.height
            examples.append({
                "scene": scene, "name": name, "p2d": keys[j][2], "set": keys[j][0], "kp": kp, "z_ref": z_ref[j],
                "read_m": scale[j] * read[j], "mode2_m": scale[j] * modes[j, 1], "e_read": lab["e_read"][j],
                "e_m2": lab["e_m2"][j], "sigmas": depth.mixture["sigmas"][keys[j][2]], "in_patch": lab["in_patch"][j],
                "in_full": lab["in_full"][j], "r_img": r_img,
                "span_surf": laser_span(lr, kp * fr, (SURF_RADIUS + 0.5) * fr[0]),
                "span_disk": laser_span(lr, kp * fr, r_img * fr[0]),
                "samples": np.log(scale[j] * depth.data_prior[vv, uu][ok]),
                "rgb": window(rgb, kp, CROP / 2, rgb.shape[1] / cam.width, rgb.shape[0] / cam.height),
                "full": window(rel_log(full, full_valid, scale[j], z_ref[j]), kp, CROP / 2, fx, fy),
                "cells": window(rel_log(depth.data_prior, depth.valid, scale[j], z_ref[j]), kp, CROP / 2, cam.sx,
                                cam.sy),
                "laser": window(rel_log(lr["depth"], lr["count"] > 0, 1.0, z_ref[j]), kp, CROP / 2, *fr),  # metres
            })
    rng.shuffle(examples)
    errs, deltas = run_errors(score_runs(runs, keys, z_ref), error_subsets(lab))
    return {"counts": counts, "lab": lab, "n_cand": len(cand), "examples": examples, "facts": facts,
            "missing": missing, "errs": errs, "deltas": deltas}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    ap.add_argument("--mode", default="all")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    exp = parse_experiment(REPO / "experiments" / f"{args.experiment}.sh")
    arms = [Path(c).stem for c in exp["CONFIGS"] if "baseline" not in read_yaml(REPO / "configs" / f"{c}.yaml")]
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for scene in args.scenes:
        from mpsfm.data_proc.eth3d import ETH3DDataset

        if not (ETH3DDataset.testsets / scene / f"{args.mode}.yaml").exists():
            continue
        parser, images = scene_images(scene, [args.mode], args.out)
        res = inspect_scene(scene, args.mode, exp, arms, parser, images, ETH3DDataset, args.n, rng)
        if res is not None:
            results[scene] = res
            np.savez(args.out / f"labels_{scene}.npz", **res["lab"])  # per valid keypoint
            print(res["facts"])
            print(f"{scene}: {res['n_cand']} sheet candidates, {res['missing']} missing runs")

    if not results:
        sys.exit(f"no scene with runs in mode {args.mode}")
    group_header = ["scene", "group", "n", "share_flagged", "share_m2_match", "share_m2_match_flagged"]
    group_header += ["share_in_patch", "share_in_full", "share_in_patch_sampled", "share_in_full_sampled"]
    groups = [row for s, r in results.items() for row in group_rows([s], r["lab"])]
    pooled = {k: np.concatenate([r["lab"][k] for r in results.values()]) for k in next(iter(results.values()))["lab"]}
    groups += group_rows(["all"], pooled)
    write_csv(args.out / "misread_groups.csv", group_header, groups)
    val_header = ["scene", "flagged"] + list(STAGES)
    val = [row for s, r in results.items() for row in validity_rows([s], r["counts"])]
    total = {f: {s: sum(r["counts"][f][s] for r in results.values()) for s in STAGES} for f in (True, False)}
    val += validity_rows(["all"], total)
    write_csv(args.out / "validity.csv", val_header, val)
    print("\n" + " ".join(group_header) + " (pooled)")
    for row in groups[-len(GROUPS):]:
        print(" ".join(str(v) for v in row))
    print("\n" + " ".join(val_header))
    for row in val:
        print(" ".join(str(v) for v in row))
    e_rows, d_rows = [], []
    for s, r in results.items():
        e, d = error_rows([s], r["errs"], r["deltas"])
        e_rows, d_rows = e_rows + e, d_rows + d
    pool = lambda name: {k: np.concatenate([r[name][k] for r in results.values() if k in r[name]])  # noqa: E731
                         for k in dict.fromkeys(k for r in results.values() for k in r[name])}
    e_all, d_all = error_rows(["all"], pool("errs"), pool("deltas"))
    err_header = ["scene", "arm", "subset", "n", "err_median", "err_p90"]
    pair_header = ["scene", "first", "second", "subset", "n", "share_improved", "delta_median", "delta_mean"]
    write_csv(args.out / "errors.csv", err_header, e_rows + e_all)
    write_csv(args.out / "paired.csv", pair_header, d_rows + d_all)
    for header, rows in ((err_header, e_all), (pair_header, d_all)):
        print("\n" + " ".join(header) + " (pooled)")
        for row in rows:
            print(" ".join(str(v) for v in row))

    # sheets: a uniform draw of n from the pooled candidates, taken from each scene's random kept list
    scenes = list(results)
    take = draw_counts(rng, [results[s]["n_cand"] for s in scenes], args.n)
    chosen = [ex for s, t in zip(scenes, take) for ex in results[s]["examples"][:t]]
    ex_header = ["scene", "image", "p2d", "set", "kp_x", "kp_y", "z_ref", "read_m", "mode2_m", "e_read", "e_m2"]
    ex_header += ["sigma1", "sigma2", "in_patch", "in_full", "laser_span_surf", "laser_span_disk"]
    write_csv(args.out / "examples.csv", ex_header, [
        [e["scene"], e["name"], e["p2d"], e["set"], f"{e['kp'][0]:.2f}", f"{e['kp'][1]:.2f}", f"{e['z_ref']:.4f}",
         f"{e['read_m']:.4f}", f"{e['mode2_m']:.4f}", f"{e['e_read']:+.4f}", f"{e['e_m2']:+.4f}",
         f"{e['sigmas'][0]:.4f}", f"{e['sigmas'][1]:.4f}", int(e["in_patch"]), int(e["in_full"]),
         f"{e['span_surf']:.4f}", f"{e['span_disk']:.4f}"] for e in chosen])
    for s in range(0, len(chosen), PER_SHEET):
        sheet(chosen[s : s + PER_SHEET], args.out / f"sheet_{s // PER_SHEET:02d}.png")
    print(f"\n{len(chosen)} examples on {-(-len(chosen) // PER_SHEET)} sheets in {args.out}")


if __name__ == "__main__":
    main()
