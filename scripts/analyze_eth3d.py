"""Per-keypoint depth analysis of the ETH3D main table against the laser-scan reference (refdepth.h5).

Usage (inside the container, CPU): python scripts/analyze_eth3d.py main_table --out <dir> [--scenes ...] [--modes ...]

Same definitions as scripts/analyze_replica.py, from the saved sparse models (ETH3D runs have no BA dumps):
z_trk is the depth of a point's track triangulated with the true poses, z_ref the median z_trk over all runs of a
(scene, mode). z_est is the point's depth in its estimated camera times one scale per run (median z_ref / depth over
the run's valid keypoints): unlike the Replica script, no alignment to the true camera centres, which is
ill-conditioned on these small sets. The read, the second-mode flag and the modes are recomputed from the cached
monocular prior with the pipeline's own mapper (config thesis/maxmix).
Finished scenes are cached in <out>/cache/<scene>.v<CACHE_VERSION>.pkl.
"""

import argparse
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from analyze_replica import LOG_THRESH, REPROJ_GATE, SURF_RADIUS, match, reference, share, triangulate  # noqa: E402
from analyze_replica import write_csv  # noqa: E402
from table import parse_experiment, read_yaml  # noqa: E402

SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office", "pipes", "playground",
          "relief", "relief_2", "terrace", "terrains"]
EDGE_SPAN = 0.05  # reference depths within SURF_RADIUS spanning more than this (relative) mark an edge keypoint
EDGE_MIN_PIXELS = 5  # fewer valid reference pixels in the window: no edge label
THRESHOLDS = [1, 5, 20]
PAIRS = [("unimodal", "maxmix"), ("unimodal", "masked"), ("unimodal_robust", "maxmix_robust")]
PAIRS += [("unimodal_robust", "masked_robust")]
N_BOOT = 2000
LABELS = ("misread", "flagged", "truth_in", "edge", "confirmed")
CACHE_VERSION = 2  # bump when the cached per-scene results change meaning


def run_observations(run_dir, set_id, parser):
    """Keys, z_cam (depth in the estimated camera), z_trk and keypoint pixels of one run's saved model, or None."""
    import pycolmap

    sparse = run_dir / "sparse" / "0"
    if not sparse.exists():
        return None
    rec = pycolmap.Reconstruction(sparse)
    reg = list(rec.reg_image_ids())
    if len(reg) < 3:
        return None
    w2c = {i: parser.pose(i).matrix() for i in reg}
    proj = {i: parser.camera(i).calibration_matrix() @ w2c[i] for i in reg}
    tracks, out = {}, defaultdict(list)
    for imid in reg:
        R, t = w2c[imid][:, :3], w2c[imid][:, 3]
        est = rec.images[imid].cam_from_world.matrix()
        for p2d, pt in enumerate(rec.images[imid].points2D):
            if not pt.has_point3D():
                continue
            pid = pt.point3D_id
            z = (est[:, :3] @ rec.points3D[pid].xyz + est[:, 3])[2]
            if pid not in tracks:
                obs = [
                    (rec.images[el.image_id].points2D[el.point2D_idx].xy, proj[el.image_id])
                    for el in rec.points3D[pid].track.elements
                    if el.image_id in proj
                ]
                tracks[pid] = triangulate(*zip(*obs)) if len(obs) >= 2 else (None, np.inf)
            X, reproj = tracks[pid]
            zt = (R @ X + t)[2] if reproj <= REPROJ_GATE else -1.0
            if z > 0 and zt > 0:
                out["key"].append((set_id, imid, p2d))
                out["z_cam"].append(z)
                out["z_trk"].append(zt)
                out["pix"].append(np.floor(pt.xy).astype(int))  # COLMAP coordinates: floor is the containing pixel
    return {k: (v if k == "key" else np.array(v)) for k, v in out.items()} if out else None


def ref_labels(ref, pix, z_ref):
    """Per keypoint: surface (a reference pixel within SURF_RADIUS on z_ref, using its min/max) and edge
    (1, 0, or -1 with too few reference pixels). Sparse-map version of the edge-share rule."""
    h, w = ref["count"].shape
    dv, du = np.mgrid[-SURF_RADIUS : SURF_RADIUS + 1, -SURF_RADIUS : SURF_RADIUS + 1]
    disk = dv**2 + du**2 <= SURF_RADIUS**2
    vv, uu = pix[:, 1, None] + dv[disk], pix[:, 0, None] + du[disk]
    inb = (vv >= 0) & (vv < h) & (uu >= 0) & (uu < w)
    vv, uu = vv.clip(0, h - 1), uu.clip(0, w - 1)
    ok = inb & (ref["count"][vv, uu] > 0)
    lo = np.log(np.where(ok, ref["dmin"][vv, uu], 1.0))
    hi = np.log(np.where(ok, ref["dmax"][vv, uu], 1.0))
    lz = np.log(z_ref)[:, None]
    surface = (ok & (lz >= lo - LOG_THRESH) & (lz <= hi + LOG_THRESH)).any(axis=1)
    span = np.where(ok, hi, -np.inf).max(axis=1) - np.where(ok, lo, np.inf).min(axis=1)
    edge = np.where(ok.sum(axis=1) >= EDGE_MIN_PIXELS, (np.exp(span) - 1 > EDGE_SPAN).astype(int), -1)
    return surface, edge


def group_scale(read, z_ref, groups):
    """One scale per group (set, image): the median z_ref / read over the group's positive reads."""
    ids = {}
    gid = np.array([ids.setdefault(g, len(ids)) for g in groups])
    scale = np.full(len(read), np.nan)
    for g in range(len(ids)):
        m = (gid == g) & (read > 0)
        if m.any():
            scale[gid == g] = np.median(z_ref[m] / read[m])
    return scale


def read_labels(read, modes, z_ref, groups):
    """Per keypoint: misread, flagged (second mode), truth in modes and confirmed (misread, flagged and the reference
    on the second mode), with one scale per group (set, image) fitted as the median z_ref / read over the group."""
    scale = group_scale(read, z_ref, groups)
    lz = np.log(z_ref)
    misread = np.abs(np.log(np.maximum(scale * read, 1e-9)) - lz) > LOG_THRESH
    lm = np.log(np.maximum(modes, 1e-9))
    flagged = np.abs(lm[:, 1] - lm[:, 0]) > 1e-9
    near = np.abs(lm + np.log(scale)[:, None] - lz[:, None]) < LOG_THRESH
    return misread, flagged, near.any(axis=1), misread & flagged & near[:, 1]


def err_stats(e):
    if not len(e):
        return [""] * 4
    return [f"{np.median(e):.4f}", f"{e.mean():.4f}", f"{np.quantile(e, 0.9):.4f}", f"{(e > LOG_THRESH).mean():.4f}"]


def set_row(lab, auc, arms):
    """Shares and flag precision/recall of one set's valid keypoints, then per arm the mean AUC over repeats."""
    mis, flag, truth, edge = lab["misread"], lab["flagged"], lab["truth_in"], lab["edge"]
    lab_e = edge >= 0
    e = edge == 1
    row = [len(mis), share(e, lab_e), share(mis), share(flag), share(lab["confirmed"])]
    row += [share(mis, flag), share(flag, mis)]
    row += [share(e, flag & lab_e), share(flag, e), share(truth, mis)]
    for arm in arms:
        row += [f"{auc[arm][t]:.2f}" if arm in auc else "" for t in range(len(THRESHOLDS))]
    return row


def analyze_scene(scene, exp, modes, arms, parser, images, dataset):
    """Geometry rows, set rows, errors by subset and pooled labels of one scene."""
    exp_dir = dataset.default_exp_dir / "reconstruction"
    import h5py

    ref_path = dataset.default_cache_dir / scene / "refdepth.h5"
    if not ref_path.exists():
        sys.exit(f"{ref_path} missing: run scripts/write_ref_depth_eth3d.py first")
    refs = {}
    geo, sets, errs, pooled, missing = [], [], defaultdict(list), defaultdict(list), 0
    paired, deltas = [], defaultdict(list)
    for mode in modes:
        path = dataset.testsets / scene / f"{mode}.yaml"
        if not path.exists():
            continue
        with open(path) as f:
            testsets = yaml.safe_load(f)
        runs, auc = {}, defaultdict(dict)
        for set_id in testsets:
            for arm in arms:
                vals = []
                for r in range(exp["REPEATS"]):
                    run_dir = exp_dir / mode / scene / str(set_id) / f"{arm}_r{r}"
                    full = read_yaml(run_dir / "results" / "full_results.yaml")
                    if full is not None and full.get("success", False):
                        vals.append([full["results"][f"AUC-max@{t}"] * 100 for t in THRESHOLDS])
                    obs = run_observations(run_dir, set_id, parser)
                    if obs is None:
                        missing += 1
                    else:
                        runs[(arm, r, set_id)] = obs
                if vals:
                    auc[set_id][arm] = np.mean(vals, axis=0)
        if not runs:
            continue
        ref = reference(runs.values())
        z_ref = {k: v[0] for k, v in ref.items()}
        pix = {}
        for o in runs.values():
            pix.update(zip(o["key"], map(tuple, o["pix"])))
        lab = {}
        for imid in sorted({k[1] for k in ref}):
            name = images[imid].name
            if name not in refs:
                with h5py.File(ref_path, "r") as f:
                    refs[name] = {k: f[name][k][()] for k in ("depth", "dmin", "dmax", "count")} if name in f else None
            ks = [k for k in ref if k[1] == imid and ref[k][1]]  # agreement first
            if refs[name] is None or not ks:
                continue
            p, zr = np.array([pix[k] for k in ks]), np.array([z_ref[k] for k in ks])
            surface, edge = ref_labels(refs[name], p, zr)
            depth = images[imid].depth
            if not np.array_equal(np.floor(depth.kps[[k[2] for k in ks]]).astype(int), p):
                sys.exit(f"{scene} {imid}: mapper keypoints differ from the saved models'")
            ks = [k for k, s in zip(ks, surface) if s]
            if not ks:
                continue
            edge = edge[surface]
            p2ds = [k[2] for k in ks]
            read = depth.data_prior_at_kps(depth.kps[p2ds])
            for k, r_, m_, e_ in zip(ks, read, depth.mixture["modes"][p2ds], edge):
                lab[k] = (r_, m_, e_)
        keys = sorted(lab)
        if not keys:
            continue
        zr = np.array([z_ref[k] for k in keys])
        read = np.array([lab[k][0] for k in keys])
        mis, flag, truth, conf = read_labels(read, np.array([lab[k][1] for k in keys]), zr, [k[:2] for k in keys])
        label = {k: (m_, f_, t_, lab[k][2], c_) for k, m_, f_, t_, c_ in zip(keys, mis, flag, truth, conf)}
        for i, name in enumerate(LABELS):
            pooled[(mode, name)].append(np.array([label[k][i] for k in keys]))
        for set_id in testsets:
            ks = [k for k in keys if k[0] == set_id]
            if ks:
                cols = {n: np.array([label[k][i] for k in ks]) for i, n in enumerate(LABELS)}
                sets.append([scene, mode, set_id] + set_row(cols, auc[set_id], arms))
        # per run (arm, repeat, set): one scale from the estimated-camera depths to z_ref, then the error
        scored = {}
        for run, o in runs.items():
            keep = np.array([k in label for k in o["key"]])
            if keep.any():
                kk = [k for k, kp in zip(o["key"], keep) if kp]
                zr = np.array([z_ref[k] for k in kk])
                z_est = np.median(zr / o["z_cam"][keep]) * o["z_cam"][keep]
                scored[run] = (kk, np.abs(np.log(z_est) - np.log(zr)))
        for arm in arms:
            for r in range(exp["REPEATS"]):
                parts = [v for (a, rr, _), v in scored.items() if a == arm and rr == r]
                if not parts:
                    continue
                kk, err = [k for p_ in parts for k in p_[0]], np.concatenate([p_[1] for p_ in parts])
                for sub, sel in subsets(kk, label).items():
                    geo.append([scene, mode, arm, r, sub, int(sel.sum()), share(sel)] + err_stats(err[sel]))
                    errs[(mode, arm, sub)].append(err[sel])
        # paired: the same keypoint in the same repeat and set, scored by both arms
        for a, c in PAIRS:
            per_sub = defaultdict(list)
            for (arm, r, set_id), (ka, ea) in scored.items():
                if arm != a or (c, r, set_id) not in scored:
                    continue
                kc, ec = scored[(c, r, set_id)]
                ia, ic = match(ka, kc)
                d = ec[ic] - ea[ia]
                for sub, sel in subsets([ka[i] for i in ia], label).items():
                    if sub in PAIRED_SUBSETS:
                        per_sub[sub].append(d[sel])
            for sub in PAIRED_SUBSETS:
                if per_sub[sub]:
                    d = np.concatenate(per_sub[sub])
                    paired.append([scene, mode, a, c, sub, len(d)] + delta_stats(d))
                    deltas[(mode, a, c, sub)].append(d)
    return {"geo": geo, "sets": sets, "errs": dict(errs), "pooled": dict(pooled), "missing": missing,
            "paired": paired, "deltas": dict(deltas)}


PAIRED_SUBSETS = ("all", "read_ok", "confirmed", "other_misread")


def subsets(keys, label):
    """Subset masks of keypoints from the shared labels."""
    m_, e_, c_ = (np.array([label[k][i] for k in keys]) for i in (0, 3, 4))
    return {"all": np.ones(len(keys), bool), "edge": e_ == 1, "non_edge": e_ == 0, "misread": m_, "read_ok": ~m_,
            "confirmed": c_, "other_misread": m_ & ~c_}


def delta_stats(d):
    return [share(d < 0), f"{np.median(d):+.4f}", f"{d.mean():+.4f}"] if len(d) else ["", "", ""]


def bootstrap(d, rng):
    means = rng.choice(d, (N_BOOT, len(d))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def binning(sets, arms, column, n_arm_cols):
    """Terciles of a set column; per bin and pair the mean paired AUC@1 and AUC@5 difference with a bootstrap CI."""
    rng = np.random.default_rng(0)
    vals = np.array([float(s[column]) if s[column] != "" else np.nan for s in sets])
    ok = ~np.isnan(vals)
    q = np.quantile(vals[ok], [1 / 3, 2 / 3])
    bins = np.digitize(vals, q, right=True)
    for b in range(3):
        sel = [s for s, v, bb in zip(sets, ok, bins) if v and bb == b]
        lo = vals[ok][bins[ok] == b]
        if not len(lo):
            print(f"  bin {b}: no sets")
            continue
        print(f"  bin {b} ({lo.min():.3f}-{lo.max():.3f}, {len(sel)} sets)")
        for a, c in PAIRS:
            if a not in arms or c not in arms:
                continue
            line = []
            for ti, t in enumerate(THRESHOLDS[:2]):
                ia, ic = (n_arm_cols + arms.index(x) * len(THRESHOLDS) + ti for x in (a, c))
                d = np.array([float(s[ic]) - float(s[ia]) for s in sel if s[ia] != "" and s[ic] != ""])
                if len(d):
                    ci = bootstrap(d, rng)
                    line.append(f"AUC@{t} {d.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] n={len(d)}")
            print(f"    {c} - {a}: " + "; ".join(line))


def scene_images(scene, modes, out, dataset=None, parser_cls=None, config="thesis/maxmix", imids=None, tag=""):
    """Parser and mapper images of one scene: one mapper without mapping, so the prior and its fitted mixture of
    every image of the modes' test sets (or of imids, with its own tag). Dataset and parser default to ETH3D's."""
    # mpsfm imports after numpy: pycolmap loaded first makes matplotlib's ft2font abort
    from mpsfm.data_proc.eth3d import ETH3DDataset, ETH3DParser
    from mpsfm.sfm.mapper import MpsfmMapper
    from mpsfm.utils.tools import load_cfg
    from mpsfm.vars import gvars

    dataset = dataset or ETH3DDataset
    parser = (parser_cls or ETH3DParser)(scene)
    ref_imids = set(imids or [])
    for mode in [] if imids else modes:
        p = dataset.testsets / scene / f"{mode}.yaml"
        if p.exists():
            ref_imids |= {i for ims in yaml.safe_load(open(p)).values() for i in ims}
    # one mapper without mapping per scene: the monocular prior and its fitted mixture of every image
    conf = load_cfg(gvars.SFM_CONFIG_DIR / f"{config}.yaml", return_name=False)
    conf.verbose = 0
    conf.extract = []
    MpsfmMapper.freeze_conf = False
    mapper = MpsfmMapper(
        conf=conf,
        references=[parser.rec.images[i].name for i in sorted(ref_imids)],
        cache_dir=dataset.default_cache_dir / scene,
        sfm_outputs_dir=out / "sfm_tmp" / scene / tag,
        scene_parser=parser,
        ref_imids=sorted(ref_imids),
    )
    return parser, mapper.mpsfm_rec.images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    ap.add_argument("--modes", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    exp = parse_experiment(REPO / "experiments" / f"{args.experiment}.sh")
    modes = args.modes or exp["MODES"]
    arms = [Path(c).stem for c in exp["CONFIGS"] if "baseline" not in read_yaml(REPO / "configs" / f"{c}.yaml")]
    cache = args.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    results = {}
    for scene in args.scenes:
        path = cache / f"{scene}.v{CACHE_VERSION}.pkl"
        if path.exists():
            results[scene] = pickle.loads(path.read_bytes())
            continue
        from mpsfm.data_proc.eth3d import ETH3DDataset

        parser, images = scene_images(scene, modes, args.out)
        results[scene] = analyze_scene(scene, exp, modes, arms, parser, images, ETH3DDataset)
        path.write_bytes(pickle.dumps(results[scene]))
        print(f"{scene}: {len(results[scene]['sets'])} sets, {results[scene]['missing']} missing runs")

    geo_header = ["scene", "mode", "config", "repeat", "subset", "n", "share"]
    geo_header += ["err_median", "err_mean", "err_p90", f"share_err_gt_{LOG_THRESH}"]
    set_header = ["scene", "mode", "set", "n_valid", "share_edge", "share_misread", "share_flagged", "share_confirmed"]
    set_header += ["flag_precision_misread", "flag_recall_misread", "flag_precision_edge", "flag_recall_edge"]
    set_header += ["misread_truth_in_modes"] + [f"{a}_auc{t}" for a in arms for t in THRESHOLDS]
    geo = [row for r in results.values() for row in r["geo"]]
    sets = [row for r in results.values() for row in r["sets"]]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / f"{args.experiment}_eth3d_geometry.csv", geo_header, geo)
    write_csv(args.out / f"{args.experiment}_eth3d_sets.csv", set_header, sets)
    pair_header = ["scene", "mode", "first", "second", "subset", "n", "share_improved", "delta_median", "delta_mean"]
    paired = [row for r in results.values() for row in r["paired"]]
    write_csv(args.out / f"{args.experiment}_eth3d_geometry_paired.csv", pair_header, paired)

    print("mode n_valid share_edge share_misread share_flagged share_confirmed precision_misread recall_misread "
          "truth_in_misread")
    for mode in modes:
        cols = {n: [a for r in results.values() for a in r["pooled"].get((mode, n), [])] for n in LABELS}
        if not cols["misread"]:
            continue
        m, f, t, e, c = (np.concatenate(cols[n]) for n in LABELS)
        print(mode, len(m), share(e == 1, e >= 0), share(m), share(f), share(c), share(m, f), share(f, m), share(t, m))
    subs = ("confirmed", "other_misread", "read_ok", "edge", "non_edge")
    print("\nmode config median error (n): " + " ".join(subs))
    for mode in modes:
        for arm in arms:
            e = [np.concatenate([a for r in results.values() for a in r["errs"].get((mode, arm, s), [])] or [[]])
                 for s in subs]
            if any(len(x) for x in e):
                print(mode, arm, *[f"{np.median(x):.4f} ({len(x)})" if len(x) else "-" for x in e])
    print("\nmode first second subset n share_improved delta_median delta_mean (pooled over scenes)")
    for mode in modes:
        for a, c in PAIRS:
            for sub in PAIRED_SUBSETS:
                d = [x for r in results.values() for x in r["deltas"].get((mode, a, c, sub), [])]
                if d:
                    d = np.concatenate(d)
                    print(mode, a, c, sub, len(d), *delta_stats(d))
    n_arm_cols = set_header.index(f"{arms[0]}_auc{THRESHOLDS[0]}")
    for column in ("share_confirmed", "share_misread"):
        print(f"\nsets by terciles of {column}: mean paired difference, bootstrap 95 % interval over sets")
        binning(sets, arms, set_header.index(column), n_arm_cols)
    print(f"\nmissing runs (no sparse model): {sum(r['missing'] for r in results.values())}")


if __name__ == "__main__":
    main()
