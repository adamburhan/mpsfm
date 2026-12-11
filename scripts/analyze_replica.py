"""Per-observation depth analysis of a Replica experiment run with --diag.

Usage (inside the container): python scripts/analyze_replica.py <experiment> --out <dir>

For every run of the experiment it reads the saved sparse model, the last global-BA dump of each image
and the true poses, and measures each observation against the track triangulated with the true poses.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from table import parse_experiment  # noqa: E402  (scripts/ is on sys.path when run as a script)

LOG_THRESH = 0.05  # log-depth distance that counts as a different surface
REPROJ_GATE = 3.0  # px; the true-pose triangulation must explain the track
SURF_RADIUS = 3  # px; the true depth map must show the reference surface this close to the keypoint
TRUE_PRIOR = "gtdepth"  # extractors.depth of the true-depth arms
BOUNDARY_BINS = [0, 1, 2, 4, 8, 16, np.inf]  # px from the nearest depth discontinuity
TRI_BINS = [0, 1, 2, 4, 8, 16, np.inf]  # degrees, widest triangulation angle of the track
PAIRS = [("unimodal", "maxmix"), ("unimodal_robust", "maxmix_robust")]
PAIRS += [("masked", "maxmix"), ("masked_robust", "maxmix_robust")]
PAIRS += [("unimodal", "unimodal_cauchy"), ("unimodal", "unimodal_filter")]
PAIRS += [("unimodal_cauchy", "maxmix_cauchy"), ("unimodal_filter", "maxmix_filter")]
PAIRS += [("gt_" + a, "gt_" + b) for a, b in PAIRS]
PAIRS += [("gt_unimodal", "gt_maxmix_lift"), ("gt_unimodal_robust", "gt_maxmix_robust_lift")]
PAIRS += [("gt_maxmix", "gt_maxmix_lift"), ("gt_maxmix_robust", "gt_maxmix_robust_lift")]
SHIFT_PAIRS = [("gt_unimodal_robust", "gt_maxmix_robust"), ("gt_unimodal_robust", "gt_masked_robust")]
SHIFT_PAIRS += [("gt_unimodal_robust", "gt_maxmix_robust_lift"), ("gt_masked_robust", "gt_maxmix_robust")]
SHIFT_PAIRS += [("gt_maxmix_robust", "gt_maxmix_robust_lift")]
PAIRS += [(a + s, b + s) for s in ("", "_grow4", "_shrink4") for a, b in SHIFT_PAIRS if (a + s, b + s) not in PAIRS]
LIFT_PLACES = ("init", "triangulate", "retriangulate")


# --- geometry, as in scripts/analyze_geometry_replica.py ---


def umeyama(src, dst):
    """Similarity (s, R, t) with dst ~= s * R @ src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    cs, cd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(cd.T @ cs / len(src))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    s = np.trace(np.diag(S) @ D) / (cs**2).sum() * len(src)
    R = U @ D @ Vt
    return s, R, mu_d - s * R @ mu_s


def triangulate(obs, projs):
    """DLT over (xy, P) observations; returns (X, mean reprojection error in px)."""
    A = []
    for (x, y), P in zip(obs, projs):
        A += [x * P[2] - P[0], y * P[2] - P[1]]
    X = np.linalg.svd(np.asarray(A))[2][-1]
    X = X[:3] / X[3]
    errs = []
    for (x, y), P in zip(obs, projs):
        p = P @ np.append(X, 1.0)
        if p[2] <= 0:
            return X, np.inf
        errs.append(np.hypot(p[0] / p[2] - x, p[1] / p[2] - y))
    return X, float(np.mean(errs))


def tri_angle(X, centres):
    """Widest angle in degrees at X between the rays to the camera centres; 0 with fewer than two."""
    if len(centres) < 2:
        return 0.0
    rays = np.asarray(centres, float) - X
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return float(np.degrees(np.arccos(np.clip(rays @ rays.T, -1.0, 1.0)).max()))


# --- numeric core: pure functions of arrays ---


def unit_factor(z_est, d3d_post):
    """Dump-to-true depth factor of one image and its spread (q90/q10 - 1 of the ratio)."""
    ratio = z_est / d3d_post
    return float(np.median(ratio)), float(np.quantile(ratio, 0.9) / np.quantile(ratio, 0.1) - 1)


def observation_flags(c, prior, z_trk, d3d_post, modes=None, sigmas=None, weights=None):
    """Per-row flags; prior, modes and d3d_post in dump units, z_trk in true units, c = dump-to-true factor."""
    out = {"misread": np.abs(np.log(c * prior) - np.log(z_trk)) > LOG_THRESH}
    if modes is None:
        return out
    lm = np.log(modes.clip(1e-6, None))
    out["two_modes"] = np.abs(lm[:, 1] - lm[:, 0]) > 1e-9
    if sigmas is not None:
        # LogScaledMaxMixDepthErrorCostFunction: argmin of whitened^2 + 2 log(sigma/w), first mode on ties
        score = ((np.log(d3d_post)[:, None] - lm) / sigmas) ** 2 + 2 * np.log(sigmas / weights)
        out["winner"] = np.argmin(score, axis=1)
    dist = np.abs(lm + np.log(np.reshape(c, (-1, 1))) - np.log(z_trk)[:, None])
    out["truth_in_modes"] = dist.min(axis=1) < LOG_THRESH
    out["right_mode"] = np.argmin(dist, axis=1)
    if sigmas is not None:
        out["selected_right"] = out["winner"] == out["right_mode"]
    return out


def share(mask, among=None):
    among = np.ones(len(mask), bool) if among is None else among
    return f"{mask[among].mean():.4f}" if among.any() else ""


def geometry_rows(head, obs):
    """Rows of the geometry table for one run; head = [scene, mode, config, repeat]."""
    err, misread = obs["err"], obs["misread"]
    rows = []
    for subset, m in [("all", np.ones(len(err), bool)), ("read_ok", ~misread), ("misread", misread)]:
        e = err[m]
        row = head + [subset, int(m.sum()), share(m), share(obs["in_ba"], m)]
        if len(e):
            row += [f"{np.median(e):.4f}", f"{e.mean():.4f}", f"{np.quantile(e, 0.9):.4f}", share(e > LOG_THRESH)]
        else:
            row += [""] * 4
        if "two_modes" in obs:
            two = obs["two_modes"] & m
            clear = two & obs["truth_in_modes"]
            row += [share(obs["two_modes"], m), share(obs["truth_in_modes"], two)]
            selected = share(obs["selected_right"], clear) if "selected_right" in obs else ""
            row += [selected, share(obs["right_mode"] == 1, clear)]
        else:
            row += [""] * 4
        rows.append(row + [f"{obs['unit_spread_max']:.4f}"])
    return rows


def match(keys_a, keys_b):
    """Indices (ia, ib) of rows with equal keys."""
    index_a = {k: i for i, k in enumerate(keys_a)}
    pairs = [(index_a[k], j) for j, k in enumerate(keys_b) if k in index_a]
    return tuple(np.array([p[i] for p in pairs], dtype=int) for i in (0, 1))


def paired_rows(head, a, b):
    """Rows of the paired table; subsets from the unimodal run's misread flag."""
    ia, ib = match(a["key"], b["key"])
    delta = b["err"][ib] - a["err"][ia]
    misread = a["misread"][ia]
    rows = []
    for subset, m in [("all", np.ones(len(ia), bool)), ("read_ok", ~misread), ("misread", misread)]:
        d = delta[m]
        stats = [share(d < 0), f"{np.median(d):+.4f}", f"{d.mean():+.4f}"] if len(d) else ["", "", ""]
        rows.append(head + [subset, int(m.sum())] + stats)
    return rows


# --- reading runs ---


def last_global_dumps(diag_dir):
    """imid -> last dump whose ba_mode is global."""
    out = {}
    for f in sorted(diag_dir.glob("*_ba_*.npz")):
        d = dict(np.load(f, allow_pickle=True))
        if str(d["ba_mode"]) == "global":
            out[int(f.stem.split("_ba_")[1])] = d  # sorted by sequence number, so the last one wins
    return out


def analyze_run(run_dir, set_id, set_imids, parser, dropped):
    """Per-observation arrays of one run, or None if its model or dumps are missing."""
    import pycolmap

    sparse, dumps = run_dir / "sparse" / "0", last_global_dumps(run_dir / "diag")
    if not sparse.exists() or not dumps:
        return None
    rec = pycolmap.Reconstruction(sparse)
    reg = list(rec.reg_image_ids())
    if len(reg) < 3:
        return None
    centers = [rec.images[i].cam_from_world.inverse().translation for i in reg]
    s_al, R_al, t_al = umeyama(np.array(centers), np.array([parser.pose(i).inverse().translation for i in reg]))
    K = parser.camera(reg[0]).calibration_matrix()
    w2c = {i: parser.pose(i).matrix() for i in set_imids}
    proj = {i: K @ w2c[i] for i in set_imids}
    tracks = {}

    cols = defaultdict(list)
    spreads = []
    for imid in reg:
        if imid not in dumps:
            continue
        d = dumps[imid]
        R, t = w2c[imid][:, :3], w2c[imid][:, 3]
        keep, z_est, z_trk, tri = [], [], [], []
        for r, pid in enumerate(d["p3Ds"].astype(int).tolist()):
            if pid not in rec.points3D:
                dropped["not in model"] += 1
                continue
            z = (R @ (s_al * R_al @ rec.points3D[pid].xyz + t_al) + t)[2]
            if z <= 0 or d["d3d_post"][r] <= 0:
                dropped["non-positive depth"] += 1
                continue
            if pid not in tracks:
                obs = [
                    (rec.images[el.image_id].points2D[el.point2D_idx].xy, proj[el.image_id])
                    for el in rec.points3D[pid].track.elements
                    if el.image_id in proj
                ]
                X, reproj = triangulate(*zip(*obs)) if len(obs) >= 2 else (None, np.inf)
                ims = [el.image_id for el in rec.points3D[pid].track.elements if el.image_id in proj]
                centres = [-w2c[i][:, :3].T @ w2c[i][:, 3] for i in ims]  # true camera centres
                tracks[pid] = (X, reproj, tri_angle(X, centres) if X is not None else 0.0)
            X, reproj, angle = tracks[pid]
            zt = (R @ X + t)[2] if reproj <= REPROJ_GATE else -1.0
            keep.append(r)
            z_est.append(z)
            z_trk.append(zt)
            tri.append(angle)
        if not keep:
            continue
        keep, z_est, z_trk, tri = np.array(keep), np.array(z_est), np.array(z_trk), np.array(tri)
        c, spread = unit_factor(z_est, d["d3d_post"][keep])  # from every row in the model, before the gate
        spreads.append(spread)
        ok = z_trk > 0
        dropped["track gate"] += int((~ok).sum())
        keep, z_est, z_trk, tri = keep[ok], z_est[ok], z_trk[ok], tri[ok]
        mix = [d[k][keep] for k in ("modes", "mode_sigmas", "mode_weights")] if "modes" in d else [None] * 3
        if str(d["depth_factor"]) != "maxmix":
            mix[1:] = [None, None]  # no mode selection in the factor: the modes are only a flag
        flags = observation_flags(c, d["obs_depths"][keep], z_trk, d["d3d_post"][keep], *mix)
        for k, v in flags.items():
            cols[k].append(v)
        cols["err"].append(np.abs(np.log(z_est) - np.log(z_trk)))
        cols["z_est"].append(z_est)
        cols["z_trk"].append(z_trk)
        cols["tri_angle"].append(tri)
        cols["in_ba"].append(d["in_ba"][keep].astype(bool))
        cols["key"] += [(set_id, imid, int(p)) for p in d["p2Ds"][keep]]
        # inputs of the shared labels; kps are COLMAP coordinates (hloc + 0.5), so floor is the pixel containing them
        cols["prior"].append(d["obs_depths"][keep])
        cols["unit"].append(np.full(len(keep), c))
        cols["d3d_post"].append(d["d3d_post"][keep])
        cols["pix"].append(np.floor(d["kps"][keep]).astype(int))
        for k, v in zip(("modes", "mode_sigmas", "mode_weights"), mix):
            if v is not None:
                cols[k].append(v)
    if not spreads:
        return None
    obs = {k: (v if k == "key" else np.concatenate(v)) for k, v in cols.items()}
    obs["unit_spread_max"] = max(spreads)
    return obs


def reference(runs):
    """key -> (median track depth over the runs, whether every run agrees with it)."""
    z = defaultdict(list)
    for o in runs:
        for k, v in zip(o["key"], o["z_trk"]):
            z[k].append(v)
    out = {}
    for k, v in z.items():
        ref = float(np.median(v))
        out[k] = (ref, bool(np.all(np.abs(np.log(v) - np.log(ref)) < LOG_THRESH)))
    return out


def surface_ok(gt, pix, z_ref):
    """Per keypoint: a valid true-depth pixel within SURF_RADIUS of its pixel lies on the reference depth."""
    h, w = gt.shape
    dv, du = np.mgrid[-SURF_RADIUS : SURF_RADIUS + 1, -SURF_RADIUS : SURF_RADIUS + 1]
    disk = dv**2 + du**2 <= SURF_RADIUS**2
    vv, uu = pix[:, 1, None] + dv[disk], pix[:, 0, None] + du[disk]
    inb = (vv >= 0) & (vv < h) & (uu >= 0) & (uu < w)
    d = gt[vv.clip(0, h - 1), uu.clip(0, w - 1)]
    near = np.abs(np.log(np.where(d > 0, d, 1.0)) - np.log(z_ref)[:, None]) < LOG_THRESH
    return (inb & (d > 0) & near).any(axis=1)


def read_misread(runs, z_ref):
    """key -> misread from the median read depth (true units) over runs that share a depth prior."""
    r = defaultdict(list)
    for o in runs:
        for k, v in zip(o["key"], o["unit"] * o["prior"]):
            r[k].append(v)
    return {k: bool(abs(np.log(np.median(v)) - np.log(z_ref[k])) > LOG_THRESH) for k, v in r.items()}


def relabel(obs, valid, z_ref, misread):
    """A run's observations on valid keys, scored against the shared reference and read labels."""
    idx = np.array([i for i, k in enumerate(obs["key"]) if k in valid], dtype=int)
    keys = [obs["key"][i] for i in idx]
    zr = np.array([z_ref[k] for k in keys])
    mix = [obs[k][idx] if k in obs else None for k in ("modes", "mode_sigmas", "mode_weights")]
    out = observation_flags(obs["unit"][idx], obs["prior"][idx], zr, obs["d3d_post"][idx], *mix)
    out["misread"] = np.array([misread[k] for k in keys], dtype=bool)
    out["err"] = np.abs(np.log(obs["z_est"][idx]) - np.log(zr))
    out.update(key=keys, in_ba=obs["in_ba"][idx], unit_spread_max=obs["unit_spread_max"], z_ref=zr)
    out["z_est"] = obs["z_est"][idx]
    out["tri_angle"] = obs["tri_angle"][idx]
    return out


def boundary_distance(gt):
    """Per pixel, the distance in pixels to the nearest depth discontinuity of a true depth map: two valid
    4-neighbours more than LOG_THRESH apart in log depth (invalid depth is not a boundary)."""
    valid = gt > 0
    ld = np.log(np.where(valid, gt, 1.0))
    edge = np.zeros(gt.shape, bool)
    jx = valid[:, :-1] & valid[:, 1:] & (np.abs(np.diff(ld, axis=1)) > LOG_THRESH)
    jy = valid[:-1] & valid[1:] & (np.abs(np.diff(ld, axis=0)) > LOG_THRESH)
    edge[:, :-1] |= jx
    edge[:, 1:] |= jx
    edge[:-1] |= jy
    edge[1:] |= jy
    if not edge.any():
        return np.full(gt.shape, np.inf, np.float32)
    return cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def shared_labels(sm, prior, gt_depth):
    """Relabelled runs of one (scene, mode) and its label-table counts; sm: (stem, repeat) -> observations."""
    ref = reference(sm.values())
    z_ref = {k: v[0] for k, v in ref.items()}
    pix = {}
    for o in sm.values():
        pix.update(zip(o["key"], map(tuple, o["pix"])))
    surface, nearest, dist = {}, {}, {}
    for imid in sorted({k[1] for k in ref}):
        ks = [k for k in ref if k[1] == imid]
        gt, p = gt_depth(imid), np.array([pix[k] for k in ks])
        ok = surface_ok(gt, p, np.array([z_ref[k] for k in ks]))
        surface.update(zip(ks, ok))
        # true depth at full resolution in the containing pixel, against the pipeline's interpolated read
        h, w = gt.shape
        inb = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        rows, cols = p[:, 1].clip(0, h - 1), p[:, 0].clip(0, w - 1)
        nearest.update(zip(ks, np.where(inb, gt[rows, cols], 0.0)))
        dist.update(zip(ks, np.where(inb, boundary_distance(gt)[rows, cols], np.inf)))
    valid = {k for k, (_, agree) in ref.items() if agree and surface[k]}
    counts = {"n_keys": len(ref), "n_valid": len(valid)}
    counts["dropped_disagree"] = sum(1 for k, (_, agree) in ref.items() if not agree and surface[k])
    counts["dropped_no_surface"] = sum(1 for k in ref if not surface[k])
    shares, out, reads = {}, {}, None
    for group in dict.fromkeys(prior[s] for s, _ in sm):
        misread = read_misread([o for (s, _), o in sm.items() if prior[s] == group], z_ref)
        vk = [k for k in valid if k in misread]
        shares[group] = np.mean([misread[k] for k in vk]) if vk else None
        if group == TRUE_PRIOR:
            reads = read_cross(vk, misread, nearest, z_ref)
        for (s, r), o in sm.items():
            if prior[s] == group:
                out[(s, r)] = relabel(o, valid, z_ref, misread)
                out[(s, r)]["boundary_dist"] = np.array([dist[k] for k in out[(s, r)]["key"]])
    return out, counts, shares, reads


def boundary_rows(head, err, dist):
    """Per distance bin: n, median error, share above LOG_THRESH."""
    rows = []
    for lo, hi in zip(BOUNDARY_BINS[:-1], BOUNDARY_BINS[1:]):
        e = err[(dist >= lo) & ((dist < hi) | (hi == np.inf))]  # images without a boundary count as far
        stats = [f"{np.median(e):.4f}", f"{(e > LOG_THRESH).mean():.4f}"] if len(e) else ["", ""]
        rows.append(head + [f"{lo:g}-{hi:g}", len(e)] + stats)
    return rows


def evidence_rows(head, a, b):
    """Per triangulation-angle bin of a's misread keypoints: n, median errors of a and b, share where b
    improves, share where b (then a, when a is two-mode itself) selects the right mode; a = first run, b = second."""
    ia, ib = match(a["key"], b["key"])
    m = a["misread"][ia]
    ia, ib = ia[m], ib[m]
    angle = a["tri_angle"][ia]
    rows = []
    for lo, hi in zip(TRI_BINS[:-1], TRI_BINS[1:]):
        sel = (angle >= lo) & ((angle < hi) | (hi == np.inf))
        ea, eb = a["err"][ia[sel]], b["err"][ib[sel]]
        stats = [f"{np.median(ea):.4f}", f"{np.median(eb):.4f}", share(eb < ea)] if sel.any() else ["", "", ""]
        right = []
        for o, i in ((b, ib[sel]), (a, ia[sel])):
            clear = (o["two_modes"][i] & o["truth_in_modes"][i]) if "two_modes" in o else None
            right.append(share(o["selected_right"][i], clear) if "selected_right" in o and clear is not None else "")
        rows.append(head + [f"{lo:g}-{hi:g}", int(sel.sum())] + stats + right)
    return rows


def lift_stats(recs, z_ref):
    """Lift decisions (key, read, mode2, err_read, err_mode2, n_views, picked): n, share picking the second mode;
    among keys with a reference, n and the shares where the picked candidate and where the read is the one closer to
    it in log depth; share whose per-view RMS reprojection errors of the two candidates differ by less than 1 px."""
    if not recs:
        return [0, "", 0, "", "", ""]
    key = [r[0] for r in recs]
    read, mode2, e0, e1, nv, picked = np.array([r[1:] for r in recs], float).T
    has = np.array([k in z_ref for k in key], bool)
    zr = np.array([z_ref.get(k, np.nan) for k in key], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        closer = (np.abs(np.log(mode2 / zr)) < np.abs(np.log(read / zr))).astype(float)  # 1: the second mode
        rms = np.sqrt(np.stack([e0, e1]) / np.maximum(nv, 1))
    near = np.abs(rms[0] - rms[1]) < 1.0
    return [len(recs), share(picked == 1), int(has.sum()), share(picked == closer, has), share(closer == 0, has),
            share(near)]


def lift_rows(head, runs_dumps, z_ref):
    """Rows of the lift table per place, pooled over runs; runs_dumps: per run, (place, set_id, dump) in sequence
    order. Columns over all decisions, then over each keypoint's last decision of the run."""
    rows = []
    for place in LIFT_PLACES:
        recs, last = [], []
        for dumps in runs_dumps:
            seen = {}
            for pl, set_id, d in dumps:
                if pl != place:
                    continue
                for j in range(len(d["imid"])):
                    key = (set_id, int(d["imid"][j]), int(d["p2d"][j]))
                    rec = (key,) + tuple(float(d[c][j]) for c in ("read", "mode2", "err_read", "err_mode2",
                                                                  "n_views", "picked"))
                    recs.append(rec)
                    seen[key] = rec
            last += list(seen.values())
        if recs:
            rows.append(head + [place] + lift_stats(recs, z_ref) + lift_stats(last, z_ref))
    return rows


def lift_dumps(run_dir, set_id):
    """The lift_<place> dumps of one run in sequence order, as (place, set_id, dump)."""
    out = []
    for f in sorted((run_dir / "diag").glob("*_lift_*.npz")):
        out.append((f.stem.split("_lift_")[1], set_id, dict(np.load(f))))
    return out


def collect_runs(exp, scene, mode, parser, dataset, dropped, missing):
    """(stem, repeat) -> observations over every set of one (scene, mode) of the experiment."""
    path = dataset.testsets / scene / f"{mode}.yaml"
    testsets = yaml.safe_load(open(path)) if path.exists() else {}
    runs = {}
    for stem in [Path(c).stem for c in exp["CONFIGS"]]:
        for r in range(exp["REPEATS"]):
            per_set = []
            for set_id, imids in testsets.items():
                run_dir = dataset.default_exp_dir / "reconstruction" / mode / scene / str(set_id)
                obs = analyze_run(run_dir / f"{stem}_r{r}", set_id, imids, parser, dropped)
                if obs is None:
                    missing.append((scene, mode, set_id, stem, r))
                else:
                    per_set.append(obs)
            if per_set:
                runs[(stem, r)] = concat(per_set)
    return runs


def priors(exp):
    """stem -> extractors.depth of its config: the groups that share a read label."""
    prior = {}
    for conf in exp["CONFIGS"]:
        depth = (yaml.safe_load(open(REPO / "configs" / f"{conf}.yaml")).get("extractors") or {}).get("depth")
        if depth is None:
            sys.exit(f"configs/{conf}.yaml does not set extractors.depth")
        prior[Path(conf).stem] = depth
    return prior


def read_cross(keys, misread, nearest, z_ref):
    """Misread under the pipeline read and under the nearest full-resolution true depth, and their 2x2 counts."""
    ok = [k for k in keys if nearest[k] > 0]
    pipe = np.array([misread[k] for k in ok], dtype=bool)
    near = np.array([abs(np.log(nearest[k]) - np.log(z_ref[k])) > LOG_THRESH for k in ok], dtype=bool)
    return {
        "n": len(ok), "misread_pipeline": f"{pipe.mean():.4f}" if ok else "",
        "misread_nearest": f"{near.mean():.4f}" if ok else "", "both": int((pipe & near).sum()),
        "only_pipeline": int((pipe & ~near).sum()), "only_nearest": int((~pipe & near).sum()),
        "neither": int((~pipe & ~near).sum()), "nearest_invalid": len(keys) - len(ok),
    }


def concat(runs):
    """Observations of several runs (or sets) as one; keys must be unique across them for pairing."""
    out = {"unit_spread_max": max(r["unit_spread_max"] for r in runs)}
    for k in runs[0]:
        if k != "unit_spread_max":
            out[k] = sum((r[k] for r in runs), []) if k == "key" else np.concatenate([r[k] for r in runs])
    return out


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from mpsfm.data_proc.replica import ReplicaDataset, ReplicaParser

    exp = parse_experiment(REPO / "experiments" / f"{args.experiment}.sh")
    stems = [Path(c).stem for c in exp["CONFIGS"]]
    runs, missing, dropped, parsers = {}, [], defaultdict(int), {}
    for scene in exp["SCENES"]:
        parsers[scene] = ReplicaParser(scene)
        for mode in exp["MODES"]:
            sm = collect_runs(exp, scene, mode, parsers[scene], ReplicaDataset, dropped, missing)
            runs.update({(scene, mode, s, r): o for (s, r), o in sm.items()})

    # one reference and read label per keypoint, shared by the runs of a (scene, mode)
    prior = priors(exp)
    groups = list(dict.fromkeys(prior.values()))
    shared, labels, reads = {}, [], []
    for scene in exp["SCENES"]:
        for mode in exp["MODES"]:
            sm = {(s, r): o for (sc, m, s, r), o in runs.items() if sc == scene and m == mode}
            if not sm:
                continue
            relabelled, counts, shares, cross = shared_labels(sm, prior, parsers[scene].gt_depth)
            if cross is not None:
                reads.append([scene, mode] + list(cross.values()))
            shared.update({(scene, mode, s, r): o for (s, r), o in relabelled.items()})
            fmt = [f"{shares[g]:.4f}" if shares.get(g) is not None else "" for g in groups]
            labels.append([scene, mode] + list(counts.values()) + fmt)
    runs = shared

    geo_header = ["scene", "mode", "config", "repeat", "subset", "n", "share", "share_in_ba"]
    geo_header += ["err_median", "err_mean", "err_p90", f"share_err_gt_{LOG_THRESH}"]
    geo_header += ["share_two_modes", "share_truth_in_modes", "share_selected_right", "share_right_is_mode1"]
    geo_header += ["unit_spread_max"]
    geo = [row for key, obs in runs.items() for row in geometry_rows(list(key), obs)]
    pair_header = ["scene", "mode", "repeat", "unimodal", "two_modes", "subset", "n", "share_improved"]
    pair_header += ["delta_median", "delta_mean"]
    paired, evidence = [], []
    for (scene, mode, stem, r), a in runs.items():
        for uni, two in PAIRS:
            if stem == uni and (scene, mode, two, r) in runs:
                paired += paired_rows([scene, mode, r, uni, two], a, runs[(scene, mode, two, r)])
                evidence += evidence_rows([scene, mode, r, uni, two], a, runs[(scene, mode, two, r)])
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / f"{args.experiment}_geometry.csv", geo_header, geo)
    write_csv(args.out / f"{args.experiment}_geometry_paired.csv", pair_header, paired)
    label_header = ["scene", "mode", "n_keys", "n_valid", "dropped_disagree", "dropped_no_surface"]
    label_header += [f"misread_share_{g}" for g in groups]
    write_csv(args.out / f"{args.experiment}_labels.csv", label_header, labels)
    read_header = ["scene", "mode", "n", "misread_pipeline", "misread_nearest", "both", "only_pipeline"]
    read_header += ["only_nearest", "neither", "nearest_invalid"]
    if reads:
        write_csv(args.out / f"{args.experiment}_reads.csv", read_header, reads)
    boundary = []
    for scene in exp["SCENES"]:
        for mode in exp["MODES"]:
            for stem in stems:
                sel = [o for (sc, m, s, _), o in runs.items() if (sc, m, s) == (scene, mode, stem)]
                if sel:
                    err, dist = (np.concatenate([o[k] for o in sel]) for k in ("err", "boundary_dist"))
                    boundary += boundary_rows([scene, mode, stem], err, dist)
    boundary_header = ["scene", "mode", "arm", "bin", "n", "err_median", f"share_err_gt_{LOG_THRESH}"]
    write_csv(args.out / f"{args.experiment}_boundary.csv", boundary_header, boundary)
    evidence_header = ["scene", "mode", "repeat", "unimodal", "two_modes", "bin", "n", "err_median_unimodal"]
    evidence_header += ["err_median_two_modes", "share_improved", "share_selected_right"]
    evidence_header += ["share_selected_right_first"]
    write_csv(args.out / f"{args.experiment}_evidence.csv", evidence_header, evidence)
    lift = []
    for scene in exp["SCENES"]:
        for mode in exp["MODES"]:
            path = ReplicaDataset.testsets / scene / f"{mode}.yaml"
            testsets = yaml.safe_load(open(path)) if path.exists() else {}
            z_ref = {k: z for (sc, m, _, _), o in runs.items() if (sc, m) == (scene, mode)
                     for k, z in zip(o["key"], o["z_ref"])}
            for stem in [s for s in stems if "_lift" in s]:  # also the shifted-depth lift arms, never _nolift
                exp_dir = ReplicaDataset.default_exp_dir / "reconstruction" / mode / scene
                per_run = [lift_dumps(exp_dir / str(set_id) / f"{stem}_r{r}", set_id)
                           for r in range(exp["REPEATS"]) for set_id in testsets]
                lift += lift_rows([scene, mode, stem], per_run, z_ref)
    if lift:
        half = ["n", "share_picked_mode2", "n_with_reference", "share_picked_closer", "share_read_closer",
                "share_rms_within_1px"]
        lift_header = ["scene", "mode", "arm", "place"] + half + [f"last_{c}" for c in half]
        write_csv(args.out / f"{args.experiment}_lift.csv", lift_header, lift)

    print("config mode n misread_share err_median_read_ok err_median_misread (pooled over scenes and repeats)")
    for stem in stems:
        for mode in exp["MODES"]:
            sel = [obs for (_, m, s, _), obs in runs.items() if s == stem and m == mode]
            if not sel:
                print(f"{stem} {mode} no runs")
                continue
            o = concat(sel)
            med = [f"{np.median(o['err'][m]):.4f}" if m.any() else "" for m in (~o["misread"], o["misread"])]
            print(f"{stem} {mode} {len(o['err'])} {o['misread'].mean():.4f} {med[0]} {med[1]}")
    print("\nunimodal two_modes mode subset n share_improved delta_median delta_mean (pooled)")
    for uni, two in PAIRS:
        for mode in exp["MODES"]:
            keys = [k for k in runs if k[2] == uni and k[1] == mode and (k[0], mode, two, k[3]) in runs]
            if not keys:
                continue
            a = concat([runs[k] for k in keys])
            b = concat([runs[(k[0], mode, two, k[3])] for k in keys])
            # keys carry the set id only, so pool scene and repeat into the key before matching
            a["key"] = [(k, *x) for k in keys for x in runs[k]["key"]]
            b["key"] = [(k, *x) for k in keys for x in runs[(k[0], mode, two, k[3])]["key"]]
            for row in paired_rows([uni, two, mode], a, b):
                print(" ".join(str(v) for v in row))
    print("\n" + " ".join(label_header))
    for row in labels:
        print(" ".join(str(v) for v in row))
    if reads:
        print(f"\ntrue-depth arms, misread by read: {' '.join(read_header)}")
        for row in reads:
            print(" ".join(str(v) for v in row))
    print(f"\nmissing runs (no sparse model or no dumps): {len(missing)}")
    for m in missing:
        print("  ", *m)
    print("dropped rows:", dict(dropped) or "none")


if __name__ == "__main__":
    main()
