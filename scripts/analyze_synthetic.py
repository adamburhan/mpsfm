"""Pose and geometry accuracy of every run of a box-scene experiment (scripts/make_box_scene.py), or of neighbouring
Replica frames (scripts/prep_neighbour_sets_replica.py).

Usage (inside the container): python scripts/analyze_synthetic.py <experiment> --out <dir> [--scenes boxes]
    [--common <config A> <config B>] [--depth-reference]

The camera centres lie on one line, so a similarity fitted to them leaves the rotation about that line free and the
depth of an aligned point in the true camera is wrong (scripts/analyze_replica.py). Here only the scale s of that fit
is used: z_est = s * depth of the landmark in its own estimated camera. The reference is exact: each track gets the
scene quad (scripts/make_box_scene.py, checked against the scene.json written with the images) that rays within
SURF_RADIUS px of its keypoints hit in the most views, ties to the quad closest to the track triangulated with the
true poses, and z_ref is the depth of that quad's plane along the keypoint's own ray. Tracks the true poses do not
explain (REPROJ_GATE) and observations whose view shows no ray to the track's quad near the keypoint are dropped.
A scene without a scene.json (real Replica), or every scene with --depth-reference, takes z_ref from the true depth
map of the keypoint's view instead (depth_reference) and has no fronto / slanted subsets. Everything but the read
labels works from sparse/0 alone (COLMAP arm).
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# scripts/ is on sys.path when run as a script
import make_box_scene as scene
from analyze_replica import (
    LOG_THRESH, REPO, REPROJ_GATE, SURF_RADIUS, last_global_dumps, observation_flags, share, tri_angle, triangulate,
    umeyama, unit_factor, write_csv,
)
from prep_edge_share import edge_flags
from table import cal_error_auc, parse_experiment, read_yaml

AUC_AT = [1, 3, 5]  # deg; from the per-pair errors the pipeline stores (it writes AUC at 1, 5, 20 itself)
TRI_LOW = 2.0  # deg
SUBSETS = ["all", "edge", "not_edge", "misread", "read_ok", "fronto", "slanted"]
_MAPS = {}  # (images dir, true image id) -> ray-cast quad index map


def scene_quads(rgb_dir):
    """The scene's quads with the boxes of the scene.json next to the images; exits if its wall, floor or intrinsics
    differ from scripts/make_box_scene.py."""
    meta = json.loads((Path(rgb_dir).resolve().parent / "scene.json").read_text())
    got = [meta["wall_dist"], meta["wall_size"], meta["floor_size"],
           [meta["intrinsics"][k] for k in ("w", "h", "fx", "fy", "cx", "cy")]]
    want = [scene.WALL_DIST, list(scene.WALL_SIZE), list(scene.FLOOR_SIZE),
            [scene.W, scene.H, scene.FX, scene.FY, scene.CX, scene.CY]]
    if got != want:
        sys.exit(f"{rgb_dir}: scene.json differs from the scene in scripts/make_box_scene.py")
    return scene.quads([tuple(b[k] for k in ("x", "front", "width", "height", "depth", "on")) for b in meta["boxes"]])


def fronto(quad):
    """The wall's and the boxes' front faces, which face the cameras."""
    return quad[1] == "front"


def near_quads(qmap, uv):
    """Quads hit by rays within SURF_RADIUS px of the hloc pixel uv."""
    h, w = qmap.shape
    dv, du = np.mgrid[-SURF_RADIUS: SURF_RADIUS + 1, -SURF_RADIUS: SURF_RADIUS + 1]
    disk = dv**2 + du**2 <= SURF_RADIUS**2
    v, u = np.round(uv[1]).astype(int) + dv[disk], np.round(uv[0]).astype(int) + du[disk]
    inb = (v >= 0) & (v < h) & (u >= 0) & (u < w)
    return set(qmap[v[inb], u[inb]].tolist()) - {-1}


def cam_to_world(w2c):
    """4x4 camera-to-world of a 3x4 world-to-camera."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = w2c[:, :3].T, -w2c[:, :3].T @ w2c[:, 3]
    return T


def depth_reference(depth, uv, z_tri):
    """z_ref of a keypoint (hloc pixel uv) from the true depth map of its view: when the valid depths within
    SURF_RADIUS px hold no jump above LOG_THRESH (sorted log depths), the bilinear depth at the keypoint (nearest pixel
    if a neighbour is invalid); else the depths split at the jumps into surfaces, and the depth of the surface closest
    to the track's true-pose triangulation z_tri at its pixel nearest the keypoint. 0 without a valid pixel."""
    h, w = depth.shape
    dv, du = np.mgrid[-SURF_RADIUS: SURF_RADIUS + 1, -SURF_RADIUS: SURF_RADIUS + 1]
    disk = dv**2 + du**2 <= SURF_RADIUS**2
    v, u = np.round(uv[1]).astype(int) + dv[disk], np.round(uv[0]).astype(int) + du[disk]
    inb = (v >= 0) & (v < h) & (u >= 0) & (u < w)
    v, u = v[inb], u[inb]
    d = depth[v, u]
    v, u, d = v[d > 0], u[d > 0], d[d > 0]
    if not len(d):
        return 0.0
    ld = np.log(d)
    order = np.argsort(ld)
    jump = np.diff(ld[order]) > LOG_THRESH
    if not jump.any():
        x0, y0 = int(np.floor(uv[0])), int(np.floor(uv[1]))
        if 0 <= x0 < w - 1 and 0 <= y0 < h - 1 and (depth[y0: y0 + 2, x0: x0 + 2] > 0).all():
            fx, fy = uv[0] - x0, uv[1] - y0
            c = depth[y0: y0 + 2, x0: x0 + 2]
            return float((1 - fy) * ((1 - fx) * c[0, 0] + fx * c[0, 1]) + fy * ((1 - fx) * c[1, 0] + fx * c[1, 1]))
        return float(d[np.argmin((u - uv[0]) ** 2 + (v - uv[1]) ** 2)])
    label = np.empty(len(d), int)
    label[order] = np.r_[0, np.cumsum(jump)]
    near = min(range(label.max() + 1), key=lambda c: np.abs(ld[label == c] - np.log(z_tri)).min())
    on = label == near
    return float(d[on][np.argmin((u[on] - uv[0]) ** 2 + (v[on] - uv[1]) ** 2)])


def plane_depth(q, w2c, uv):
    """z-depth of the plane of quad q (extended) along the rays K^-1 [u, v, 1] of the hloc pixels uv."""
    _, _, p0, e1, e2, _ = q
    n = np.cross(e1, e2)
    c2w = cam_to_world(w2c)
    d = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(scene.K).T @ c2w[:3, :3].T
    return ((p0 - c2w[:3, 3]) @ n) / (d @ n)


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def pose_stats(rec, reg, parser, spacing):
    """Scale of the similarity fit of the centres, centre errors in % of the set's mean frame spacing, and the
    relative rotation errors over all pairs of registered images (deg)."""
    ce = np.array([rec.images[i].cam_from_world.inverse().translation for i in reg])
    ct = np.array([parser.pose(i).inverse().translation for i in reg])
    s, R, t = umeyama(ce, ct)
    # centres on a line land on the true line whatever rotation about it the fit picks
    err = np.linalg.norm(s * ce @ R.T + t - ct, axis=1)
    Re = {i: rec.images[i].cam_from_world.rotation.matrix() for i in reg}
    Rt = {i: parser.pose(i).rotation.matrix() for i in reg}
    rot = [rot_deg(Re[j] @ Re[i].T @ (Rt[j] @ Rt[i].T).T) for a, i in enumerate(reg) for j in reg[a + 1:]]
    return s, 100 * err / spacing, np.array(rot)


def landmarks(rec, parser):
    """pid -> (point triangulated with the true poses, mean reprojection error, widest angle from the true centres,
    the track's quad or -1)."""
    K = parser.camera(next(iter(rec.images.keys()))).calibration_matrix()
    w2c = {i: parser.pose(i).matrix() for i in rec.images.keys()}
    out = {}
    for pid, p3d in rec.points3D.items():
        ims = [el.image_id for el in p3d.track.elements]
        # hloc pixels (COLMAP xy - 0.5): integer = pixel centre, as in the true camera
        uv = np.array([rec.images[el.image_id].points2D[el.point2D_idx].xy for el in p3d.track.elements]) - 0.5
        X, reproj = triangulate(uv, [K @ w2c[i] for i in ims])
        votes = Counter(q for i, p in zip(ims, uv) for q in near_quads(parser.quad_map(i), p)) if parser.quads else {}
        quad = -1
        if votes:
            top = [q for q, n in votes.items() if n == max(votes.values())]
            z_tri = np.array([(w2c[i] @ np.append(X, 1.0))[2] for i in ims])
            dist = [np.median(np.abs(np.log(np.abs([plane_depth(parser.quads[q], w2c[i], p[None])[0]
                                                    for i, p in zip(ims, uv)]) / np.abs(z_tri)))) for q in top]
            quad = top[int(np.argmin(dist))]
        out[pid] = (X, reproj, tri_angle(X, [-w2c[i][:, :3].T @ w2c[i][:, 3] for i in ims]), quad)
    return out


def observations(rec, reg, parser, s, dumps, lms):
    """Per observation (registered image, keypoint with a 3D point) that passes the gates: err against the exact
    reference, edge label, reference quad, and the read flags (nan where the run has no dump row); also the number
    of observations and of gate drops."""
    cols, counts = defaultdict(list), {"n_obs": 0, "drop_reproj": 0, "drop_surface": 0}
    for i in reg:
        cam = rec.images[i].cam_from_world.matrix()
        w2c = parser.pose(i).matrix()
        obs = [(p2d, p.point3D_id) for p2d, p in enumerate(rec.images[i].points2D) if p.point3D_id in rec.points3D]
        if not obs:
            continue
        p2ds = np.array([o[0] for o in obs])
        xy = np.array([rec.images[i].points2D[o[0]].xy for o in obs])
        z_est = s * np.array([(cam @ np.append(rec.points3D[pid].xyz, 1.0))[2] for _, pid in obs])
        z_tri = np.array([(w2c @ np.append(lms[pid][0], 1.0))[2] for _, pid in obs])
        quad = np.array([lms[pid][3] for _, pid in obs])
        reproj_ok = np.array([lms[pid][1] <= REPROJ_GATE for _, pid in obs]) & (z_tri > 0) & (z_est > 0)
        gt = parser.gt_depth(i)
        if parser.quads:
            qmap = parser.quad_map(i)
            surf_ok = reproj_ok & np.array([q in near_quads(qmap, p) for q, p in zip(quad, xy - 0.5)])
            z_ref = np.ones(len(obs))
            for q in set(quad[surf_ok]):
                z_ref[surf_ok & (quad == q)] = plane_depth(parser.quads[q], w2c, xy[surf_ok & (quad == q)] - 0.5)
        else:
            z_ref = np.array([depth_reference(gt, p, z) if ok else 1.0
                              for p, z, ok in zip(xy - 0.5, z_tri, reproj_ok)])
            surf_ok = reproj_ok.copy()
        surf_ok &= z_ref > 0
        counts["n_obs"] += len(obs)
        counts["drop_reproj"] += int((~reproj_ok).sum())
        counts["drop_surface"] += int((reproj_ok & ~surf_ok).sum())
        keep = surf_ok
        flags = {k: np.full(len(obs), np.nan) for k in ("misread", "two_modes", "truth_in_modes", "selected_right")}
        flags["unit"] = np.full(len(obs), np.nan)  # dump-to-true depth factor
        d = dumps.get(i)
        if d is not None:
            row = {int(p): r for r, p in enumerate(d["p2Ds"])}
            hit = np.array([int(p) in row for p in p2ds])
            rows = np.array([row[int(p)] for p in p2ds[hit]], dtype=int)
            if len(rows):
                c, _ = unit_factor(z_est[hit], d["d3d_post"][rows])  # every matched row, before the gates
                mix = [d[k][rows] if k in d else None for k in ("modes", "mode_sigmas", "mode_weights")]
                if str(d["depth_factor"]) != "maxmix":
                    mix[1:] = [None, None]  # no mode selection in the factor: the modes are only a flag
                f = observation_flags(c, d["obs_depths"][rows], z_ref[hit], d["d3d_post"][rows], *mix)
                f["unit"] = np.full(len(rows), c)
                for k in flags:
                    if k in f:
                        flags[k][np.flatnonzero(hit)] = f[k]
        cols["err"].append(np.abs(np.log(z_est[keep]) - np.log(z_ref[keep])))
        cols["ref_shift"].append(np.abs(np.log(z_ref[keep]) - np.log(z_tri[keep])))
        cols["edge"].append(edge_flags(xy[keep] - 0.5, gt)[0])
        cols["quad"].append(quad[keep])
        if parser.quads:
            cols["fronto"].append(np.array([fronto(parser.quads[q]) for q in quad[keep]], bool))
        for k, v in (("imid", np.full(len(obs), i)), ("p2d", p2ds), ("z_ref", z_ref), ("z_est", z_est),
                     ("true_imid", np.full(len(obs), parser.ids[i])), ("pid", np.array([pid for _, pid in obs]))):
            cols[k].append(v[keep])
        cols["uv"].append(xy[keep] - 0.5)
        for k, v in flags.items():
            cols[k].append(v[keep])
    out = {k: np.concatenate(v) for k, v in cols.items()}
    return out, counts


def geometry_rows(head, o):
    rows = []
    m = o["misread"]
    sel = {"all": np.ones(len(o["err"]), bool), "edge": o["edge"], "not_edge": ~o["edge"], "misread": m == 1,
           "read_ok": m == 0}
    if "fronto" in o:
        sel.update(fronto=o["fronto"], slanted=~o["fronto"])
    for name in [n for n in SUBSETS if n in sel]:
        e = o["err"][sel[name]]
        row = head + [name, len(e)]
        if len(e):
            row += [f"{np.median(e):.4f}", f"{e.mean():.4f}", f"{np.quantile(e, 0.9):.4f}", share(e > LOG_THRESH)]
        else:
            row += [""] * 4
        two, tim, right = (o[k][sel[name]] for k in ("two_modes", "truth_in_modes", "selected_right"))
        clear = (two == 1) & (tim == 1)
        row += [share(two == 1, ~np.isnan(two)), share(tim == 1, two == 1)]
        row += [share(right == 1, clear & ~np.isnan(right))]
        rows.append(row)
    return rows


class OwnIds:
    """The scene parser addressed by a model's own image ids, with the scene's quads (None: depth-map reference)."""

    def __init__(self, parser, ids, depth_ref=False):
        self.parser, self.ids, self.rgb_dir = parser, ids, parser.rgb_dir
        has_scene = (Path(parser.rgb_dir).resolve().parent / "scene.json").exists()
        self.quads = scene_quads(parser.rgb_dir) if has_scene and not depth_ref else None

    def quad_map(self, i):
        """Quad index hit by the ray through each pixel centre of image i (cached per true image)."""
        key = (str(self.rgb_dir), self.ids[i])
        if key not in _MAPS:
            _MAPS[key] = scene.ray_cast(cam_to_world(self.pose(i).matrix()), self.quads)[1]
        return _MAPS[key]

    def pose(self, i):
        return self.parser.pose(self.ids[i])

    def camera(self, i):
        return self.parser.camera(self.ids[i])

    def gt_depth(self, i):
        return self.parser.gt_depth(self.ids[i])


def analyze_run(run_dir, set_imids, parser, depth_ref=False):
    """Pose numbers and observations of one run; None without a model."""
    import pycolmap

    sparse = run_dir / "sparse" / "0"
    if not sparse.exists():
        return None
    rec = pycolmap.Reconstruction(sparse)
    cs = np.array([parser.pose(i).inverse().translation for i in set_imids])
    spacing = np.linalg.norm(np.diff(cs, axis=0), axis=1).mean()
    ids = {i: i for i in rec.images.keys()}
    if rec.num_points3D() == 0 and (run_dir / "colmap" / "0").exists():
        # the COLMAP arm: sparse/0 has the poses only, colmap/0 the points, with images numbered 1..N
        by_name = {im.name: i for i, im in rec.images.items()}
        rec = pycolmap.Reconstruction(run_dir / "colmap" / "0")
        ids = {i: by_name[im.name] for i, im in rec.images.items()}
    parser = OwnIds(parser, ids, depth_ref)
    reg = [i for i in sorted(rec.reg_image_ids()) if ids[i] in set_imids]
    if len(reg) < 3:
        return {"n_reg": len(reg)}
    s, cerr, rerr = pose_stats(rec, reg, parser, spacing)
    lms = landmarks(rec, parser)
    obs, counts = observations(rec, reg, parser, s, last_global_dumps(run_dir / "diag"), lms)
    angles = np.array([v[2] for v in lms.values()])
    tracks = np.array([len(p.track.elements) for p in rec.points3D.values()])
    return {"n_reg": len(reg), "scale": s, "cerr": cerr, "rerr": rerr, "obs": obs, "counts": counts,
            "n_landmarks": len(lms), "track_len": np.median(tracks) if len(tracks) else np.nan,
            "tri_median": np.median(angles) if len(angles) else np.nan,
            "tri_low": float((angles < TRI_LOW).mean()) if len(angles) else np.nan}


def aucs(run_dir, n_set):
    """AUC at AUC_AT from the run's stored per-pair errors, as scripts/table.py pools them; 0 for a failed run."""
    full = read_yaml(run_dir / "results" / "full_results.yaml")
    if full is None or not full.get("success", False):
        return [0.0] * len(AUC_AT), False
    errors = [e for row in full["full_results"]["max"].values() for e in row.values()]
    return [100 * a for a in cal_error_auc(errors, AUC_AT)], True


def landmark_counts(o):
    """Landmarks with a kept observation, and those whose kept observations are at least half edge keypoints."""
    pids, inv = np.unique(o["pid"], return_inverse=True)
    edge_share = np.bincount(inv, o["edge"]) / np.bincount(inv)
    return len(pids), int((edge_share >= 0.5).sum())


def common_rows(runs, a, b):
    """Rows of the common table: every run on the keypoints (true image, position in pixels) that configs a and b both
    keep at its scene, mode, set and repeat; subsets all and edge, with the run's landmark counts. The position, not
    the keypoint index, matches the COLMAP arm, whose model numbers its images apart."""
    def keys(o):
        return [(i, tuple(uv)) for i, uv in zip(o["true_imid"].tolist(), np.round(o["uv"], 2).tolist())]

    rows, missing = [], set()
    for (scene_name, mode, set_id, stem, r), (o, res, auc) in runs.items():
        pair = [runs.get((scene_name, mode, set_id, c, r)) for c in (a, b)]
        if None in pair:
            missing.add((scene_name, mode, set_id, r))
            continue
        common = set(keys(pair[0][0])) & set(keys(pair[1][0]))
        on = np.array([k in common for k in keys(o)], bool)
        run = list(landmark_counts(o)) + [f"{res['tri_median']:.3f}", f"{auc[AUC_AT.index(5)]:.2f}"]
        for subset, sel in (("all", on), ("edge", on & o["edge"])):
            e = o["err"][sel]
            stats = [f"{np.median(e):.4f}", share(e > LOG_THRESH)] if len(e) else ["", ""]
            rows.append([scene_name, mode, stem, r, set_id, subset, len(e)] + stats + run)
    return rows, sorted(missing)


def fmt_range(vals, digits=1):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return "-"
    m, lo, hi = np.mean(vals), min(vals), max(vals)
    return f"{m:.{digits}f}" + (f" [{lo:.{digits}f}-{hi:.{digits}f}]" if hi - lo > 10 ** -digits / 2 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenes", nargs="+")
    ap.add_argument("--depth-reference", action="store_true", help="z_ref from the true depth maps also where the "
                    "scene has a scene.json")
    ap.add_argument("--common", nargs=2, metavar="CONFIG", help="two config stems: <experiment>_common.csv on the "
                    "keypoints both keep")
    args = ap.parse_args()

    from mpsfm.data_proc.replica import ReplicaDataset, ReplicaParser

    exp = parse_experiment(REPO / "experiments" / f"{args.experiment}.sh")
    stems = [Path(c).stem for c in exp["CONFIGS"]]
    pose_header = ["scene", "mode", "config", "repeat", "set", "status", "registered"] + [f"auc@{t}" for t in AUC_AT]
    pose_header += ["centre_err_median_pct", "centre_err_max_pct", "rot_err_median_deg", "rot_err_max_deg", "scale"]
    pose_header += ["n_obs", "share_drop_reproj", "share_drop_surface", "n_landmarks", "track_len_median"]
    pose_header += ["tri_angle_median_deg", f"share_tri_below_{TRI_LOW:g}deg", "has_dumps"]
    pose_header += ["ref_vs_triangulated_median"]  # |log z_ref - log z of the track triangulated with true poses|
    geo_header = ["scene", "mode", "config", "repeat", "set", "subset", "n", "err_median", "err_mean", "err_q90"]
    geo_header += [f"share_err_gt_{LOG_THRESH}", "share_two_modes", "share_truth_in_modes", "share_selected_right"]
    pose, geo, bad, summary, kept = [], [], [], defaultdict(list), {}
    for scene in args.scenes or exp["SCENES"]:
        parser = ReplicaParser(scene)
        for mode in exp["MODES"]:
            testsets = read_yaml(ReplicaDataset.testsets / scene / f"{mode}.yaml") or {}
            for set_id, imids in testsets.items():
                for stem in stems:
                    for r in range(exp["REPEATS"]):
                        run_dir = ReplicaDataset.default_exp_dir / "reconstruction" / mode / scene / str(set_id)
                        run_dir = run_dir / f"{stem}_r{r}"
                        head = [scene, mode, stem, r, set_id]
                        auc, ok = aucs(run_dir, len(imids))
                        res = analyze_run(run_dir, set(imids), parser, args.depth_reference)
                        status = "missing" if res is None else "ok" if ok else "failed"
                        if status != "ok":
                            bad.append(head + [status])
                        row = head + [status, f"{0 if res is None else res['n_reg']}/{len(imids)}"]
                        row += [f"{a:.2f}" for a in auc]
                        summary[(mode, stem)].append({"auc": auc})
                        if res is None or "obs" not in res:
                            pose.append(row + [""] * (len(pose_header) - len(row)))
                            continue
                        c, o = res["counts"], res["obs"]
                        n = max(c["n_obs"], 1)
                        row += [f"{np.median(res['cerr']):.3f}", f"{res['cerr'].max():.3f}"]
                        row += [f"{np.median(res['rerr']):.4f}", f"{res['rerr'].max():.4f}", f"{res['scale']:.6f}"]
                        row += [c["n_obs"], f"{c['drop_reproj'] / n:.4f}", f"{c['drop_surface'] / n:.4f}"]
                        row += [res["n_landmarks"], f"{res['track_len']:g}", f"{res['tri_median']:.3f}"]
                        row += [f"{res['tri_low']:.4f}", int(not np.isnan(o["misread"]).all())]
                        row += [f"{np.median(o['ref_shift']):.4f}" if len(o["ref_shift"]) else ""]
                        pose.append(row)
                        rows = geometry_rows(head, o)
                        geo += rows
                        kept[(scene, mode, set_id, stem, r)] = (o, res, auc)
                        summary[(mode, stem)][-1].update(
                            cerr=np.median(res["cerr"]), rerr=np.median(res["rerr"]),
                            **{sub: float(rw[7]) * 100 if rw[7] != "" else None for sub, rw in zip(SUBSETS, rows)},
                        )
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / f"{args.experiment}_pose.csv", pose_header, pose)
    write_csv(args.out / f"{args.experiment}_geometry.csv", geo_header, geo)

    for mode in exp["MODES"]:
        print(f"\n{mode}: mean [min-max] over repeats and scenes; AUC@{'/'.join(map(str, AUC_AT))} | centre err % "
              f"spacing | rot err deg | median err % all / edge / not_edge / misread")
        for stem in stems:
            runs = summary[(mode, stem)]
            if not runs:
                continue
            auc = " / ".join(fmt_range([x["auc"][k] for x in runs]) for k in range(len(AUC_AT)))
            err = " / ".join(fmt_range([x.get(k) for x in runs], 2) for k in ("all", "edge", "not_edge", "misread"))
            print(f"  {stem:28s} {auc} | {fmt_range([x.get('cerr') for x in runs], 2)} | "
                  f"{fmt_range([x.get('rerr') for x in runs], 3)} | {err}")
    print(f"\nmissing or failed runs: {len(bad)}")
    for b in bad:
        print("  ", *b)
    if args.common:
        common_summary(args, exp, stems, kept)


def common_summary(args, exp, stems, kept):
    """Writes <experiment>_common.csv and prints its means over repeats and scenes per mode and config."""
    rows, missing = common_rows(kept, *args.common)
    header = ["scene", "mode", "config", "repeat", "set", "subset", "n", "err_median", f"share_err_gt_{LOG_THRESH}",
              "n_landmarks", "n_edge_landmarks", "tri_angle_median_deg", "auc@5"]
    write_csv(args.out / f"{args.experiment}_common.csv", header, rows)
    print(f"\ncommon keypoints of {' and '.join(args.common)}: mean over repeats and scenes; median triangulation "
          f"angle deg | AUC@5 | all: n, median err %, share > {100 * LOG_THRESH:g} % | edge: n, median err %, share")
    def line(sel):
        def mean(sub, col, k=1.0, digits=2):
            vals = [float(rw[col]) * k for rw in sel[sub] if rw[col] != ""]
            return f"{np.mean(vals):.{digits}f}" if vals else "-"

        return f"{mean('all', 11)} | {mean('all', 12)} | " + " | ".join(
            f"{mean(sub, 6, digits=0):>5s} {mean(sub, 7, 100)} {mean(sub, 8, 100)}" for sub in ("all", "edge"))

    for mode in exp["MODES"]:
        print(f"{mode}:")
        for stem in stems:
            sel = {sub: [rw for rw in rows if rw[1:3] == [mode, stem] and rw[5] == sub] for sub in ("all", "edge")}
            if not sel["all"]:
                continue
            print(f"  {stem:28s} {line(sel)}")
            groups = sorted({(rw[0], rw[4]) for rw in sel["all"]})
            for g in groups if len(groups) > 1 else []:  # per scene and set, when there are several
                part = {k: [rw for rw in v if (rw[0], rw[4]) == g] for k, v in sel.items()}
                print(f"    {f'{g[0]} set {g[1]}':26s} {line(part)}")
    if missing:
        print(f"no common set (a run of {' or '.join(args.common)} missing): " + ", ".join(map(str, missing)))


if __name__ == "__main__":
    main()
