"""Pose and geometry accuracy of every run of a box-scene experiment (scripts/make_box_scene.py).

Usage (inside the container): python scripts/analyze_synthetic.py <experiment> --out <dir> [--scenes boxes]

The camera centres lie on one line, so a similarity fitted to them leaves the rotation about that line free and the
depth of an aligned point in the true camera is wrong (scripts/analyze_replica.py). Here only the scale s of that fit
is used: z_est = s * depth of the landmark in its own estimated camera, against z_ref = depth in the true camera of
the track triangulated with the true poses. Everything but the read labels works from sparse/0 alone (COLMAP arm).
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

# scripts/ is on sys.path when run as a script
from analyze_replica import (
    LOG_THRESH, REPO, REPROJ_GATE, last_global_dumps, observation_flags, share, surface_ok, tri_angle, triangulate,
    umeyama, unit_factor, write_csv,
)
from prep_edge_share import edge_flags
from table import cal_error_auc, parse_experiment, read_yaml

AUC_AT = [1, 3, 5]  # deg; from the per-pair errors the pipeline stores (it writes AUC at 1, 5, 20 itself)
TRI_LOW = 2.0  # deg
SUBSETS = ["all", "edge", "not_edge", "misread", "read_ok"]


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
    """pid -> (point triangulated with the true poses, mean reprojection error, widest angle from the true centres)."""
    K = parser.camera(next(iter(rec.images.keys()))).calibration_matrix()
    w2c = {i: parser.pose(i).matrix() for i in rec.images.keys()}
    out = {}
    for pid, p3d in rec.points3D.items():
        ims = [el.image_id for el in p3d.track.elements]
        xy = [np.array(rec.images[el.image_id].points2D[el.point2D_idx].xy) - 0.5 for el in p3d.track.elements]
        X, reproj = triangulate(xy, [K @ w2c[i] for i in ims])  # hloc pixels (COLMAP xy - 0.5): the true camera's
        out[pid] = (X, reproj, tri_angle(X, [-w2c[i][:, :3].T @ w2c[i][:, 3] for i in ims]))
    return out


def observations(rec, reg, parser, s, dumps, lms):
    """Per observation (registered image, keypoint with a 3D point) that passes the gates: err, edge label, and the
    read flags (nan where the run has no dump row); also the number of observations and of gate drops."""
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
        z_ref = np.array([(w2c @ np.append(lms[pid][0], 1.0))[2] for _, pid in obs])
        reproj_ok = np.array([lms[pid][1] <= REPROJ_GATE for _, pid in obs]) & (z_ref > 0) & (z_est > 0)
        gt = parser.gt_depth(i)
        surf_ok = np.zeros(len(obs), bool)
        surf_ok[reproj_ok] = surface_ok(gt, np.floor(xy[reproj_ok]).astype(int), z_ref[reproj_ok])
        counts["n_obs"] += len(obs)
        counts["drop_reproj"] += int((~reproj_ok).sum())
        counts["drop_surface"] += int((reproj_ok & ~surf_ok).sum())
        keep = surf_ok
        flags = {k: np.full(len(obs), np.nan) for k in ("misread", "two_modes", "truth_in_modes", "selected_right")}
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
                for k in flags:
                    if k in f:
                        flags[k][np.flatnonzero(hit)] = f[k]
        cols["err"].append(np.abs(np.log(z_est[keep]) - np.log(z_ref[keep])))
        cols["edge"].append(edge_flags(xy[keep] - 0.5, gt)[0])
        for k, v in flags.items():
            cols[k].append(v[keep])
    out = {k: np.concatenate(v) for k, v in cols.items()}
    return out, counts


def geometry_rows(head, o):
    rows = []
    m = o["misread"]
    sel = {"all": np.ones(len(o["err"]), bool), "edge": o["edge"], "not_edge": ~o["edge"], "misread": m == 1,
           "read_ok": m == 0}
    for name in SUBSETS:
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
    """The scene parser addressed by a model's own image ids."""

    def __init__(self, parser, ids):
        self.parser, self.ids = parser, ids

    def pose(self, i):
        return self.parser.pose(self.ids[i])

    def camera(self, i):
        return self.parser.camera(self.ids[i])

    def gt_depth(self, i):
        return self.parser.gt_depth(self.ids[i])


def analyze_run(run_dir, set_imids, parser):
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
    parser = OwnIds(parser, ids)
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
    args = ap.parse_args()

    from mpsfm.data_proc.replica import ReplicaDataset, ReplicaParser

    exp = parse_experiment(REPO / "experiments" / f"{args.experiment}.sh")
    stems = [Path(c).stem for c in exp["CONFIGS"]]
    pose_header = ["scene", "mode", "config", "repeat", "set", "status", "registered"] + [f"auc@{t}" for t in AUC_AT]
    pose_header += ["centre_err_median_pct", "centre_err_max_pct", "rot_err_median_deg", "rot_err_max_deg", "scale"]
    pose_header += ["n_obs", "share_drop_reproj", "share_drop_surface", "n_landmarks", "track_len_median"]
    pose_header += ["tri_angle_median_deg", f"share_tri_below_{TRI_LOW:g}deg", "has_dumps"]
    geo_header = ["scene", "mode", "config", "repeat", "set", "subset", "n", "err_median", "err_mean", "err_q90"]
    geo_header += [f"share_err_gt_{LOG_THRESH}", "share_two_modes", "share_truth_in_modes", "share_selected_right"]
    pose, geo, bad, summary = [], [], [], defaultdict(list)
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
                        res = analyze_run(run_dir, set(imids), parser)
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
                        pose.append(row)
                        rows = geometry_rows(head, o)
                        geo += rows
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


if __name__ == "__main__":
    main()
