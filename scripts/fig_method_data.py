"""Data bundle for the method figures: one real two-mode keypoint of an ETH3D max-mixture run with BA dumps.

Usage (inside the container, CPU):
    python scripts/fig_method_data.py --run <run dir> --out <bundle dir> [--key <imid>:<p2d> ...] [--top 8]
        [--compare <run dir of another arm on the same test set>]

Candidates: keypoints whose last global BA used a two-mode depth factor, with a 3D point of track length >= 3. For
each, the second view is the valid track image where the two candidate depths, back-projected along the source ray,
land farthest apart (valid: both candidates in front of the camera, both projections and the match inside the image,
separation within SEP_RANGE). Kept if the two factor sigmas are within SIGMA_RATIO of each other; ranked:
laser-supported keypoints whose active component is the second mode first, then log separation of the modes over the
sum of their sigmas. Writes candidates.json/png, one <imid>_<p2d>/ per selected candidate (record.json, arrays.npz)
and scene.json/npz for the first one. fig_method.py draws from these files.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image as PILImage

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from analyze_replica import LOG_THRESH, SURF_RADIUS, last_global_dumps  # noqa: E402

SIGMA_RATIO = 1.5  # max ratio of the two factor sigmas of a ranked candidate
SEP_RANGE = (20, 400)  # px between the two candidates' projections in the second view
CROP, THUMB, SCENE_THUMB = 160, 640, 480  # px: source crop, full images, scene thumbnails
SEC_CROP, SEC_MARGIN = (360, 270), 80  # px: minimum 4:3 second-view crop, margin around its points


def score(z, modes, sigmas, weights):
    """Max-mixture selection score per mode: whitened^2 + 2 log(sigma / w) (LogScaledMaxMixDepthErrorCostFunction)."""
    return ((np.log(z) - np.log(modes)) / sigmas) ** 2 + 2 * np.log(sigmas / weights)


def resized(img, long_side):
    s = long_side / max(img.shape[:2])
    return np.array(PILImage.fromarray(img).resize((round(img.shape[1] * s), round(img.shape[0] * s)))), s


def project(K, R, t, X):
    x = (X @ R.T + t) @ K.T
    return x[..., :2] / x[..., 2:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--key", nargs="+", help="<imid>:<p2d> ...; default the top candidates")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--compare", type=Path, help="run of another arm (no dumps needed): the same keypoint's landmark")
    args = ap.parse_args()
    mode, scene, set_id = args.run.parts[-4], args.run.parts[-3], int(args.run.parts[-2])
    stem = args.run.name.rsplit("_r", 1)[0]

    # mpsfm imports after numpy and matplotlib: pycolmap loaded first makes matplotlib's ft2font abort
    import h5py
    import pycolmap

    from mpsfm.data_proc.eth3d import ETH3DDataset, ETH3DParser
    from mpsfm.sfm.mapper import MpsfmMapper
    from mpsfm.sfm.scene.image.mixture import fit_mixture, fit_mixture_components
    from mpsfm.utils.tools import load_cfg
    from mpsfm.vars import gvars

    parser = ETH3DParser(scene)
    rec = pycolmap.Reconstruction(args.run / "sparse" / "0")
    dumps = last_global_dumps(args.run / "diag")
    reg = sorted(rec.reg_image_ids())
    ref_path = ETH3DDataset.default_cache_dir / scene / "refdepth.h5"
    refs = h5py.File(ref_path, "r") if ref_path.exists() else None
    cam = {}  # image id -> (K, 3x4 cam_from_world) of the saved model
    for i in reg:
        cam[i] = (rec.cameras[rec.images[i].camera_id].calibration_matrix(), rec.images[i].cam_from_world.matrix())

    def proj(i, X):
        return project(cam[i][0], cam[i][1][:, :3], cam[i][1][:, 3], X)

    def depth_in(i, X):
        return (X @ cam[i][1][:, :3].T + cam[i][1][:, 3])[..., 2]

    def inside(i, xy):
        c = rec.cameras[rec.images[i].camera_id]
        return bool(np.all((xy >= 0) & (xy < [c.width, c.height])))

    def ref_window(name, xy):
        """Valid laser depths within SURF_RADIUS of the containing pixel."""
        if refs is None or name not in refs:
            return np.zeros(0)
        g, (u, v) = refs[name], np.floor(xy).astype(int)
        cnt = g["count"][max(v - SURF_RADIUS, 0) : v + SURF_RADIUS + 1, max(u - SURF_RADIUS, 0) : u + SURF_RADIUS + 1]
        d = g["depth"][max(v - SURF_RADIUS, 0) : v + SURF_RADIUS + 1, max(u - SURF_RADIUS, 0) : u + SURF_RADIUS + 1]
        return d[cnt > 0]

    def model_to_metres(model, im):
        """Median laser / model depth over the image's keypoints that have a 3D point and a reference."""
        P = im.cam_from_world.matrix()
        r = [np.median(w) / (P[:, :3] @ model.points3D[p.point3D_id].xyz + P[:, 3])[2]
             for p in im.points2D if p.has_point3D() for w in [ref_window(im.name, np.array(p.xy))] if len(w)]
        return float(np.median(r)) if r else None

    def fit_sigmas(depth, p2d):
        """Fitted sigmas at one keypoint through the run's own fit, without and with the calibrated variance."""
        c, kps = depth.conf, depth.kps[p2d : p2d + 1]
        kps_scaled = kps * np.array([depth.camera.sx, depth.camera.sy])
        common = dict(radius=c.mixture_radius, wmin=c.mixture_wmin, sig_floor=c.mixture_sig_floor,
                      sep_min=c.mixture_sep_min, uniform_weights=c.mixture_uniform_weights)
        cont = getattr(depth, "continuity_mask", None)

        def run(unc):
            if c.mixture_method == "components" and cont is not None:
                return fit_mixture_components(depth.data_prior, unc, depth.valid, cont, kps_scaled,
                                              depth.data_prior_at_kps(kps), np.ones(1, bool),
                                              contour_dilation=c.mixture_contour_dilation, **common)[2][0]
            return fit_mixture(depth.data_prior, unc, depth.valid, kps_scaled, depth.data_prior_at_kps(kps),
                               np.ones(1, bool), em_iters=c.mixture_em_iters, **common)[2][0]

        return run(np.zeros_like(depth.uncertainty)), run(depth.uncertainty)

    crec = pycolmap.Reconstruction(args.compare / "sparse" / "0") if args.compare else None
    cprov = (yaml.safe_load(open(args.compare / "results" / "provenance.yaml")) or {}) if args.compare else {}

    def compare_at(name, p2d, second):
        """The same keypoint in the compare model: landmark depth in the source camera, track, projection."""
        if crec is None:
            return None, np.full(2, np.nan)
        by_name = {im.name: im for im in crec.images.values()}
        out = {"run": str(args.compare), "commit": cprov.get("mpsfm_commit"), "command": cprov.get("command"),
               "registered": name in by_name, "has_point": False}
        im = by_name.get(name)
        if im is None or not im.points2D[p2d].has_point3D():
            return out, np.full(2, np.nan)
        pid = im.points2D[p2d].point3D_id
        X, P = crec.points3D[pid].xyz, im.cam_from_world.matrix()
        z, to_m = float((P[:, :3] @ X + P[:, 3])[2]), model_to_metres(crec, im)
        out.update(has_point=True, point3D_id=int(pid), depth_model=z, model_to_metres=to_m,
                   depth_m=None if to_m is None else z * to_m,
                   track=[crec.images[el.image_id].name for el in crec.points3D[pid].track.elements])
        sec = by_name.get(second)
        if sec is None:
            return out, np.full(2, np.nan)
        Ps = sec.cam_from_world.matrix()
        return out, project(crec.cameras[sec.camera_id].calibration_matrix(), Ps[:, :3], Ps[:, 3], X)

    cands, units = [], {}
    for imid in reg:
        if imid not in dumps:
            continue
        d, im, (K, P) = dumps[imid], rec.images[imid], cam[imid]
        rows = [r for r, p in enumerate(d["p2Ds"].tolist()) if im.points2D[p].has_point3D()]
        pid_of = {r: im.points2D[int(d["p2Ds"][r])].point3D_id for r in rows}  # python ints for pycolmap
        z_cam = np.array([(P[:, :3] @ rec.points3D[pid_of[r]].xyz + P[:, 3])[2] for r in rows])
        v = float(np.median(z_cam / d["d3d_post"][rows]))  # dump units (at that BA) -> saved-model units
        ref = [(ref_window(im.name, d["kps"][r]), d["d3d_post"][r]) for r in rows]
        ratio = [np.median(w) / z for w, z in ref if len(w)]
        u = float(np.median(ratio)) if ratio else None  # dump units -> metres of the laser scan
        units[imid] = (v, u)
        if "modes" not in d:
            continue
        for r in rows:
            p2d, m, s, w = int(d["p2Ds"][r]), d["modes"][r], d["mode_sigmas"][r], d["mode_weights"][r]
            pid = pid_of[r]
            track = [(el.image_id, el.point2D_idx) for el in rec.points3D[pid].track.elements]
            others = [(j, k) for j, k in track if j != imid and j in cam]
            if abs(np.log(m[1] / m[0])) <= 1e-9 or not d["in_ba"][r] or len(track) < 3 or not others:
                continue
            xy = d["kps"][r]
            ray = np.linalg.solve(K, [xy[0], xy[1], 1.0])
            Xk = (ray[None] * (m[:, None] * v) - P[:, 3]) @ P[:, :3]  # both candidates in world coordinates
            sep = {}
            for j, k in others:
                pj = proj(j, Xk)
                s_j = float(np.linalg.norm(pj[0] - pj[1]))
                if ((depth_in(j, Xk) > 0).all() and inside(j, pj) and inside(j, np.array(rec.images[j].points2D[k].xy))
                        and SEP_RANGE[0] <= s_j <= SEP_RANGE[1]):
                    sep[j] = s_j
            if not sep:
                continue
            second = max(sep, key=sep.get)
            X = rec.points3D[pid].xyz
            reproj = [float(np.linalg.norm(proj(j, X) - rec.images[j].points2D[k].xy)) for j, k in track if j in cam]
            active = int(np.argmin(score(d["d3d_post"][r], m, s, w)))
            sigma_uni = np.sqrt(d["variances"][r]) / d["obs_depths"][r]
            win = ref_window(im.name, xy)
            if u is None or not len(win):
                support = "no reference"
            else:
                on = [k for k in (0, 1) if (np.abs(np.log(m[k] * u) - np.log(win)) < LOG_THRESH).any()]
                support = on[0] if len(on) == 1 else "none"
            cands.append({"imid": imid, "name": im.name, "p2d": p2d, "point3D_id": int(pid), "row": r,
                          "second_view": second, "separation_px": sep[second], "active": active, "support": support,
                          "track_length": len(track), "reproj_err_px": float(np.mean(reproj)),
                          "modes": m.tolist(), "sigmas": s.tolist(), "log_sep": float(abs(np.log(m[1] / m[0]))),
                          "unimodal_whitened": float(np.log(d["d3d_post"][r] / d["obs_depths"][r]) / sigma_uni),
                          "dump_to_model": v, "dump_to_metres": u})
    good = sorted([c for c in cands if max(c["sigmas"]) <= SIGMA_RATIO * min(c["sigmas"])],
                  key=lambda c: (not (c["support"] == 1 and c["active"] == 1), -c["log_sep"] / sum(c["sigmas"])))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "candidates.json").write_text(json.dumps(good, indent=1))
    print("imid:p2d second sep_px active support track reproj_px sigma1 sigma2 log_sep unimodal_whitened")
    for c in good[: args.top]:
        print(f"{c['imid']}:{c['p2d']} {c['second_view']} {c['separation_px']:.1f} d{c['active'] + 1} "
              f"{c['support'] if isinstance(c['support'], str) else 'd%d' % (c['support'] + 1)} "
              f"{c['track_length']} {c['reproj_err_px']:.2f} {c['sigmas'][0]:.3f} {c['sigmas'][1]:.3f} "
              f"{c['log_sep']:.3f} {c['unimodal_whitened']:.1f}")
    if args.key:
        chosen = []
        for key in args.key:
            hit = [c for c in cands if f"{c['imid']}:{c['p2d']}" == key]
            if not hit:
                sys.exit(f"{key} is not a candidate (two modes, in BA, track >= 3, a valid second view)")
            chosen += hit
    else:
        chosen = good[: args.top]
    if not chosen:
        sys.exit("no candidate")

    # mapper without mapping, as in fig_discontinuity.py: the prior and the mixture fit exactly as the run saw them
    with open(ETH3DDataset.testsets / scene / f"{mode}.yaml") as f:
        ref_imids = yaml.safe_load(f)[set_id]
    conf = load_cfg(gvars.SFM_CONFIG_DIR / f"thesis/{stem}.yaml", return_name=False)
    conf.verbose = 0
    conf.extract = []
    MpsfmMapper.freeze_conf = False
    mapper = MpsfmMapper(
        conf=conf,
        references=[parser.rec.images[i].name for i in ref_imids],
        cache_dir=ETH3DDataset.default_cache_dir / scene,
        sfm_outputs_dir=args.out / "sfm_tmp",
        scene_parser=parser,
        ref_imids=ref_imids,
    )
    images = mapper.mpsfm_rec.images
    prov = yaml.safe_load(open(args.run / "results" / "provenance.yaml")) or {}
    rgb = {}

    def image(i):
        if i not in rgb:
            rgb[i] = np.array(PILImage.open(parser.rgb_dir / rec.images[i].name).convert("RGB"))
        return rgb[i]

    sheet = []
    for c in chosen:
        imid, p2d, r, j = c["imid"], c["p2d"], c["row"], c["second_view"]
        d, depth = dumps[imid], images[imid].depth
        K, P = cam[imid]
        v, u = units[imid]
        xy = d["kps"][r]
        pid = c["point3D_id"]
        X = rec.points3D[pid].xyz
        track = [(el.image_id, el.point2D_idx) for el in rec.points3D[pid].track.elements]
        k_j = next(k for jj, k in track if jj == j)
        ray = np.linalg.solve(K, [xy[0], xy[1], 1.0])
        world = lambda depths: (ray[None] * np.asarray(depths)[:, None] - P[:, 3]) @ P[:, :3]  # noqa: E731
        m = d["modes"][r]
        p_cand = proj(j, world(m * v))
        p_final = proj(j, X[None])[0]
        p_match = np.array(rec.images[j].points2D[k_j].xy)
        ray_X = world(np.geomspace(0.3 * m.min() * v, 5.0 * m.max() * v, 400))
        epi = proj(j, ray_X[depth_in(j, ray_X) > 1e-6])  # source ray as a polyline, only in front of the second view
        # depth patch at the fit's sampling resolution (internal map), as _fit_mixture and viz_mixture read it
        sx, sy = depth.camera.sx, depth.camera.sy
        R_ = depth.conf.mixture_radius
        mu, mv = int(np.floor(xy[0] * sx)), int(np.floor(xy[1] * sy))
        hh, ww = depth.data_prior.shape
        r0, r1, c0, c1 = max(mv - R_, 0), min(mv + R_ + 1, hh), max(mu - R_, 0), min(mu + R_ + 1, ww)
        patch = depth.data_prior[r0:r1, c0:c1]
        pvalid = depth.valid[r0:r1, c0:c1] & (patch > 0)
        gy, gx = np.mgrid[r0:r1, c0:c1]
        disk = (gy - mv) ** 2 + (gx - mu) ** 2 <= R_**2
        src = image(imid)
        x0 = int(np.clip(np.floor(xy[0]) - CROP // 2, 0, src.shape[1] - CROP))
        y0 = int(np.clip(np.floor(xy[1]) - CROP // 2, 0, src.shape[0] - CROP))
        comp, p_compare = compare_at(rec.images[imid].name, p2d, rec.images[j].name)
        pts = np.vstack([p_cand, p_final, p_match] + [p_compare] * bool(np.isfinite(p_compare).all()))
        sec = image(j)
        lo, hi = pts.min(0) - SEC_MARGIN, pts.max(0) + SEC_MARGIN
        cw = min(max(SEC_CROP[0], hi[0] - lo[0], (hi[1] - lo[1]) * 4 / 3), sec.shape[1], sec.shape[0] * 4 / 3)
        cw, ch = int(cw), int(cw * 3 / 4)  # landscape 4:3
        sx0 = int(np.clip((lo[0] + hi[0] - cw) / 2, 0, sec.shape[1] - cw))
        sy0 = int(np.clip((lo[1] + hi[1] - ch) / 2, 0, sec.shape[0] - ch))
        sec_crop = sec[sy0 : sy0 + ch, sx0 : sx0 + cw]
        src_small, s_src = resized(src, THUMB)
        sec_small, s_sec = resized(sec, THUMB)
        fit = depth.mixture
        spread, total = fit_sigmas(depth, p2d)  # total should equal the run's fitted sigmas
        sigma_uni = float(np.sqrt(d["variances"][r]) / d["obs_depths"][r])
        cams3 = [imid, j] + [jj for jj, _ in track if jj not in (imid, j) and jj in cam][:1]
        factors = []
        for jj in cams3:
            dj = dumps.get(jj)
            kk = next(k for t_, k in track if t_ == jj)
            row = np.flatnonzero(dj["p2Ds"] == kk) if dj is not None else []
            depth_f = bool(len(row) and dj["in_ba"][row[0]])
            two = bool(depth_f and "modes" in dj and abs(np.log(np.divide(*dj["modes"][row[0]][::-1]))) > 1e-9)
            factors.append({"imid": jj, "name": rec.images[jj].name, "reprojection": True, "depth": depth_f,
                            "two_mode": two})
        record = {
            "scene": scene, "mode": mode, "set": set_id, "run": str(args.run), "config": stem,
            "commit": prov.get("mpsfm_commit"), "command": prov.get("command"),
            "source": {"imid": imid, "name": rec.images[imid].name, "p2d": p2d, "xy": xy.tolist()},
            "point3D_id": pid,
            "track": [{"imid": jj, "name": rec.images[jj].name, "p2d": kk, "xy": list(rec.images[jj].points2D[kk].xy)}
                      for jj, kk in track],
            "second_view": {"imid": j, "name": rec.images[j].name},
            "fitted": {**{k: fit[k][p2d].tolist() for k in ("modes", "weights", "sigmas")},  # prior units (metres)
                       "sigma_spread": spread.tolist(), "sigma_calibrated": np.sqrt(np.clip(total**2 - spread**2, 0, None)).tolist(),
                       "sigma_refit_error": float(np.abs(total - fit["sigmas"][p2d]).max())},
            "factor": {"modes": m.tolist(), "weights": d["mode_weights"][r].tolist(),
                       "sigmas": d["mode_sigmas"][r].tolist()},  # BA units, after the sigma override
            "read": float(d["obs_depths"][r]), "read_sigma": sigma_uni,
            "read_prior_units": float(depth.data_prior_at_kps(np.array([xy]))[0]),
            "depth_scale": float(d["depth_scale"]), "log_scale": float(np.log(d["depth_scale"])),
            "dump_to_model": v, "dump_to_metres": u,
            "prior_to_metres": None if u is None else float(d["depth_scale"]) * u,
            "final_depth": float(d["d3d_post"][r]), "active": c["active"],
            "unimodal_residual": float((np.log(d["d3d_post"][r]) - np.log(d["obs_depths"][r])) / sigma_uni),
            "reference": {"depths_m": ref_window(rec.images[imid].name, xy).tolist(), "supports": c["support"]},
            "separation_px": c["separation_px"], "reproj_err_px": c["reproj_err_px"], "factors": factors,
            "compare": comp,
        }
        bdir = args.out / f"{imid}_{p2d}"
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "record.json").write_text(json.dumps(record, indent=1, default=float))
        np.savez_compressed(
            bdir / "arrays.npz",
            patch=patch, patch_valid=pvalid, patch_disk=disk, patch_kp_cell=np.array([mv - r0, mu - c0]),
            patch_cell_px=np.array([1 / sx, 1 / sy]), patch_origin_cell=np.array([r0, c0]),
            samples=depth.data_prior[gy[disk & pvalid], gx[disk & pvalid]],
            src_crop=src[y0 : y0 + CROP, x0 : x0 + CROP], src_crop_origin=np.array([x0, y0]),
            src_small=src_small, src_scale=s_src, sec_small=sec_small, sec_scale=s_sec,
            sec_crop=sec_crop, sec_crop_origin=np.array([sx0, sy0]),
            p_cand=p_cand, p_final=p_final, p_match=p_match, p_compare=p_compare, epipolar=epi, kp=xy,
        )
        sheet.append((c, src[y0 : y0 + CROP, x0 : x0 + CROP], xy - [x0, y0],
                      sec_crop, np.vstack([p_cand, p_match]) - [sx0, sy0]))

    # scene: cameras, points, thumbnails, the source's predicted depth and the source-second matches
    first = chosen[0]
    imid, j = first["imid"], first["second_view"]
    track = [el.image_id for el in rec.points3D[first["point3D_id"]].track.elements]
    extra = [i for i in track if i not in (imid, j)] + [i for i in reg if i not in track]
    thumbs = [imid, j] + extra[:2]
    pids = list(rec.points3D)
    matches = [(rec.images[imid].points2D[k].xy, rec.images[j].points2D[k2].xy)
               for k, p in enumerate(rec.images[imid].points2D) if p.has_point3D()
               for jj, k2 in [(el.image_id, el.point2D_idx) for el in rec.points3D[p.point3D_id].track.elements]
               if jj == j]
    scene_npz = {
        "R": np.array([cam[i][1][:, :3] for i in reg]), "t": np.array([cam[i][1][:, 3] for i in reg]),
        "K": np.array([cam[i][0] for i in reg]), "ids": np.array(reg),
        "size": np.array([[rec.cameras[rec.images[i].camera_id].width, rec.cameras[rec.images[i].camera_id].height]
                          for i in reg]),
        "xyz": np.array([rec.points3D[p].xyz for p in pids]), "rgb": np.array([rec.points3D[p].color for p in pids]),
        "landmark": rec.points3D[first["point3D_id"]].xyz, "pred_depth": images[imid].depth.data_prior,
        "matches": np.array(matches).reshape(-1, 4),
    }
    for n, i in zip(("thumb_source", "thumb_second", "thumb_3", "thumb_4"), thumbs):
        scene_npz[n] = resized(image(i), SCENE_THUMB)[0]
    np.savez_compressed(args.out / "scene.npz", **scene_npz)
    (args.out / "scene.json").write_text(json.dumps({
        "scene": scene, "names": {int(i): rec.images[i].name for i in reg},
        "thumbs": dict(zip(("thumb_source", "thumb_second", "thumb_3", "thumb_4"), thumbs)),
        "source": imid, "second": j, "key": f"{imid}:{first['p2d']}"}, indent=1))

    fig, axes = plt.subplots(len(sheet), 2, figsize=(5, 2.5 * len(sheet)), squeeze=False)
    for row, (c, crop, kp, sc, pts) in zip(axes, sheet):
        row[0].imshow(crop)
        row[0].plot(*kp, "+", color="w", ms=10)
        row[0].set_title(f"{c['imid']}:{c['p2d']} {c['name']}", fontsize=8)
        row[1].imshow(sc)
        row[1].plot(*pts[0], "o", mfc="none", mec="#B5541F", ms=8, mew=1.5)
        row[1].plot(*pts[1], "D", mfc="none", mec="#22628A", ms=7, mew=1.5)
        row[1].plot(*pts[2], "x", color="k", ms=8, mew=1.5)
        sup = c["support"] if isinstance(c["support"], str) else f"d{c['support'] + 1}"
        row[1].set_title(f"view {c['second_view']}: {c['separation_px']:.0f} px, active d{c['active'] + 1}, "
                         f"laser {sup}", fontsize=8)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(args.out / "candidates.png", dpi=120)


if __name__ == "__main__":
    main()
