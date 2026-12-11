"""Per-keypoint depth analysis of a TUM RGB-D experiment with the sensor depth as the prior.

Usage (inside the container, CPU): python scripts/analyze_tum.py <experiment> --out <dir>

Per (scene, mode), from one mapper without mapping (config thesis/sensor_maxmix): the sensor read at every keypoint
in metres, whether it is valid, and whether the mixture fit gives it a real second mode (flagged). Two references
per keypoint, each used on its own:
- triangulated: the track of every run triangulated with the true poses (at least MIN_VIEWS views, mean reprojection
  error at most REPROJ_GATE px, widest angle at least MIN_ANGLE degrees), median over runs, kept if all runs agree
  within LOG_THRESH (analyze_replica.reference);
- sensor: the clean sensor reads of the track's other views (valid, unflagged, more than NEAR_PX from a depth edge and
  from a missing pixel of the native sensor map) moved into this camera with the true poses, kept where they
  reproject within TRANSFER_GATE px of the keypoint, median over views and runs.
A read is wrong when |log(read / reference)| > LOG_THRESH (no scale: both are metric). Landmark error per run: the
point's depth in its estimated camera times one scale per run (median reference / depth over the run's keypoints with
a reference) against the reference. Mode selection of the max-mixture arms from the last global-BA dumps.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from analyze_eth3d import delta_stats, scene_images  # noqa: E402
from analyze_replica import LOG_THRESH, boundary_distance, last_global_dumps, match, observation_flags  # noqa: E402
from analyze_replica import reference, share, tri_angle, triangulate, write_csv  # noqa: E402
from table import parse_experiment  # noqa: E402

MIN_VIEWS, REPROJ_GATE, MIN_ANGLE = 3, 2.0, 2.0  # triangulated reference
NEAR_PX, TRANSFER_GATE = 3, 3.0  # sensor reference
MAPPER_CONFIG = "thesis/sensor_maxmix"
PAIRS = [("unimodal", "maxmix"), ("unimodal", "masked"), ("masked", "maxmix"), ("unimodal_robust", "maxmix_robust")]
PAIRS += [("unimodal_robust", "masked_robust"), ("unimodal_robust", "maxmix")]
PAIRS = [("sensor_" + a, "sensor_" + b) for a, b in PAIRS]
REFS = ("triangulated", "sensor")
SUBSETS = ("all", "flagged_wrong", "flagged_correct", "unflagged_wrong", "unflagged_correct")


# --- numeric core: pure functions of arrays ---


def track_depths(xy, w2c, K):
    """Depth of a track's point in each of its cameras, triangulated with the true poses; None unless the track has
    MIN_VIEWS views, a mean reprojection error within REPROJ_GATE px and a widest angle of MIN_ANGLE degrees."""
    if len(xy) < MIN_VIEWS:
        return None
    X, reproj = triangulate(xy, [K @ P for P in w2c])
    if reproj > REPROJ_GATE or tri_angle(X, [-P[:, :3].T @ P[:, 3] for P in w2c]) < MIN_ANGLE:
        return None
    return np.array([(P[:, :3] @ X + P[:, 3])[2] for P in w2c])


def transfer(xy, w2c, K, others):
    """Depths in this camera of the points other views' reads give, where they reproject within TRANSFER_GATE px of
    xy; others: (xy, w2c, read in metres) of clean views."""
    out = []
    Kinv = np.linalg.inv(K)
    for xy_o, P_o, d in others:
        X = P_o[:, :3].T @ (d * (Kinv @ [xy_o[0], xy_o[1], 1.0]) - P_o[:, 3])
        c = w2c[:, :3] @ X + w2c[:, 3]
        if c[2] > 0 and np.hypot(*((K @ c)[:2] / c[2] - xy)) <= TRANSFER_GATE:
            out.append(c[2])
    return out


def read_labels(read, flagged, ref):
    """Subset masks over keypoints with a valid read and a reference: wrong read = |log(read / ref)| > LOG_THRESH."""
    wrong = np.abs(np.log(read) - np.log(ref)) > LOG_THRESH
    return {"all": np.ones(len(read), bool), "flagged_wrong": flagged & wrong, "flagged_correct": flagged & ~wrong,
            "unflagged_wrong": ~flagged & wrong, "unflagged_correct": ~flagged & ~wrong}


def run_errors(z_cam, ref):
    """|log z_est - log ref| with z_est = z_cam times one scale (median ref / z_cam)."""
    return np.abs(np.log(np.median(ref / z_cam) * z_cam) - np.log(ref))


def error_rows(head, per_repeat, repeats):
    """n, median and p90 pooled over sets and repeats, then the median of each repeat; per_repeat: r -> errors."""
    e = np.concatenate([per_repeat[r] for r in per_repeat]) if per_repeat else np.zeros(0)
    row = head + [len(e)] + ([f"{np.median(e):.4f}", f"{np.quantile(e, 0.9):.4f}"] if len(e) else ["", ""])
    return [row + [f"{np.median(per_repeat[r]):.4f}" if len(per_repeat.get(r, [])) else "" for r in range(repeats)]]


def selection(c, dump, ref):
    """observation_flags of the dumped rows with a reference: the factor's winner against the mode nearer the
    reference, modes converted to metres with c; ref: the rows' reference depths in metres."""
    return observation_flags(c, dump["obs_depths"], ref, dump["d3d_post"], dump["modes"], dump["mode_sigmas"],
                             dump["mode_weights"])


# --- reading runs ---


def run_tracks(run_dir, set_id, w2c, K):
    """Per observation of a saved model: key, z_cam (depth in the estimated camera), the track as (imid, p2d, xy)
    and z_trk (nan unless the track passes the gates), or None without a model."""
    import pycolmap

    sparse = run_dir / "sparse" / "0"
    if not sparse.exists():
        return None
    rec = pycolmap.Reconstruction(sparse)
    reg = [i for i in rec.reg_image_ids() if i in w2c]
    if len(reg) < 3:
        return None
    depths, out = {}, defaultdict(list)
    for imid in reg:
        est = rec.images[imid].cam_from_world.matrix()
        for p2d, pt in enumerate(rec.images[imid].points2D):
            if not pt.has_point3D():
                continue
            pid = pt.point3D_id
            track = [(el.image_id, el.point2D_idx, np.array(rec.images[el.image_id].points2D[el.point2D_idx].xy))
                     for el in rec.points3D[pid].track.elements if el.image_id in w2c]
            if pid not in depths:
                depths[pid] = track_depths([t[2] for t in track], [w2c[t[0]] for t in track], K)
            z = (est[:, :3] @ rec.points3D[pid].xyz + est[:, 3])[2]
            if z <= 0:
                continue
            zt = depths[pid][[t[0] for t in track].index(imid)] if depths[pid] is not None else np.nan
            out["key"].append((set_id, imid, p2d))
            out["z_cam"].append(z)
            out["z_trk"].append(zt)
            out["track"].append(track)
    return {k: (v if k in ("key", "track") else np.array(v)) for k, v in out.items()} if out["key"] else None


def collect(scene, mode, exp, dataset, parser, images):
    """Runs, mapper reads and both references of one (scene, mode)."""
    with open(dataset.testsets / scene / f"{mode}.yaml") as f:
        testsets = yaml.safe_load(f)
    imids = sorted({i for ims in testsets.values() for i in ims})
    w2c = {i: parser.pose(i).matrix() for i in imids}
    K = parser.camera(imids[0]).calibration_matrix()
    # mapper reads, validity and flags per keypoint; distances to a depth edge and a missing pixel of the native map
    kp = {}
    for i in imids:
        depth = images[i].depth
        lm = np.log(np.maximum(depth.mixture["modes"], 1e-9))
        sensor = parser.sensor_depth(i)
        edge = boundary_distance(sensor)
        hole = cv2.distanceTransform((sensor > 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        px = np.floor(depth.kps).astype(int).clip(0, [sensor.shape[1] - 1, sensor.shape[0] - 1])
        kp[i] = {"read": depth.data_prior_at_kps(depth.kps), "valid": depth.valid_at_kps(depth.kps),
                 "flagged": np.abs(lm[:, 1] - lm[:, 0]) > 1e-9,
                 "far": (edge[px[:, 1], px[:, 0]] > NEAR_PX) & (hole[px[:, 1], px[:, 0]] > NEAR_PX)}
    clean = {i: v["valid"] & ~v["flagged"] & v["far"] for i, v in kp.items()}
    runs, missing = {}, 0
    for set_id in testsets:
        for stem in [Path(c).stem for c in exp["CONFIGS"]]:
            for r in range(exp["REPEATS"]):
                run_dir = dataset.default_exp_dir / "reconstruction" / mode / scene / str(set_id) / f"{stem}_r{r}"
                o = run_tracks(run_dir, set_id, w2c, K)
                if o is None:
                    missing += 1
                else:
                    runs[(stem, r, set_id)] = (o, run_dir)
    tri = reference([{"key": [k for k, z in zip(o["key"], o["z_trk"]) if np.isfinite(z)],
                      "z_trk": o["z_trk"][np.isfinite(o["z_trk"])]} for o, _ in runs.values()])
    sens = defaultdict(list)
    for o, _ in runs.values():
        for (s, i, p), track in zip(o["key"], o["track"]):
            others = [(xy, w2c[j], kp[j]["read"][q]) for j, q, xy in track if j != i and clean[j][q]]
            sens[(s, i, p)] += transfer(next(xy for j, _, xy in track if j == i), w2c[i], K, others)
    refs = {"triangulated": {k: v[0] for k, v in tri.items() if v[1]},
            "sensor": {k: float(np.median(v)) for k, v in sens.items() if v}}
    return runs, kp, refs, missing


def analyze(scene, mode, exp, runs, kp, refs):
    """Rows of the label, error, paired and selection tables of one (scene, mode)."""
    stems = list(dict.fromkeys(s for s, _, _ in runs))
    labels, errors, paired, sel = [], [], [], []
    for name in REFS:
        ref = refs[name]
        keys = sorted(k for k in ref if kp[k[1]]["valid"][k[2]])
        read = np.array([kp[k[1]]["read"][k[2]] for k in keys])
        flag = np.array([kp[k[1]]["flagged"][k[2]] for k in keys], bool)
        sub = dict(zip(keys, zip(*read_labels(read, flag, np.array([ref[k] for k in keys])).values())))
        labels.append([scene, mode, name] + [int(sum(v[i] for v in sub.values())) for i in range(len(SUBSETS))])
        scored = {}
        for (stem, r, set_id), (o, run_dir) in runs.items():
            idx = [j for j, k in enumerate(o["key"]) if k in ref]
            if idx:
                kk = [o["key"][j] for j in idx]
                scored[(stem, r, set_id)] = (kk, run_errors(o["z_cam"][idx], np.array([ref[k] for k in kk])))
        for stem in stems:
            for si, s in enumerate(SUBSETS):
                per_repeat = defaultdict(list)
                for (st, r, _), (kk, e) in scored.items():
                    if st == stem:
                        m = np.array([k in sub and sub[k][si] for k in kk], bool)
                        per_repeat[r].append(e[m])
                per_repeat = {r: np.concatenate(v) for r, v in per_repeat.items()}
                errors += error_rows([scene, mode, stem, s, name], per_repeat, exp["REPEATS"])
        for a, c in PAIRS:
            d = defaultdict(list)
            for (st, r, set_id), (ka, ea) in scored.items():
                if st != a or (c, r, set_id) not in scored:
                    continue
                kc, ec = scored[(c, r, set_id)]
                ia, ic = match(ka, kc)
                for si, s in enumerate(SUBSETS):
                    m = np.array([ka[j] in sub and sub[ka[j]][si] for j in ia], bool)
                    d[s].append((ec[ic] - ea[ia])[m])
            for s in SUBSETS:
                if d[s]:
                    x = np.concatenate(d[s])
                    paired.append([scene, mode, a, c, s, name, len(x)] + delta_stats(x))
        # mode selection of the max-mixture arms: dump units to metres with one factor per image
        for stem in [s for s in stems if "maxmix" in s]:
            right, wrong_read = [], []
            for (st, r, set_id), (o, run_dir) in runs.items():
                if st != stem:
                    continue
                for imid, dump in last_global_dumps(run_dir / "diag").items():
                    keys_d = [(set_id, imid, int(p)) for p in dump["p2Ds"]]
                    read_d = kp[imid]["read"][dump["p2Ds"].astype(int)]
                    ok = kp[imid]["valid"][dump["p2Ds"].astype(int)] & (dump["obs_depths"] > 0)
                    has = np.array([k in ref for k in keys_d]) & ok
                    if "modes" not in dump or not has.any():
                        continue
                    c = np.median(read_d[ok] / dump["obs_depths"][ok])
                    rows = {k: v[has] for k, v in dump.items() if k in ("obs_depths", "d3d_post", "modes",
                                                                         "mode_sigmas", "mode_weights")}
                    f = selection(c, rows, np.array([ref[k] for k, h in zip(keys_d, has) if h]))
                    clear = f["two_modes"] & f["truth_in_modes"]
                    right.append(f["selected_right"][clear])
                    wrong_read.append((np.abs(np.log(read_d[has]) - np.log([ref[k] for k, h in zip(keys_d, has)
                                                                            if h])) > LOG_THRESH)[clear])
            if right:
                right, wrong_read = np.concatenate(right), np.concatenate(wrong_read)
                for split, m in (("all", np.ones(len(right), bool)), ("wrong_read", wrong_read),
                                 ("correct_read", ~wrong_read)):
                    sel.append([scene, mode, stem, name, split, int(m.sum()), share(right, m)])
    return labels, errors, paired, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    exp = parse_experiment(REPO / "experiments" / f"{args.experiment}.sh")
    from mpsfm.data_proc.tum import TUMDataset, TUMParser

    args.out.mkdir(parents=True, exist_ok=True)
    tables = defaultdict(list)
    for scene in exp["SCENES"]:
        parser, images = scene_images(scene, exp["MODES"], args.out, TUMDataset, TUMParser, MAPPER_CONFIG)
        for mode in exp["MODES"]:
            if not (TUMDataset.testsets / scene / f"{mode}.yaml").exists():
                continue
            runs, kp, refs, missing = collect(scene, mode, exp, TUMDataset, parser, images)
            print(f"{scene} {mode}: {len(runs)} runs, {missing} missing; references: "
                  + ", ".join(f"{n} {len(refs[n])}" for n in REFS))
            for name, rows in zip(("labels", "errors", "paired", "selection"), analyze(scene, mode, exp, runs, kp,
                                                                                         refs)):
                tables[name] += rows
    headers = {
        "labels": ["scene", "mode", "reference", "n_valid_read"] + [f"n_{s}" for s in SUBSETS[1:]],
        "errors": ["scene", "mode", "arm", "subset", "reference", "n", "err_median", "err_p90"]
        + [f"err_median_r{r}" for r in range(exp["REPEATS"])],
        "paired": ["scene", "mode", "first", "second", "subset", "reference", "n", "share_improved", "delta_median",
                   "delta_mean"],
        "selection": ["scene", "mode", "arm", "reference", "read", "n", "share_selected_right"],
    }
    for name, header in headers.items():
        write_csv(args.out / f"{args.experiment}_tum_{name}.csv", header, tables[name])
        print("\n" + " ".join(header))
        for row in tables[name]:
            if name != "errors" or row[3] in ("all", "flagged_wrong", "unflagged_correct"):
                print(" ".join(str(v) for v in row))


if __name__ == "__main__":
    main()
