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
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # tiny matrices: threads only get in each other's way
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from analyze_eth3d import delta_stats, scene_images  # noqa: E402
from analyze_replica import LOG_THRESH, boundary_distance, match, observation_flags  # noqa: E402
from analyze_replica import reference, share, tri_angle, triangulate, write_csv  # noqa: E402
from table import parse_experiment  # noqa: E402

MIN_VIEWS, REPROJ_GATE, MIN_ANGLE = 3, 2.0, 2.0  # triangulated reference
NEAR_PX, TRANSFER_GATE = 3, 3.0  # sensor reference
MAPPER_CONFIG = "thesis/sensor_maxmix"
PAIRS = [("unimodal", "maxmix"), ("unimodal", "masked"), ("masked", "maxmix"), ("unimodal_robust", "maxmix_robust")]
PAIRS += [("unimodal_robust", "masked_robust"), ("unimodal_robust", "maxmix")]
PAIRS = [("sensor_" + a, "sensor_" + b) for a, b in PAIRS]
HOLES_CONFIG = "thesis/sensor_maxmix_holes"
HOLE_PAIRS = [("sensor_maxmix", "sensor_maxmix_holes"), ("sensor_maxmix_robust", "sensor_maxmix_holes_robust")]
HOLE_PAIRS += [("sensor_masked", "sensor_maxmix_holes")]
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


def run_tracks(run_dir, set_id, w2c, K, xy, tri):
    """Per observation of a saved model: key, z_cam (depth in the estimated camera), the track as ((imid, p2d), ...)
    and z_trk (nan unless the track passes the gates), or None without a model. xy: imid -> keypoint coordinates;
    tri: track -> track_depths, shared by the runs of a mode (the same tracks recur across arms and repeats)."""
    import pycolmap

    sparse = run_dir / "sparse" / "0"
    if not sparse.exists():
        return None
    rec = pycolmap.Reconstruction(sparse)
    est = {i: rec.images[i].cam_from_world.matrix() for i in rec.reg_image_ids() if i in w2c}
    if len(est) < 3:
        return None
    out = defaultdict(list)
    for pt in rec.points3D.values():
        els = tuple((el.image_id, el.point2D_idx) for el in pt.track.elements if el.image_id in w2c)
        if els not in tri:
            tri[els] = track_depths([xy[i][p] for i, p in els], [w2c[i] for i, _ in els], K)
        depths, X = tri[els], pt.xyz
        for n, (imid, p2d) in enumerate(els):
            z = (est[imid][:, :3] @ X + est[imid][:, 3])[2] if imid in est else -1.0
            if z <= 0:
                continue
            out["key"].append((set_id, imid, p2d))
            out["z_cam"].append(z)
            out["z_trk"].append(depths[n] if depths is not None else np.nan)
            out["track"].append(els)
    return {k: (v if k in ("key", "track") else np.array(v)) for k, v in out.items()} if out["key"] else None


def set_images(scene, exp, out, dataset, parser_cls, config):
    """imid -> mapper image, from one mapper per test set: only the pairs within a set are matched in the cache."""
    parser, images = None, {}
    for mode in exp["MODES"]:
        path = dataset.testsets / scene / f"{mode}.yaml"
        if not path.exists():
            continue
        with open(path) as f:
            testsets = yaml.safe_load(f)
        for set_id, imids in testsets.items():
            parser, ims = scene_images(scene, [mode], out, dataset, parser_cls, config, imids, f"{mode}_{set_id}")
            images.update({i: ims[i] for i in imids})
        print(f"{scene} {mode}: priors of {len(testsets)} sets loaded", flush=True)
    return parser, images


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
        kp[i] = {"read": depth.data_prior_at_kps(depth.kps), "valid": depth.valid_at_kps(depth.kps), "xy": depth.kps,
                 "flagged": depth.valid_at_kps(depth.kps) & (np.abs(lm[:, 1] - lm[:, 0]) > 1e-9),
                 "far": (edge[px[:, 1], px[:, 0]] > NEAR_PX) & (hole[px[:, 1], px[:, 0]] > NEAR_PX)}
    clean = {i: v["valid"] & ~v["flagged"] & v["far"] for i, v in kp.items()}
    runs, missing, depths = {}, 0, {}
    xy = {i: v["xy"] for i, v in kp.items()}
    for set_id in testsets:
        for stem in [Path(c).stem for c in exp["CONFIGS"]]:
            for r in range(exp["REPEATS"]):
                run_dir = dataset.default_exp_dir / "reconstruction" / mode / scene / str(set_id) / f"{stem}_r{r}"
                o = run_tracks(run_dir, set_id, w2c, K, xy, depths)
                if o is None:
                    missing += 1
                else:
                    runs[(stem, r, set_id)] = (o, run_dir)
        print(f"{scene} {mode}: set {set_id} read", flush=True)
    tri = reference([{"key": [k for k, z in zip(o["key"], o["z_trk"]) if np.isfinite(z)],
                      "z_trk": o["z_trk"][np.isfinite(o["z_trk"])]} for o, _ in runs.values()])
    sens, seen = defaultdict(list), {}  # seen: the same keypoint with the same track recurs across runs
    for o, _ in runs.values():
        for (s, i, p), els in zip(o["key"], o["track"]):
            if (i, p, els) not in seen:
                others = [(xy[j][q], w2c[j], kp[j]["read"][q]) for j, q in els if j != i and clean[j][q]]
                seen[(i, p, els)] = transfer(xy[i][p], w2c[i], K, others)
            sens[(s, i, p)] += seen[(i, p, els)]
    refs = {"triangulated": {k: v[0] for k, v in tri.items() if v[1]},
            "sensor": {k: float(np.median(v)) for k, v in sens.items() if v}}
    return runs, kp, refs, missing


def score(runs, ref):
    """run -> (keys with a reference, landmark errors) with one scale per run."""
    scored = {}
    for run, (o, _) in runs.items():
        idx = [j for j, k in enumerate(o["key"]) if k in ref]
        if idx:
            kk = [o["key"][j] for j in idx]
            scored[run] = (kk, run_errors(o["z_cam"][idx], np.array([ref[k] for k in kk])))
    return scored


def subset_errors(head, scored, stems, sub, names, ref_name, repeats):
    """Error rows per arm and subset; sub: key -> one bool per subset name."""
    rows = []
    for stem in stems:
        for si, s in enumerate(names):
            per_repeat = defaultdict(list)
            for (st, r, _), (kk, e) in scored.items():
                if st == stem:
                    per_repeat[r].append(e[np.array([k in sub and sub[k][si] for k in kk], bool)])
            per_repeat = {r: np.concatenate(v) for r, v in per_repeat.items()}
            rows += error_rows(head + [stem, s, ref_name], per_repeat, repeats)
    return rows


def subset_paired(head, scored, pairs, sub, names, ref_name):
    """Paired rows: the same key in the same repeat and set, second arm minus first."""
    rows = []
    for a, c in pairs:
        d = defaultdict(list)
        for (st, r, set_id), (ka, ea) in scored.items():
            if st != a or (c, r, set_id) not in scored:
                continue
            kc, ec = scored[(c, r, set_id)]
            ia, ic = match(ka, kc)
            for si, s in enumerate(names):
                m = np.array([ka[j] in sub and sub[ka[j]][si] for j in ia], bool)
                d[s].append((ec[ic] - ea[ia])[m])
        for s in names:
            if d[s]:
                x = np.concatenate(d[s])
                rows.append(head + [a, c, s, ref_name, len(x)] + delta_stats(x))
    return rows


DUMP_KEYS = ("p2Ds", "obs_depths", "d3d_post", "modes", "mode_sigmas", "mode_weights", "hole")
_dumps = {}


def last_dumps(run_dir):
    """imid -> the last global-BA dump of a run (analyze_replica.last_global_dumps), read once per run: newest files
    first, and an image's older dumps are not opened."""
    if run_dir not in _dumps:
        out = {}
        for f in sorted((run_dir / "diag").glob("*_ba_*.npz"), reverse=True):
            imid = int(f.stem.split("_ba_")[1])
            if imid in out:
                continue
            with np.load(f, allow_pickle=True) as d:
                if str(d["ba_mode"]) == "global":
                    out[imid] = {k: d[k] for k in DUMP_KEYS if k in d.files and d[k].shape != ()}
        _dumps[run_dir] = out
    return _dumps[run_dir]


def selected(runs, stem, kp, ref, holes=False):
    """Mode selection over the last global-BA dumps of one arm: per clear row (two modes, the reference within
    LOG_THRESH of one), whether the winner is the right mode and whether the read is wrong. Rows with a valid read,
    or with holes the rows the dump marks as hole rows; dump units to metres with one factor per image (median read
    / obs_depths over its rows with a valid read)."""
    right, wrong_read = [], []
    for (st, r, set_id), (o, run_dir) in runs.items():
        if st != stem:
            continue
        for imid, dump in last_dumps(run_dir).items():
            if "modes" not in dump or (holes and "hole" not in dump):
                continue
            p2ds = dump["p2Ds"].astype(int)
            keys_d = [(set_id, imid, int(p)) for p in p2ds]
            read_d = kp[imid]["read"][p2ds]
            ok = kp[imid]["valid"][p2ds] & (dump["obs_depths"] > 0)
            rows_ok = dump["hole"].astype(bool) if holes else ok
            has = np.array([k in ref for k in keys_d]) & rows_ok
            if not ok.any() or not has.any():
                continue
            c = np.median(read_d[ok] / dump["obs_depths"][ok])
            rows = {k: dump[k][has] for k in ("obs_depths", "d3d_post", "modes", "mode_sigmas", "mode_weights")}
            z = np.array([ref[k] for k, h in zip(keys_d, has) if h])
            f = selection(c, rows, z)
            clear = f["two_modes"] & f["truth_in_modes"]
            right.append(f["selected_right"][clear])
            wrong_read.append((np.abs(np.log(np.maximum(read_d[has], 1e-9)) - np.log(z)) > LOG_THRESH)[clear])
    return (np.concatenate(right), np.concatenate(wrong_read)) if right else (None, None)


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
        scored = score(runs, ref)
        errors += subset_errors([scene, mode], scored, stems, sub, SUBSETS, name, exp["REPEATS"])
        paired += subset_paired([scene, mode], scored, PAIRS, sub, SUBSETS, name)
        for stem in [s for s in stems if "maxmix" in s]:  # the max-mixture arms' mode selection
            right, wrong_read = selected(runs, stem, kp, ref)
            if right is not None:
                for split, m in (("all", np.ones(len(right), bool)), ("wrong_read", wrong_read),
                                 ("correct_read", ~wrong_read)):
                    sel.append([scene, mode, stem, name, split, int(m.sum()), share(right, m)])
    return labels, errors, paired, sel


def hole_candidates(images, imids):
    """(imid, p2d) -> fitted candidate depths (one or two) of every keypoint without a valid read that has some."""
    out = {}
    for i in imids:
        depth = images[i].depth
        if depth.hole_modes is None:
            continue
        for p in np.flatnonzero(depth.hole_modes):
            m = depth.mixture["modes"][p]
            out[(i, int(p))] = m if abs(np.log(m[1] / m[0])) > 1e-9 else m[:1]
    return out


def analyze_holes(scene, mode, exp, runs, kp, refs, holes):
    """Hole keypoints with candidates: whether a candidate lies on the reference, their landmark errors (one / two
    candidates) per arm, paired against the arms without hole factors, and the mode selection on two-candidate rows
    of the hole arms."""
    stems = list(dict.fromkeys(s for s, _, _ in runs))
    hits, errors, paired, sel = [], [], [], []
    keys = {k for o, _ in runs.values() for k in o["key"] if k[1:] in holes}
    names = ("all", "one", "two")
    for name in REFS:
        ref = refs[name]
        ks = sorted(k for k in keys if k in ref)
        sub = {k: (True, len(holes[k[1:]]) == 1, len(holes[k[1:]]) == 2) for k in ks}
        for n_cand in (1, 2):
            kn = [k for k in ks if len(holes[k[1:]]) == n_cand]
            hit = np.array([(np.abs(np.log(holes[k[1:]]) - np.log(ref[k])) < LOG_THRESH).any() for k in kn], bool)
            hits.append([scene, mode, name, n_cand, len(kn), share(hit)])
        scored = score(runs, ref)
        errors += subset_errors([scene, mode], scored, stems, sub, names, name, exp["REPEATS"])
        paired += subset_paired([scene, mode], scored, HOLE_PAIRS, sub, names, name)
        for stem in [s for s in stems if "holes" in s]:
            right, _ = selected(runs, stem, kp, ref, holes=True)
            if right is not None:
                sel.append([scene, mode, stem, name, "two_candidates", len(right), share(right)])
    return hits, errors, paired, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modes", nargs="+", help="only these modes; the tables then carry them in their file names")
    args = ap.parse_args()

    exp = parse_experiment(REPO / "experiments" / f"{args.experiment}.sh")
    suffix = ""
    if args.modes:
        exp["MODES"], suffix = args.modes, "_" + "_".join(args.modes)
    from mpsfm.data_proc.tum import TUMDataset, TUMParser

    args.out.mkdir(parents=True, exist_ok=True)
    tables = defaultdict(list)
    with_holes = HOLES_CONFIG in exp["CONFIGS"]
    headers = {
        "labels": ["scene", "mode", "reference", "n_valid_read"] + [f"n_{s}" for s in SUBSETS[1:]],
        "errors": ["scene", "mode", "arm", "subset", "reference", "n", "err_median", "err_p90"]
        + [f"err_median_r{r}" for r in range(exp["REPEATS"])],
        "paired": ["scene", "mode", "first", "second", "subset", "reference", "n", "share_improved", "delta_median",
                   "delta_mean"],
        "selection": ["scene", "mode", "arm", "reference", "read", "n", "share_selected_right"],
    }
    if with_holes:
        headers["hole_hits"] = ["scene", "mode", "reference", "n_candidates", "n", "share_candidate_on_reference"]
        headers["hole_errors"] = headers["errors"]
        headers["hole_paired"] = headers["paired"]
        headers["hole_selection"] = headers["selection"]
    for scene in exp["SCENES"]:
        # with the hole option on, the rows of keypoints with a valid read are the same, so one mapper serves both
        parser, images = set_images(scene, exp, args.out, TUMDataset, TUMParser,
                                    HOLES_CONFIG if with_holes else MAPPER_CONFIG)
        images_h = images
        for mode in exp["MODES"]:
            if not (TUMDataset.testsets / scene / f"{mode}.yaml").exists():
                continue
            runs, kp, refs, missing = collect(scene, mode, exp, TUMDataset, parser, images)
            print(f"{scene} {mode}: {len(runs)} runs, {missing} missing; references: "
                  + ", ".join(f"{n} {len(refs[n])}" for n in REFS), flush=True)
            for name, rows in zip(("labels", "errors", "paired", "selection"), analyze(scene, mode, exp, runs, kp,
                                                                                         refs)):
                tables[name] += rows
            if with_holes:
                imids = sorted({k[1] for o, _ in runs.values() for k in o["key"]})
                holes = hole_candidates(images_h, imids)
                for name, rows in zip(("hole_hits", "hole_errors", "hole_paired", "hole_selection"),
                                      analyze_holes(scene, mode, exp, runs, kp, refs, holes)):
                    tables[name] += rows
            for name, header in headers.items():  # after every mode, so a time limit does not lose the finished ones
                write_csv(args.out / f"{args.experiment}_tum_{name}{suffix}.csv", header, tables[name])
            print(f"{scene} {mode}: tables written", flush=True)
    for name, header in headers.items():
        print("\n" + " ".join(header))
        for row in tables[name]:
            if name != "errors" or row[3] in ("all", "flagged_wrong", "unflagged_correct"):
                print(" ".join(str(v) for v in row))


if __name__ == "__main__":
    main()
