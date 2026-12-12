"""Test sets of six neighbouring frames at about 1 deg of parallax on Replica, and a report on them before any run.

Usage (Mac or container; frames s .. s + 5 k of each start must be in the raw root):
    python scripts/prep_neighbour_sets_replica.py --root <raw Replica root> --work <dir> --out <dir>
        [--scenes room0 office3] [--starts 200 600 1000 1400 1800] [--angles 0.8 1.5] [--max-stride 4]

For each start s the set is frames s, s + k, ..., s + 5k with k the smallest stride whose reference landmarks have a
median triangulation angle in --angles; when no stride lands inside, the stride closest to the range, flagged.
Reference landmarks: tracks of the pipeline front end's matches (SuperPoint + LightGlue through the extraction code
and configs, exhaustive pairs inside the set), triangulated with the true poses and kept within REPROJ_GATE; angle =
widest over the track's views. Writes local/testsets/replica/<scene>/neighbours.yaml ({set: image ids = frame + 1})
and <out>/neighbours_report.csv. The pose convention and depth scale are checked as mpsfm/data_proc/prepare/replica.py
checks them.
"""

import argparse
import importlib.util
import sys
from functools import partial
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from analyze_replica import REPROJ_GATE, tri_angle, triangulate, write_csv  # noqa: E402
from mpsfm.extraction.base import load_cfg  # noqa: E402
from mpsfm.extraction.imagewise import features as feat_pkg  # noqa: E402
from mpsfm.extraction.imagewise.features import base as extract_features  # noqa: E402
from mpsfm.extraction.pairwise import match_sparse  # noqa: E402
from prep_edge_share import build_tracks, edge_flags, read_inputs  # noqa: E402

N_FRAMES = 6
FEATURES, MATCHER = "superpoint", "superpoint+lightglue"  # the thesis configs' front end
spec = importlib.util.spec_from_file_location("prep_replica", REPO / "mpsfm/data_proc/prepare/replica.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def name(f):
    return f"frame{f:06d}.jpg"


def set_report(frames, work, rgb_dir, w2c, K, depth_scale, models):
    """Median angle of the reference landmarks of one candidate set, with the counts of the report."""
    names = [name(f) for f in frames]
    fconf = load_cfg(feat_pkg.CONFIG_DIR / f"{FEATURES}.yaml")
    mconf = load_cfg(REPO / f"mpsfm/extraction/pairwise/models/configs/{MATCHER}.yaml")
    feats, models["features"] = extract_features.main(fconf, SimpleNamespace(rgb_dir=rgb_dir), work, image_list=names,
                                                      model=models.get("features"))
    pairs = work / "pairs.txt"
    pairs.write_text("".join(f"{a} {b}\n" for a, b in combinations(names, 2)))
    matches = work / "matches.h5"
    _, model = match_sparse.main(mconf, pairs, feats, matches=matches, model=models.get("matches"))
    models["matches"] = model or models.get("matches")
    kps, pairs = read_inputs(feats, matches, names)
    tracks, _ = build_tracks([len(k) for k in kps], pairs)
    P = [K @ w2c[f] for f in frames]
    centres = [-w2c[f][:, :3].T @ w2c[f][:, 3] for f in frames]
    angles = []
    for t in tracks:
        X, reproj = triangulate([kps[i][k] for i, k in t], [P[i] for i, _ in t])  # hloc pixels: integer = centre
        if reproj <= REPROJ_GATE:
            angles.append(tri_angle(X, [centres[i] for i, _ in t]))
    depths = [prep.load_depth(rgb_dir / f"depth{f:06d}.png", depth_scale) for f in frames]
    edge = np.concatenate([edge_flags(k, d)[0] for k, d in zip(kps, depths)])
    n_matches = [int((m0 >= 0).sum()) for _, _, m0, _ in pairs.values()]
    return {"median_angle_deg": float(np.median(angles)) if angles else np.nan, "n_landmarks": len(angles),
            "kps_per_image": np.mean([len(k) for k in kps]), "matches_per_pair": np.mean(n_matches),
            "share_edge_kps": float(edge.mean())}


def choose(start, lo, hi, max_stride, available, report_of):
    """(stride, report, flag): the smallest stride with its median angle in [lo, hi], else the one closest to it."""
    tried = {}
    for k in range(1, max_stride + 1):
        frames = [start + i * k for i in range(N_FRAMES)]
        if not all(f in available for f in frames):
            break
        tried[k] = report_of(frames)
        a = tried[k]["median_angle_deg"]
        if lo <= a <= hi:
            return k, tried[k], ""
        if a > hi:
            break
    if not tried:
        return None, None, "frames missing"
    dist = {k: max(lo - r["median_angle_deg"], r["median_angle_deg"] - hi) for k, r in tried.items()}
    k = min(dist, key=dist.get)
    missing = len(tried) < max_stride and tried[max(tried)]["median_angle_deg"] < lo
    return k, tried[k], "outside the range" + (" (frames for a larger stride missing)" if missing else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="raw Replica root: <scene>/results, <scene>/traj.txt")
    ap.add_argument("--work", type=Path, required=True, help="features and matches")
    ap.add_argument("--out", type=Path, required=True, help="report csv")
    ap.add_argument("--scenes", nargs="+", default=["room0", "office3"])
    ap.add_argument("--starts", nargs="+", type=int, default=[200, 600, 1000, 1400, 1800])
    ap.add_argument("--angles", nargs=2, type=float, default=[0.8, 1.5])
    ap.add_argument("--max-stride", type=int, default=4)
    args = ap.parse_args()

    rows, models = [], {}
    for scene in args.scenes:
        scene_dir = args.root / scene
        cam, _ = prep.find_cam_params(SimpleNamespace(cam_params=None), args.root, scene_dir)
        K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]])
        traj = np.loadtxt(scene_dir / "traj.txt").reshape(-1, 4, 4)
        available = {int(p.stem[5:]) for p in (scene_dir / "results").glob("frame*.jpg")}
        available &= {int(p.stem[5:]) for p in (scene_dir / "results").glob("depth*.png")}
        check = [args.starts[0] + 2 * i for i in range(N_FRAMES)]  # stride 2 gives the vote some parallax
        convention, _, mult = prep.verify_convention(K, traj, scene_dir, check, cam["scale"])
        print(f"{scene}: traj is {convention}, depth scale argmin {mult:.3f}x")
        w2c = (np.linalg.inv(traj) if convention == "c2w" else traj)[:, :3]
        sets = {}
        for set_id, s in enumerate(args.starts):
            work = args.work / scene
            work.mkdir(parents=True, exist_ok=True)
            report_of = partial(set_report, work=work, rgb_dir=scene_dir / "results", w2c=w2c, K=K,
                                depth_scale=cam["scale"], models=models)
            k, rep, flag = choose(s, *args.angles, args.max_stride, available, report_of)
            if k is None:
                print(f"  start {s}: frames missing")
                rows.append([scene, set_id, s, "", "", "", "", "", "", "", flag])
                continue
            frames = [s + i * k for i in range(N_FRAMES)]
            sets[set_id] = [f + 1 for f in frames]
            rows.append([scene, set_id, s, k, " ".join(map(str, sets[set_id])), f"{rep['median_angle_deg']:.3f}",
                         f"{rep['kps_per_image']:.0f}", f"{rep['matches_per_pair']:.0f}", rep["n_landmarks"],
                         f"{rep['share_edge_kps']:.4f}", flag])
            print(f"  set {set_id}: frames {frames[0]}:{k}:{frames[-1]}, median angle {rep['median_angle_deg']:.2f} "
                  f"deg, {rep['kps_per_image']:.0f} keypoints per image, {rep['matches_per_pair']:.0f} matches per "
                  f"pair, {rep['n_landmarks']} reference landmarks, {100 * rep['share_edge_kps']:.1f} % keypoints "
                  f"at a depth edge {flag}")
        out = REPO / "local/testsets/replica" / scene / "neighbours.yaml"
        with open(out, "w") as f:
            yaml.safe_dump(sets, f, default_flow_style=None)
        print(f"  wrote {out}")
    args.out.mkdir(parents=True, exist_ok=True)
    header = ["scene", "set", "start", "stride", "image_ids", "median_angle_deg", "kps_per_image", "matches_per_pair",
              "n_landmarks", "share_edge_kps", "flag"]
    write_csv(args.out / "neighbours_report.csv", header, rows)


if __name__ == "__main__":
    main()
