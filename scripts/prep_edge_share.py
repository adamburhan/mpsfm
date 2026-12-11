"""Derived Replica scenes for the edge-share experiment.

Usage (inside the container, CPU only): python scripts/prep_edge_share.py [--mode dense] [--levels 0.75] [--overwrite]

Tracks are connected components of the cached matches of the mode's set. Each derived scene <scene>_p<level>_s<seed>
(<scene>_<mode>_p<level>_s<seed> for a mode other than sparse) keeps T whole tracks, a share `level` of them drawn
from the edge tracks and the rest from the other tracks, and gets: cache_dir/<derived>/ with filtered features and
matches, links to the per-image caches (and to the shifted true depth gtdepth_*.h5 when written) and selection.json,
and data/<derived> -> <scene>. The test-set directory local/testsets/replica/<derived> is a tracked symlink.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SCENES = ["room0", "office3"]
MODE, SET_ID = "sparse", 0
LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = [0, 1, 2]
T = 200  # tracks per derived scene
RADIUS = 3.0  # px; a keypoint this close to an edge (or invalid) pixel is an edge (or invalid) keypoint
THRESH = 0.05  # |delta log depth| between 4-neighbours that makes both pixels edge pixels
FEATS = "feats-superpoint-nms4-n-6000-rmax1600.h5"
MATCHES = "feats-superpoint-nms4-n-6000-rmax1600_matches-superpoint-lightglue_pairs.h5"
LINKED = ["gtdepth.h5", "metric3dv2.h5", "skyseg.h5"]  # read-only once cached
SHIFTED = "gtdepth_*.h5"  # scripts/write_gt_depth_replica.py --grow/--shrink; linked when present
PER_KP_AXIS = {"keypoints": 0, "scores": 0, "descriptors": 1}


def derived_name(scene, level, seed, mode=MODE):
    return f"{scene}{'' if mode == MODE else '_' + mode}_p{round(level * 100):03d}_s{seed}"


def edge_flags(kps, depth):
    """Per keypoint (edge, invalid) from the true depth map; kps in hloc pixels (integer = pixel centre)."""
    valid = depth > 0
    ld = np.log(np.where(valid, depth, 1.0))
    edge = np.zeros(depth.shape, bool)
    jx = valid[:, :-1] & valid[:, 1:] & (np.abs(np.diff(ld, axis=1)) > THRESH)
    jy = valid[:-1] & valid[1:] & (np.abs(np.diff(ld, axis=0)) > THRESH)
    edge[:, :-1] |= jx
    edge[:, 1:] |= jx
    edge[:-1] |= jy
    edge[1:] |= jy
    u = np.clip(np.round(kps[:, 0]).astype(int), 0, depth.shape[1] - 1)
    v = np.clip(np.round(kps[:, 1]).astype(int), 0, depth.shape[0] - 1)
    near_edge = ndimage.distance_transform_edt(~edge)[v, u] <= RADIUS if edge.any() else np.zeros(len(u), bool)
    near_invalid = ndimage.distance_transform_edt(valid)[v, u] <= RADIUS if not valid.all() else np.zeros(len(u), bool)
    return near_edge, near_invalid


def read_inputs(feats_path, matches_path, names):
    """Keypoints per image and the stored matches among `names`: key -> (index of a, index of b, matches0, scores)."""
    with h5py.File(feats_path, "r") as f:
        kps = [f[n]["keypoints"][()].astype(np.float64) for n in names]
    pairs = {}
    with h5py.File(matches_path, "r") as m:
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                for i, j in [(a, b), (b, a)]:
                    key = f"{names[i]}/{names[j]}"
                    if key in m:
                        pairs[key] = (i, j, m[key]["matches0"][()], m[key]["matching_scores0"][()])
                        break
                else:
                    sys.exit(f"no matches stored for {names[a]} and {names[b]}")
    return kps, pairs


def build_tracks(nkps, pairs):
    """Connected components of the raw matches with >= 2 keypoints and at most one per image, as (image, kp) arrays,
    ordered by their smallest (image, keypoint); also the number of conflict components."""
    offset = np.r_[0, np.cumsum(nkps)]
    rows, cols = [], []
    for i, j, m0, _ in pairs.values():
        i0 = np.flatnonzero(m0 >= 0)
        rows.append(offset[i] + i0)
        cols.append(offset[j] + m0[i0].astype(np.int64))
    n = offset[-1]
    graph = coo_matrix((np.ones(sum(map(len, rows))), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    image = np.repeat(np.arange(len(nkps)), nkps)
    kp = np.arange(n) - offset[image]
    order = np.argsort(label, kind="stable")  # within a component: increasing node id = (image, kp)
    starts = np.flatnonzero(np.r_[True, np.diff(label[order]) != 0])
    tracks, conflicts = [], 0
    for idx in np.split(order, starts[1:]):
        if len(idx) < 2:
            continue
        if len(np.unique(image[idx])) < len(idx):
            conflicts += 1
            continue
        tracks.append((idx[0], np.stack([image[idx], kp[idx]], 1)))
    tracks.sort(key=lambda t: t[0])
    return [t[1] for t in tracks], conflicts


def split_pools(tracks, edge, invalid):
    """Edge tracks (every keypoint edge) and other tracks (no keypoint edge); tracks touching invalid depth dropped."""
    pools = {"edge": [], "other": [], "mixed": 0, "invalid": 0}
    for t in tracks:
        if any(invalid[i][k] for i, k in t):
            pools["invalid"] += 1
            continue
        n_edge = sum(edge[i][k] for i, k in t)
        if n_edge == len(t):
            pools["edge"].append(t)
        elif n_edge == 0:
            pools["other"].append(t)
        else:
            pools["mixed"] += 1
    return pools


def select(pools, seed, level):
    """First round(T level) tracks of a seeded edge permutation and the rest from the other permutation."""
    rng = np.random.default_rng(seed)
    perm_edge, perm_other = rng.permutation(len(pools["edge"])), rng.permutation(len(pools["other"]))
    n_edge = round(T * level)
    return [pools["edge"][i] for i in perm_edge[:n_edge]] + [pools["other"][i] for i in perm_other[: T - n_edge]]


def kept_keypoints(selected, n_images):
    """Per image the kept keypoint indices in their original order."""
    obs = np.concatenate(selected)
    return [np.sort(obs[obs[:, 0] == i, 1]) for i in range(n_images)]


def filter_matches(pairs, keep, kps):
    """Remapped (matches0, scores) per pair; checks that every kept match joins the same two coordinates."""
    out = {}
    for key, (i, j, m0, s0) in pairs.items():
        new_j = np.full(len(kps[j]), -1, np.int64)
        new_j[keep[j]] = np.arange(len(keep[j]))
        src = m0[keep[i]].astype(np.int64)
        m = np.where(src >= 0, new_j[np.clip(src, 0, None)], -1)
        ok = m >= 0
        n_src = int(np.isin(m0[keep[i]], keep[j]).sum())  # source matches with both ends kept
        if int(ok.sum()) != n_src or not np.array_equal(kps[j][keep[j]][m[ok]], kps[j][src[ok]]):
            sys.exit(f"{key}: remapped matches do not join the source keypoints")
        out[key] = (m.astype(m0.dtype), s0[keep[i]])
    return out


def check_selection(selected, keep, edge, n_images):
    """Per image: one keypoint per selected track seen there, edge keypoints exactly from edge tracks."""
    for i in range(n_images):
        seen = [t[t[:, 0] == i, 1] for t in selected]
        n_obs = sum(len(s) for s in seen)
        n_edge_tracks = sum(len(s) for s, t in zip(seen, selected) if all(edge[a][b] for a, b in t))
        if n_obs != len(keep[i]) or n_edge_tracks != int(edge[i][keep[i]].sum()):
            sys.exit(f"image {i}: kept keypoints do not match the selected tracks")


def plan_scene(names, depths, feats_path, matches_path):
    kps, pairs = read_inputs(feats_path, matches_path, names)
    flags = [edge_flags(k, d) for k, d in zip(kps, depths)]
    edge, invalid = [f[0] for f in flags], [f[1] for f in flags]
    tracks, conflicts = build_tracks([len(k) for k in kps], pairs)
    pools = split_pools(tracks, edge, invalid)
    pools["conflict"] = conflicts
    return {"names": names, "kps": kps, "pairs": pairs, "edge": edge, "pools": pools}


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def derive(plan, seed, level):
    """Selection of one derived scene and its filtered matches, checked."""
    n_images = len(plan["names"])
    selected = select(plan["pools"], seed, level)
    keep = kept_keypoints(selected, n_images)
    check_selection(selected, keep, plan["edge"], n_images)
    return keep, filter_matches(plan["pairs"], keep, plan["kps"])


def write_derived(plan, keep, matches, src_dir, dst_dir, params):
    """Filtered features and matches, links to the per-image caches and selection.json in dst_dir."""
    dst_dir.mkdir(parents=True)
    with h5py.File(src_dir / FEATS, "r") as src, h5py.File(dst_dir / FEATS, "w") as dst:
        for name, k in zip(plan["names"], keep):
            g = dst.create_group(name)
            g.attrs.update(src[name].attrs)
            for ds_name, ds in src[name].items():
                if ds_name in PER_KP_AXIS:
                    data = np.take(ds[()], k, axis=PER_KP_AXIS[ds_name])
                elif ds_name == "image_size":
                    data = ds[()]
                else:
                    sys.exit(f"{name}: unknown dataset {ds_name} in {src_dir / FEATS}")
                g.create_dataset(ds_name, data=data)
                g[ds_name].attrs.update(ds.attrs)
    with h5py.File(src_dir / MATCHES, "r") as src, h5py.File(dst_dir / MATCHES, "w") as dst:
        for key, (m0, s0) in matches.items():
            g = dst.create_group(key)
            g.attrs.update(src[key].attrs)
            g.create_dataset("matches0", data=m0)
            g.create_dataset("matching_scores0", data=s0)
    for name in LINKED + sorted(f.name for f in src_dir.glob(SHIFTED)):
        os.symlink(Path("..") / src_dir.name / name, dst_dir / name)
    n_edge = sum(int(e[k].sum()) for e, k in zip(plan["edge"], keep))
    selection = dict(params)
    selection["pools"] = {k: (len(v) if isinstance(v, list) else v) for k, v in plan["pools"].items()}
    selection["achieved_edge_share"] = n_edge / sum(len(k) for k in keep)
    selection["images"] = {
        name: {"keypoints": k.tolist(), "edge": e[k].astype(int).tolist()}
        for name, k, e in zip(plan["names"], keep, plan["edge"])
    }
    selection["source"] = {
        f: {"size": (src_dir / f).stat().st_size, "sha1": sha1(src_dir / f)} for f in [FEATS, MATCHES]
    }
    with open(dst_dir / "selection.json", "w") as f:
        json.dump(selection, f, indent=1)


def print_table(scene, plan, stats, levels):
    pools = plan["pools"]
    print(f"\n{scene}: edge tracks {len(pools['edge'])}, other {len(pools['other'])}, mixed {pools['mixed']}, "
          f"invalid {pools['invalid']}, conflict {pools['conflict']}")
    print("level  kps/image min median  matches/pair min median  (averaged over seeds)")
    for level in levels:
        s = np.mean([stats[(seed, level)] for seed in SEEDS], axis=0)
        print(f"{level:5.2f}  {s[0]:8.1f} {s[1]:6.1f}  {s[2]:16.1f} {s[3]:6.1f}")


def counts(keep, matches):
    nk = [len(k) for k in keep]
    nm = [int((m0 >= 0).sum()) for m0, _ in matches.values()]
    return [min(nk), np.median(nk), min(nm), np.median(nm)]


def main():
    global T
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--mode", default=MODE, help="test-set yaml whose set SET_ID is derived")
    ap.add_argument("--levels", nargs="+", type=float, default=LEVELS)
    ap.add_argument("--tracks", type=int, default=T, help="tracks per derived scene")
    args = ap.parse_args()
    T = args.tracks
    mode, levels = args.mode, args.levels

    from mpsfm.data_proc.replica import ReplicaDataset, ReplicaParser

    plans = {}
    for scene in SCENES:
        parser = ReplicaParser(scene)
        with open(ReplicaDataset.testsets / scene / f"{mode}.yaml") as f:
            imids = yaml.safe_load(f)[SET_ID]
        names = [parser.image_name(i) for i in imids]
        src = ReplicaDataset.default_cache_dir / scene
        plans[scene] = plan_scene(names, [parser.gt_depth(i) for i in imids], src / FEATS, src / MATCHES)
    short = [(s, len(p["pools"]["edge"]), len(p["pools"]["other"])) for s, p in plans.items()]
    if any(e < round(T * max(levels)) or o < T - round(T * min(levels)) for _, e, o in short):
        sys.exit("pool too small for T=%d: %s" % (T, ", ".join(f"{s} edge {e} other {o}" for s, e, o in short)))
    names = {(s, lv, sd): derived_name(s, lv, sd, mode) for s in SCENES for lv in levels for sd in SEEDS}
    missing = [d for d in names.values() if not (ReplicaDataset.testsets / d).is_dir()]
    if missing:
        sys.exit(f"missing test-set links in {ReplicaDataset.testsets}: {missing}")
    cache, data_root = ReplicaDataset.default_cache_dir.resolve(), ReplicaDataset.data_dir.resolve()
    if any(p.is_relative_to(Path(__file__).resolve().parent.parent) for p in (cache, data_root)):
        sys.exit(f"{cache} or {data_root} is inside the repository; local/benchmarks must link to scratch")
    absent = [cache / s / f for s in SCENES for f in [FEATS, MATCHES] + LINKED if not (cache / s / f).exists()]
    if absent:
        sys.exit(f"missing source caches: {absent}")
    derived = {key: derive(plans[key[0]], key[2], key[1]) for key in names}  # all checks before any write

    for (scene, level, seed), name in names.items():
        plan, (keep, matches) = plans[scene], derived[(scene, level, seed)]
        dst, data = cache / name, data_root / name
        if dst.exists() or data.is_symlink():
            if not args.overwrite:
                sel = dst / "selection.json"
                old = json.loads(sel.read_text())["images"] if sel.exists() else {}
                same = all(old.get(n, {}).get("keypoints") == k.tolist() for n, k in zip(plan["names"], keep))
                if not (same and data.is_symlink()):
                    sys.exit(f"{name} exists but differs or is incomplete; rerun with --overwrite")
                continue
            shutil.rmtree(dst, ignore_errors=True)
            data.unlink(missing_ok=True)
        params = {"scene": scene, "mode": mode, "set": SET_ID, "level": level, "seed": seed, "tracks": T,
                  "radius_px": RADIUS, "thresh_log_depth": THRESH}
        write_derived(plan, keep, matches, cache / scene, dst, params)
        os.symlink(scene, data)
    for scene in SCENES:
        stats = {(sd, lv): counts(*derived[(scene, lv, sd)]) for lv in levels for sd in SEEDS}
        print_table(scene, plans[scene], stats, levels)

if __name__ == "__main__":
    main()
