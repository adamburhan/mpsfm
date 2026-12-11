"""Prepare a TUM RGB-D sequence for the MP-SfM benchmark layout, with the sensor depth kept as a prior.

Standalone (numpy, scipy, PIL, yaml; no mpsfm imports) so it can run on the machine holding the raw sequence. It
builds:

    <out>/data/<scene>/images    -> symlink to <root>/<seq>/rgb (image names are the rgb file names)
    <out>/data/<scene>/depth     -> symlink to <root>/<seq>/depth
    <out>/data/<scene>/rec       -> COLMAP text model: one PINHOLE camera, poses of ALL usable frames
    <out>/data/<scene>/meta.json -> sequence, depth factor, rgb name -> depth file, convention-check numbers
    <out>/testsets/<scene>/<mode>.yaml   {set_id: [image ids]}: s10 (frames >= 0.10 m apart), s05 (0.05 m), smoke

A usable frame is an rgb frame with a depth frame and a motion-capture sample each within MAX_DT seconds; its pose
is the motion capture interpolated to the rgb timestamp (linear position, slerp rotation). Image id = usable frame
index + 1. Only Freiburg 3 sequences are supported: their images are already undistorted.

groundtruth.txt rows are "timestamp tx ty tz qx qy qz qw". The reading as the colour camera's pose in the world
(camera-to-world) is not assumed: the sensor depth of one frame is moved into another under both readings and
compared with that frame's depth, as the Replica preparation does; the sequence is aborted without a clear winner.

  python tum.py --root <dir holding the extracted sequence dir> --seq rgbd_dataset_freiburg3_long_office_household \
      --scene fr3_long_office --out <bench_root>

Copy testsets/ into the repo's local/testsets/tum/ and place data/ under local/benchmarks/tum/data.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

FR3 = {"w": 640, "h": 480, "fx": 535.4, "fy": 539.2, "cx": 320.1, "cy": 247.6}  # TUM: pixel centres at integers
DEPTH_FACTOR = 5000.0
MAX_DT = 0.02  # s, rgb to depth and rgb to motion capture
SET_SIZE, MAX_SETS = 6, 34
MODES = {"s10": 0.10, "s05": 0.05}  # mode -> minimum step along the trajectory in metres


def read_list(path):
    rows = [ln.split() for ln in open(path) if not ln.startswith("#") and ln.strip()]
    return np.array([float(r[0]) for r in rows]), [r[1:] for r in rows]


def usable_frames(seq):
    """Indices into rgb.txt of the usable frames, their depth rows, camera centres and camera-to-world rotations."""
    t_rgb, f_rgb = read_list(seq / "rgb.txt")
    t_d, f_d = read_list(seq / "depth.txt")
    t_gt, gt = read_list(seq / "groundtruth.txt")
    gt = np.array(gt, float)
    ok = (t_rgb > t_gt[0]) & (t_rgb < t_gt[-1])
    j = np.abs(t_d[None] - t_rgb[:, None]).argmin(1)
    ok &= np.abs(t_d[j] - t_rgb) < MAX_DT
    ok &= np.abs(t_gt[np.searchsorted(t_gt, t_rgb).clip(1, len(t_gt) - 1)] - t_rgb) < MAX_DT  # a mocap sample close
    idx = np.flatnonzero(ok)
    centres = np.stack([np.interp(t_rgb[idx], t_gt, gt[:, k]) for k in range(3)], 1)
    R_wc = Slerp(t_gt, Rotation.from_quat(gt[:, 3:7]))(t_rgb[idx]).as_matrix()  # quaternions are x y z w
    return idx, [f_rgb[i][0] for i in idx], [f_d[j[i]][0] for i in idx], centres, R_wc


def select_sets(centres, step):
    """Frames at least step apart along the trajectory (greedy), consecutive non-overlapping sets of SET_SIZE, at
    most MAX_SETS spread evenly."""
    sel, last = [0], centres[0]
    for i in range(1, len(centres)):
        if np.linalg.norm(centres[i] - last) >= step:
            sel.append(i)
            last = centres[i]
    groups = [sel[i : i + SET_SIZE] for i in range(0, len(sel) - SET_SIZE + 1, SET_SIZE)]
    return [groups[i] for i in np.unique(np.linspace(0, len(groups) - 1, min(MAX_SETS, len(groups))).astype(int))]


def load_depth(path):
    arr = np.array(Image.open(path))
    assert arr.dtype in (np.uint16, np.int32), f"{path}: expected 16-bit depth PNG, got {arr.dtype}"
    return arr.astype(np.float64) / DEPTH_FACTOR


def cross_depth_error(K, w2c_i, w2c_j, depth_i, depth_j, stride=8):
    """Median |log| depth-consistency error moving frame i's sensor depth into frame j."""
    h, w = depth_i.shape
    us, vs = np.meshgrid(np.arange(0, w, stride), np.arange(0, h, stride))
    us, vs = us.ravel(), vs.ravel()
    d = depth_i[vs, us]
    ok = d > 0
    us, vs, d = us[ok], vs[ok], d[ok]
    rays = np.linalg.inv(K) @ np.stack([us, vs, np.ones_like(us)]).astype(np.float64)
    T = w2c_j @ np.linalg.inv(w2c_i)
    X_j = T[:3, :3] @ (rays * d) + T[:3, 3:4]
    front = X_j[2] > 1e-6
    uv = (K @ (X_j[:, front] / X_j[2, front]))[:2]
    u_j, v_j = np.round(uv[0]).astype(int), np.round(uv[1]).astype(int)
    inb = (u_j >= 0) & (u_j < w) & (v_j >= 0) & (v_j < h)
    d_j = depth_j[v_j[inb], u_j[inb]]
    valid = d_j > 0
    if valid.sum() < 100:
        return np.inf
    return float(np.median(np.abs(np.log(X_j[2, front][inb][valid] / d_j[valid]))))


def check_pairs(c2w, anchors):
    """Per anchor frame, the frame within 0.8 m whose relative rotation is nearest 20 degrees: enough rotation for
    the two readings of the poses to disagree clearly, enough overlap to compare depths."""
    pairs = []
    for a in anchors:
        cos = (np.einsum("ij,nij->n", c2w[a, :3, :3], c2w[:, :3, :3]) - 1) / 2
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        near = np.flatnonzero(np.linalg.norm(c2w[:, :3, 3] - c2w[a, :3, 3], axis=1) < 0.8)
        pairs.append((a, int(near[np.argmin(np.abs(ang[near] - 20))])))
    return pairs


def verify_convention(K, c2w, depths, pairs):
    """Mean consistency error over frame pairs with groundtruth read as camera-to-world and as world-to-camera."""
    report = {}
    for name, to_w2c in [("c2w", np.linalg.inv), ("w2c", lambda M: M)]:
        report[name] = float(np.mean([cross_depth_error(K, to_w2c(c2w[i]), to_w2c(c2w[j]), depths[i], depths[j])
                                      for i, j in pairs]))
    if not (report["c2w"] < 0.03 and report["w2c"] > 5 * report["c2w"]):
        raise RuntimeError(f"camera-to-world reading does not win clearly (median |log depth err| c2w="
                           f"{report['c2w']:.4f} w2c={report['w2c']:.4f}) - check the poses and the depth factor")
    return report


def write_text_model(rec_dir, cam, images):
    """images: list of (image_id, name, w2c 4x4). Empty points3D."""
    with open(rec_dir / "cameras.txt", "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"1 PINHOLE {cam['w']} {cam['h']} {cam['fx']} {cam['fy']} {cam['cx'] + 0.5} {cam['cy'] + 0.5}\n")
    with open(rec_dir / "images.txt", "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for imid, name, w2c in images:
            qx, qy, qz, qw = Rotation.from_matrix(w2c[:3, :3]).as_quat()
            tx, ty, tz = w2c[:3, 3]
            f.write(f"{imid} {qw} {qx} {qy} {qz} {tx} {ty} {tz} 1 {name}\n\n")
    (rec_dir / "points3D.txt").write_text(
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="directory holding the extracted sequence directory")
    ap.add_argument("--seq", required=True, help="e.g. rgbd_dataset_freiburg3_long_office_household")
    ap.add_argument("--scene", required=True, help="scene name in the benchmark, e.g. fr3_long_office")
    ap.add_argument("--out", type=Path, required=True, help="output root (gets data/ and testsets/)")
    ap.add_argument("-o", "--overwrite", action="store_true")
    args = ap.parse_args()
    if "freiburg3" not in args.seq:
        raise SystemExit(f"{args.seq}: only Freiburg 3 sequences are supported (undistorted images)")
    seq, scene_dir = args.root / args.seq, args.out / "data" / args.scene

    idx, rgb_names, depth_files, centres, R_wc = usable_frames(seq)
    names = [Path(n).name for n in rgb_names]
    c2w = np.tile(np.eye(4), (len(idx), 1, 1))
    c2w[:, :3, :3], c2w[:, :3, 3] = R_wc, centres
    sets = {mode: select_sets(centres, step) for mode, step in MODES.items()}
    pairs = check_pairs(c2w, [sets["s10"][0][0], len(idx) // 2])
    depths = {i: load_depth(seq / depth_files[i]) for p in pairs for i in p}
    K = np.array([[FR3["fx"], 0, FR3["cx"]], [0, FR3["fy"], FR3["cy"]], [0, 0, 1]])
    report = verify_convention(K, c2w, depths, pairs)
    print(f"{args.scene}: {len(idx)} usable frames; groundtruth is camera-to-world (median |log depth err| "
          f"c2w={report['c2w']:.4f} w2c={report['w2c']:.4f})")

    rec_dir = scene_dir / "rec"
    if rec_dir.exists() and not args.overwrite:
        print(f"{args.scene}: rec exists, skipping model write (testset yamls still written)")
    else:
        rec_dir.mkdir(parents=True, exist_ok=True)
        write_text_model(rec_dir, FR3, [(k + 1, n, np.linalg.inv(T)) for k, (n, T) in enumerate(zip(names, c2w))])
        for link, target in (("images", seq / "rgb"), ("depth", seq / "depth")):
            if not (scene_dir / link).exists():
                (scene_dir / link).symlink_to(target.resolve())
        meta = {"sequence": args.seq, "scene": args.scene, "depth_factor": DEPTH_FACTOR, "depth_invalid_value": 0,
                "intrinsics_tum": FR3, "traj_convention": "c2w", "convention_check_median_log_err": report,
                "convention_check_pairs": [[names[i], names[j]] for i, j in pairs], "imid_offset": 1,
                "depth": dict(zip(names, [Path(f).name for f in depth_files]))}
        with open(scene_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        try:
            import pycolmap  # optional parse check where pycolmap is installed
        except ImportError:
            pycolmap = None
        if pycolmap is not None:
            assert pycolmap.Reconstruction(rec_dir).num_images() == len(idx), f"{args.scene}: model parse mismatch"

    testset_dir = args.out / "testsets" / args.scene
    testset_dir.mkdir(parents=True, exist_ok=True)
    sets["smoke"] = sets["s10"][:2]
    for mode, groups in sets.items():
        with open(testset_dir / f"{mode}.yaml", "w") as f:
            yaml.safe_dump({s: [int(i) + 1 for i in g] for s, g in enumerate(groups)}, f, default_flow_style=None)
        print(f"{args.scene}: testset '{mode}' = {len(groups)} sets of {SET_SIZE} frames")


if __name__ == "__main__":
    main()
