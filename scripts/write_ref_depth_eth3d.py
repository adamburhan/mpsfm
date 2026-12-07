"""ETH3D laser-scan depth on the pipeline's image grid: <cache_dir>/<scene>/refdepth.h5, a reference for analysis only.

Usage (inside the container, CPU):
    python scripts/write_ref_depth_eth3d.py --raw <dir with the extracted *_dslr_depth.7z and *_dslr_jpg.7z>

The depth maps cover the original distorted images. Every valid distorted pixel is unprojected with the distorted
camera, moved into our camera (same centre, possibly rotated by 90 degrees) and projected with our pinhole camera.
Per target pixel: median depth (z in our camera) of the samples, min, max and their count.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office", "pipes", "playground",
          "relief", "relief_2", "terrace", "terrains"]
CENTRE_TOL = 1e-3  # m; the distorted and our camera centres must coincide
FIT_TOL = 0.01  # median |log ratio| the reference must reach against the calibration points


def qvec_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def read_text_model(calib_dir):
    """COLMAP text model: cameras {id: (model, w, h, params)}, images {stem: (camera id, R, t, image id)},
    points {id: (xyz, image ids)}."""
    def lines(name):
        return [ln.split() for ln in (calib_dir / name).read_text().splitlines() if not ln.startswith("#")]

    cameras = {int(c[0]): (c[1], int(c[2]), int(c[3]), np.array(c[4:], float)) for c in lines("cameras.txt") if c}
    images = {}
    for c in lines("images.txt")[::2]:  # every image line is followed by its (possibly empty) points line
        R, t = qvec_to_rotmat(np.array(c[1:5], float)), np.array(c[5:8], float)
        images[Path(c[9]).stem] = (int(c[8]), R, t, int(c[0]))
    points = {}
    if (calib_dir / "points3D.txt").exists():
        for c in lines("points3D.txt"):
            if c:
                points[int(c[0])] = (np.array(c[1:4], float), {int(i) for i in c[8::2]})
    return cameras, images, points


def accumulate(idx, z, n_pixels):
    """Per target pixel: median, min, max of z and the sample count (0 where empty)."""
    order = np.lexsort((z, idx))
    idx, z = idx[order], z[order]
    count = np.bincount(idx, minlength=n_pixels)
    starts = np.r_[0, np.cumsum(count)[:-1]]
    has = count > 0
    depth, dmin, dmax = (np.zeros(n_pixels, np.float32) for _ in range(3))
    s, c = starts[has], count[has]
    depth[has] = 0.5 * (z[s + (c - 1) // 2] + z[s + c // 2])
    dmin[has], dmax[has] = z[s], z[s + c - 1]
    return depth, dmin, dmax, count


def forward_map(depth, cam_from_img, R_rel, t_rel, K, size, ray_distance):
    """Distorted depth map -> our grid. cam_from_img: distorted pixels (N, 2) -> normalized coordinates (N, 2)."""
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    d = depth[v, u].astype(np.float64)
    rays = np.c_[cam_from_img(np.c_[u + 0.5, v + 0.5]), np.ones(len(u))]  # COLMAP: pixel centres at +0.5
    if ray_distance:
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    X = (rays * d[:, None]) @ R_rel.T + t_rel
    z = X[:, 2]
    front = z > 0
    uv = (X[front] / z[front, None]) @ K.T
    col, row = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    w, h = size
    inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    maps = accumulate(row[inside] * w + col[inside], z[front][inside], w * h)
    return [m.reshape(h, w) for m in maps]


def check(ref_depth, X_world, R, t, K):
    """|log ratio| between the reference map and the camera depth of world points (where the map has a value)."""
    X = X_world @ R.T + t
    X = X[X[:, 2] > 0]
    uv = (X / X[:, 2:]) @ K.T
    col, row = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    h, w = ref_depth.shape
    inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    ref = ref_depth[row[inside], col[inside]]
    ok = ref > 0
    return np.abs(np.log(ref[ok]) - np.log(X[inside][ok, 2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    import h5py
    import pycolmap

    from mpsfm.data_proc.eth3d import ETH3DDataset, ETH3DParser

    for scene in args.scenes:
        out = ETH3DDataset.default_cache_dir / scene / "refdepth.h5"
        parser = ETH3DParser(scene)
        names = {Path(im.name).stem: (imid, im.name) for imid, im in parser.rec.images.items()}
        if out.exists() and not args.overwrite:
            with h5py.File(out, "r") as f:
                if all(name in f for _, name in names.values()):
                    print(f"{scene}: {out} complete, skipped")
                    continue
        parts = lambda p: p.relative_to(args.raw).parts  # noqa: E731
        calib = [p.parent for p in args.raw.rglob("cameras.txt") if {scene, "dslr_calibration_jpg"} <= set(parts(p))]
        depth_files = {
            p.stem: p for p in args.raw.rglob("*.JPG") if scene in parts(p) and any("depth" in q for q in parts(p))
        }
        if len(calib) != 1 or not depth_files:
            sys.exit(f"{scene}: need one dslr_calibration_jpg and the depth maps under {args.raw}, found {calib}")
        cameras, images, points = read_text_model(calib[0])
        X_world = {iid: [] for _, _, _, iid in images.values()}
        for xyz, track in points.values():
            for iid in track:
                X_world.setdefault(iid, []).append(xyz)

        def ref_maps(stem, ray_distance):
            imid, _ = names[stem]
            cam_id, R_d, t_d, _ = images[stem]
            model, w, h, params = cameras[cam_id]
            cam = pycolmap.Camera(model=model, width=w, height=h, params=params)
            pose = parser.pose(imid).matrix()
            R_o, t_o = pose[:, :3], pose[:, 3]
            if np.linalg.norm(-R_d.T @ t_d + R_o.T @ t_o) > CENTRE_TOL:
                sys.exit(f"{scene} {stem}: distorted and pinhole camera centres differ")
            R_rel = R_o @ R_d.T
            ours = parser.camera(imid)
            depth = np.fromfile(depth_files[stem], dtype=np.float32).reshape(h, w)
            maps = forward_map(depth, cam.cam_from_img, R_rel, t_o - R_rel @ t_d, ours.calibration_matrix(),
                               (ours.width, ours.height), ray_distance)
            return maps, R_o, t_o, ours.calibration_matrix()

        stems = [s for s in names if s in images and s in depth_files]
        if len(stems) < len(names):
            print(f"{scene}: no depth map or calibration for {sorted(set(names) - set(stems))}")
        # z-depth or distance along the ray: decided on the first image with calibration points in view
        probe = next((s for s in stems if len(X_world.get(images[s][3], [])) >= 50), None)
        if probe is None:
            sys.exit(f"{scene}: no image with 50 calibration points to check the depth convention")
        fits = {}
        for ray_distance in (False, True):
            (ref, *_), R_o, t_o, K = ref_maps(probe, ray_distance)
            fits[ray_distance] = np.median(check(ref, np.array(X_world[images[probe][3]]), R_o, t_o, K))
        ray_distance = min(fits, key=fits.get)
        print(f"{scene}: median |log ratio| on {probe} as z-depth {fits[False]:.4f}, as ray distance {fits[True]:.4f}")
        if fits[ray_distance] > FIT_TOL:
            sys.exit(f"{scene}: neither z-depth nor ray distance fits the calibration points")

        errs, covered, total = [], 0, 0
        out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out, "w") as f:
            for stem in stems:
                (depth, dmin, dmax, count), R_o, t_o, K = ref_maps(stem, ray_distance)
                g = f.create_group(names[stem][1])
                for key, val in (("depth", depth), ("dmin", dmin), ("dmax", dmax), ("count", count.astype(np.uint32))):
                    g.create_dataset(key, data=val, compression="gzip")
                if X_world.get(images[stem][3]):
                    errs.append(check(depth, np.array(X_world[images[stem][3]]), R_o, t_o, K))
                covered, total = covered + int((count > 0).sum()), total + count.size
        e = np.concatenate(errs) if errs else np.zeros(0)
        print(f"{scene}: {len(stems)} images as {'ray distance' if ray_distance else 'z-depth'}, coverage "
              f"{covered / total:.3f}, check on {len(e)} points: median |log ratio| {np.median(e):.4f}, "
              f"within 1 % {(e < 0.01).mean():.3f}")


if __name__ == "__main__":
    main()
