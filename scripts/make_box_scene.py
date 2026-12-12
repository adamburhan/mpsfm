"""Synthetic Replica scene `boxes`: a plain back wall and a textured floor with textured boxes in front, rendered
with Blender Cycles from cameras on a line parallel to the wall, with analytic true depth.

Writes the raw Replica layout that mpsfm/data_proc/prepare/replica.py reads:
  <out>/cam_params.json, <out>/boxes/traj.txt (one flattened 4x4 camera-to-world per line, OpenCV camera axes),
  <out>/boxes/results/frame%06d.jpg and depth%06d.png (uint16 z-depth * DEPTH_SCALE, 0 = invalid),
  <out>/boxes/scene.json (every parameter and the texture sources).
Textures are CC0 Poly Haven colour maps, downloaded once into --textures. The true depth is ray cast against the
same quads handed to Blender; Blender's Z pass of the middle frame cross-checks it. Checks run on the written files.

Needs the bpy wheel (Python 3.13), numpy, Pillow, matplotlib and OpenEXR in one environment:
  uv venv --python 3.13 venv && uv pip install --python venv/bin/python bpy==5.3.1 numpy pillow matplotlib OpenEXR
  venv/bin/python scripts/make_box_scene.py --out <raw root> --textures <download dir> --figures <dir>
  (--scene boxes_close --spacing 0.01 writes the low-parallax version next to it; --layout <seed> draws the boxes)
Then: python mpsfm/data_proc/prepare/replica.py --root <raw root> --scenes boxes --traj-convention c2w ...
"""

import argparse
import json
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

SCENE = "boxes"
# world: x right, y forward (towards the wall), z up; cameras at y = 0
WALL_DIST = 4.0  # m, front face of the wall
WALL_SIZE = (10.0, 3.8)  # m, width (x, centred) and height (z, from the floor)
FLOOR_SIZE = (10.0, 5.0)  # m, width (x, centred) and depth (y, ending at the wall)
CAM_HEIGHT = 1.2
# x centre, front distance (y of the front face), width (x), height (z), depth (y), index of the box it stands on
BOXES = [
    (-1.75, 2.0, 0.35, 0.90, 0.35, None),
    (-1.30, 2.3, 0.40, 0.60, 0.40, None),
    (-0.90, 1.9, 0.30, 1.40, 0.30, None),
    (-0.45, 2.2, 0.40, 0.75, 0.40, None),
    (0.00, 2.4, 0.30, 1.50, 0.30, None),
    (0.42, 1.8, 0.35, 0.55, 0.35, None),
    (0.85, 2.1, 0.40, 0.95, 0.40, None),
    (1.30, 2.3, 0.30, 1.30, 0.30, None),
    (1.75, 2.0, 0.40, 0.65, 0.40, None),
    (-1.30, 2.35, 0.25, 0.45, 0.25, 1),
    (-0.45, 2.25, 0.25, 0.50, 0.25, 3),
    (1.75, 2.05, 0.25, 0.40, 0.25, 8),
]
# --layout: boxes drawn from a seed; 9 on the floor at jittered x slots, 3 on floor boxes low enough to keep the stack
# in view, narrower than their base and set back on it; depth = width
LAYOUT_X, LAYOUT_JITTER = (-1.75, 1.75), 0.1
LAYOUT_FRONT, LAYOUT_WIDTH, LAYOUT_HEIGHT = (1.8, 2.4), (0.25, 0.40), (0.45, 1.5)
LAYOUT_STACK_BASE, LAYOUT_STACK_HEIGHT = 0.9, (0.4, 0.5)  # max height of a base box; height of a stacked box
LAYOUT_GAP = 0.03  # m between floor boxes in top view
# Poly Haven asset ids (CC0), colour map only; one per surface. An (r, g, b) tuple makes the surface plain.
TEXTURES = {
    "wall": (0.75, 0.75, 0.72),
    "floor": "concrete_floor_02",
    "box0": "american_walnut_veneer",
    "box1": "rusty_metal_sheet",
    "box2": "red_plaster_weathered",
    "box3": "brown_leather",
    "box4": "blue_plaster_weathered",
    "box5": "green_metal_rust",
    "box6": "aerial_rocks_02",
    "box7": "forrest_ground_01",
    "box8": "rust_coarse_01",
    "box9": "denim_fabric",
    "box10": "weathered_brown_planks",
    "box11": "yellow_plaster",
}
TEXTURE_RES = {"wall": "8k", "floor": "8k"}  # the boxes use 4k
N_FRAMES, SPACING = 21, 0.07  # m between consecutive cameras along x, centred on x = 0
W, H, FX, FY, CX, CY = 1200, 680, 600.0, 600.0, 599.5, 339.5  # Replica; integer pixel index = pixel centre
DEPTH_SCALE = 6553.5
SAMPLES, SEED = 512, 0
WORLD_STRENGTH = 0.25  # uniform white world light
AREA_LIGHT = {"size": (6.0, 3.0), "location": (0.0, -0.5, 3.2), "target": (0.0, 3.0, 0.5), "energy": 500.0}
JPEG_QUALITY = 95
EDGE_THRESH = 0.05  # |delta log depth| between 4-neighbours that marks a depth edge
SPARSE_STRIDE = 4

K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])
R_C2W = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])  # columns: camera x right, y down, z forward in world


def cam_centres():
    return [np.array([(i - (N_FRAMES - 1) / 2) * SPACING, 0.0, CAM_HEIGHT]) for i in range(N_FRAMES)]


def c2w(centre):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R_C2W, centre
    return T


def box_extent(i, boxes=None):
    """(x0, x1, y0, y1, z0, z1) of box i of boxes (default BOXES), on the floor or on the box it is stacked on."""
    boxes = BOXES if boxes is None else boxes
    x, y, w, h, d, on = boxes[i]
    z0 = 0.0 if on is None else box_extent(on, boxes)[5]
    return x - w / 2, x + w / 2, y, y + d, z0, z0 + h


def draw_layout(seed):
    """BOXES drawn from a seed, redrawn until no two floor boxes meet in top view and three can carry a stack."""
    rng = np.random.default_rng(seed)
    while True:
        boxes = []
        for x in np.linspace(*LAYOUT_X, 9) + rng.uniform(-LAYOUT_JITTER, LAYOUT_JITTER, 9):
            w = rng.uniform(*LAYOUT_WIDTH)
            boxes.append((float(x), rng.uniform(*LAYOUT_FRONT), w, rng.uniform(*LAYOUT_HEIGHT), w, None))
        ext = [box_extent(i, boxes) for i in range(9)]
        meet = any(a[0] < b[1] + LAYOUT_GAP and b[0] < a[1] + LAYOUT_GAP and a[2] < b[3] + LAYOUT_GAP and
                   b[2] < a[3] + LAYOUT_GAP for i, a in enumerate(ext) for b in ext[i + 1:])
        low = [i for i in range(9) if boxes[i][3] <= LAYOUT_STACK_BASE]
        if not meet and len(low) >= 3:
            break
    for on in sorted(rng.choice(low, 3, replace=False)):
        x, y, w = boxes[on][:3]
        w2 = rng.uniform(0.6, 0.85) * w
        boxes.append((x + rng.uniform(-1, 1) * (w - w2) / 2, y + rng.uniform(0.2, 1) * (w - w2), w2,
                      rng.uniform(*LAYOUT_STACK_HEIGHT), w2, int(on)))
    return [tuple(round(v, 3) if isinstance(v, float) else v for v in b) for b in boxes]  # mm


def crop_uv(width, height):
    """UV rectangle of the centred crop of a square texture to width:height."""
    a = min(width, height) / max(width, height)
    lo, hi = (1 - a) / 2, (1 + a) / 2
    return (0.0, lo, 1.0, hi) if width >= height else (lo, 0.0, hi, 1.0)


def quads(boxes=None):
    """Scene as quads (surface, face, corner p0, edges e1 and e2, uv rectangle u0 v0 u1 v1 along e1 and e2). The wall,
    the floor and each box carry one copy of their texture; a box's faces are disjoint pieces of it (an unfolded
    net, one texel scale), so no texture content repeats inside a surface."""
    out = []
    ww, wh = WALL_SIZE
    out.append(("wall", "front", np.array([-ww / 2, WALL_DIST, 0]), np.array([ww, 0, 0]), np.array([0, 0, wh]),
                crop_uv(ww, wh)))
    fw, fd = FLOOR_SIZE
    out.append(("floor", "top", np.array([-fw / 2, WALL_DIST - fd, 0]), np.array([fw, 0, 0]), np.array([0, fd, 0]),
                crop_uv(fw, fd)))
    boxes = BOXES if boxes is None else boxes
    for i in range(len(boxes)):
        x0, x1, y0, y1, z0, z1 = box_extent(i, boxes)
        w, d, h = x1 - x0, y1 - y0, z1 - z0
        ex, ey, ez = np.array([w, 0, 0]), np.array([0, d, 0]), np.array([0, 0, h])
        # net in metres: row of left, front, right, back (height h); top above front, bottom above back (height d)
        s = 1 / max(2 * (w + d), h + d)
        off = ((1 - 2 * (w + d) * s) / 2, (1 - (h + d) * s) / 2)
        faces = [
            ("front", (x0, y0, z0), ex, ez, (d, 0, w, h)),
            ("back", (x1, y1, z0), -ex, ez, (2 * d + w, 0, w, h)),
            ("left", (x0, y1, z0), -ey, ez, (0, 0, d, h)),
            ("right", (x1, y0, z0), ey, ez, (d + w, 0, d, h)),
            ("top", (x0, y0, z1), ex, ey, (d, h, w, d)),
            ("bottom", (x0, y1, z0), ex, -ey, (2 * d + w, h, w, d)),
        ]
        for face, p0, e1, e2, (u, v, du, dv) in faces:
            uv = (off[0] + u * s, off[1] + v * s, off[0] + (u + du) * s, off[1] + (v + dv) * s)
            out.append((f"box{i}", face, np.array(p0, float), e1.astype(float), e2.astype(float), uv))
    return out


def ray_cast(T_c2w, qs):
    """Per pixel centre: z-depth of the nearest quad hit and the index of that quad (-1 = none)."""
    v, u = np.mgrid[0:H, 0:W].astype(float)
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T  # camera frame, z = 1
    d = rays @ T_c2w[:3, :3].T
    o = T_c2w[:3, 3]
    z = np.full((H, W), np.inf)
    idx = np.full((H, W), -1)
    for q, (_, _, p0, e1, e2, _) in enumerate(qs):
        n = np.cross(e1, e2)
        denom = d @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((p0 - o) @ n) / denom  # along d, whose camera z is 1: t is the z-depth
            p = o + d * t[..., None] - p0
            a, b = p @ e1 / (e1 @ e1), p @ e2 / (e2 @ e2)
        hit = (t > 1e-6) & (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1) & (t < z)
        z[hit], idx[hit] = t[hit], q
    return z, idx


def depth_edges(depth):
    """Pixels with a 4-neighbour more than EDGE_THRESH apart in log depth."""
    ld = np.log(depth)
    e = np.zeros(depth.shape, bool)
    jx, jy = np.abs(np.diff(ld, axis=1)) > EDGE_THRESH, np.abs(np.diff(ld, axis=0)) > EDGE_THRESH
    e[:, :-1] |= jx
    e[:, 1:] |= jx
    e[:-1] |= jy
    e[1:] |= jy
    return e


def fetch_textures(cache):
    """Poly Haven colour maps, downloaded once; surface -> (asset id, resolution, api url, file url, local path)."""
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for surface, asset in TEXTURES.items():
        if not isinstance(asset, str):
            out[surface] = {"colour": list(asset)}
            continue
        res = TEXTURE_RES.get(surface, "4k")
        api = f"https://api.polyhaven.com/files/{asset}"
        path = cache / f"{asset}_{res}.jpg"
        meta_path = cache / f"{asset}_{res}.json"
        if not path.exists():
            req = urllib.request.Request(api, headers={"User-Agent": "mpsfm-box-scene"})
            url = json.load(urllib.request.urlopen(req))["Diffuse"][res]["jpg"]["url"]
            req = urllib.request.Request(url, headers={"User-Agent": "mpsfm-box-scene"})
            with urllib.request.urlopen(req) as r, open(path.with_suffix(".part"), "wb") as f:
                shutil.copyfileobj(r, f)
            path.with_suffix(".part").rename(path)
            meta_path.write_text(json.dumps({"url": url}))
        url = json.loads(meta_path.read_text())["url"]
        out[surface] = {"asset": asset, "resolution": res, "api": api, "url": url, "license": "CC0",
                        "page": f"https://polyhaven.com/a/{asset}", "path": str(path)}
    return out


def build_blender(qs, textures, samples):
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "METAL"
    scene.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"
    scene.cycles.samples, scene.cycles.seed = samples, SEED
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = W, H, 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    bg.inputs["Strength"].default_value = WORLD_STRENGTH
    scene.world = world

    light = bpy.data.lights.new("area", "AREA")
    light.shape, light.size, light.size_y = "RECTANGLE", *AREA_LIGHT["size"]
    light.energy = AREA_LIGHT["energy"]
    lobj = bpy.data.objects.new("area", light)
    lobj.location = AREA_LIGHT["location"]
    direction = Vector(AREA_LIGHT["target"]) - Vector(AREA_LIGHT["location"])
    lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(lobj)

    cam = bpy.data.cameras.new("cam")
    cam.sensor_fit, cam.sensor_width = "HORIZONTAL", 36.0
    cam.lens = FX * cam.sensor_width / W  # principal point at the image centre: cx = (W - 1) / 2 in pixel indices
    cam.clip_start, cam.clip_end = 0.01, 100.0
    cobj = bpy.data.objects.new("cam", cam)
    cobj.rotation_euler = (np.pi / 2, 0, 0)  # looks along +y, up +z
    scene.collection.objects.link(cobj)
    scene.camera = cobj

    for surface in dict.fromkeys(q[0] for q in qs):
        verts, faces, uvs = [], [], []
        for _, _, p0, e1, e2, (u0, v0, u1, v1) in [q for q in qs if q[0] == surface]:
            faces.append(list(range(len(verts), len(verts) + 4)))
            verts += [p0, p0 + e1, p0 + e1 + e2, p0 + e2]
            uvs += [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        mesh = bpy.data.meshes.new(surface)
        mesh.from_pydata([tuple(v) for v in verts], [], faces)
        uv = mesh.uv_layers.new(name="uv")
        for loop in mesh.loops:
            uv.data[loop.index].uv = uvs[loop.vertex_index]
        mat = bpy.data.materials.new(surface)
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        nodes.clear()
        bsdf = nodes.new("ShaderNodeBsdfDiffuse")
        out = nodes.new("ShaderNodeOutputMaterial")
        if "colour" in textures[surface]:
            bsdf.inputs["Color"].default_value = (*textures[surface]["colour"], 1)
        else:
            tex = nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(textures[surface]["path"])
            tex.extension, tex.interpolation = "EXTEND", "Cubic"
            links.new(tex.outputs["Color"], bsdf.inputs["Color"])
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(surface, mesh)
        scene.collection.objects.link(obj)
    return scene, cobj


def render(scene, cobj, centre, path, z_pass=False):
    """RGB to path (PNG), or with z_pass the Z pass of one sample through each pixel centre to path (EXR)."""
    import bpy

    cobj.location = tuple(centre)
    if z_pass:
        scene.view_layers[0].use_pass_z = True
        scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.filter_width = 1, False, 0.01
        scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
        scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
        scene.render.image_settings.color_depth = "32"
    else:
        scene.render.image_settings.media_type = "IMAGE"
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode, scene.render.image_settings.color_depth = "RGB", "8"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def read_z(path):
    import OpenEXR

    with OpenEXR.File(str(path)) as f:
        ch = {n: c for part in f.parts for n, c in part.channels.items()}
        name = [n for n in ch if n.endswith("Depth.Z")][0]
        return np.asarray(ch[name].pixels, float), name


def surface_distance(X, qs):
    """Distance of each point to the nearest quad."""
    best = np.full(len(X), np.inf)
    for _, _, p0, e1, e2, _ in qs:
        p = X - p0
        a = np.clip(p @ e1 / (e1 @ e1), 0, 1)
        b = np.clip(p @ e2 / (e2 @ e2), 0, 1)
        best = np.minimum(best, np.linalg.norm(p - a[:, None] * e1 - b[:, None] * e2, axis=1))
    return best


def flat(depth_raw, r=3):
    """Pixels whose (2r+1)^2 window has one depth value: fronto-parallel surface, away from depth edges."""
    win = sliding_window_view(np.pad(depth_raw, r, mode="edge"), (2 * r + 1, 2 * r + 1))
    return (win.max((-1, -2)) == win.min((-1, -2))) & (depth_raw > 0)


def checks(out, qs):
    """Checks on the files written to disk; asserted and printed."""
    cam = json.loads((out / "cam_params.json").read_text())["camera"]
    Kd = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]])
    traj = np.loadtxt(out / SCENE / "traj.txt").reshape(-1, 4, 4)
    raw = [np.array(Image.open(out / SCENE / "results" / f"depth{i:06d}.png")) for i in range(N_FRAMES)]
    assert len(traj) == N_FRAMES and all(r.dtype == np.uint16 and r.shape == (H, W) for r in raw)
    depth = [r.astype(float) / cam["scale"] for r in raw]
    assert all((d > 0).all() for d in depth), "zero depth"
    mid = N_FRAMES // 2
    v, u = np.mgrid[0:H, 0:W]

    # 1. centre pixel of the middle frame
    uc, vc = int(np.floor(CX + 0.5)), int(np.floor(CY + 0.5))
    _, idx = ray_cast(traj[mid], qs)
    surface, face = qs[idx[vc, uc]][:2]
    if surface == "wall":
        want, what = WALL_DIST, "the wall"
    else:
        assert face == "front", f"centre ray hits {surface} {face}"
        want, what = BOXES[int(surface[3:])][1], f"the front of {surface}"
    got = depth[mid][vc, uc]
    print(f"check 1: centre pixel ({uc}, {vc}) of frame {mid} hits {what}: depth {got:.5f} m, expected {want} m")
    assert abs(got - want) < 1e-3

    # 2a. lifted points lie on the scene surfaces
    def lift(i, sel):
        d = depth[i][sel]
        rays = np.stack([u[sel], v[sel], np.ones(sel.sum())], -1) @ np.linalg.inv(Kd).T
        return (rays * d[:, None]) @ traj[i][:3, :3].T + traj[i][:3, 3]

    sub = (u % 2 == 0) & (v % 2 == 0)
    dist = np.concatenate([surface_distance(lift(i, sub), qs) for i in (0, mid, N_FRAMES - 1)])
    print(f"check 2a: {len(dist)} lifted points (every 2nd pixel of frames 0, {mid}, {N_FRAMES - 1}) to the nearest "
          f"surface: max {1000 * dist.max():.4f} mm, median {1000 * np.median(dist):.4f} mm")
    assert dist.max() < 1e-3

    # 2b. fronto-parallel points away from depth edges, frame i into frame j
    flats = [flat(r) for r in raw]
    errs, n_hidden, n_out, n_edge = [], 0, 0, 0
    pairs = [(0, N_FRAMES - 1), (N_FRAMES - 1, 0)] + [(i, i + 1) for i in range(N_FRAMES - 1)]
    for i, j in pairs:
        sel = flats[i] & sub
        X = lift(i, sel)
        Xc = (X - traj[j][:3, 3]) @ traj[j][:3, :3]
        uv = Xc @ Kd.T
        uj, vj = np.round(uv[:, 0] / uv[:, 2]).astype(int), np.round(uv[:, 1] / uv[:, 2]).astype(int)
        inb = (uj >= 0) & (uj < W) & (vj >= 0) & (vj < H)
        n_out += int((~inb).sum())
        zj, dj = Xc[inb, 2], depth[j][vj[inb], uj[inb]]
        hidden = dj < zj - 0.01
        near_edge = ~flats[j][vj[inb], uj[inb]] & ~hidden
        n_hidden, n_edge = n_hidden + int(hidden.sum()), n_edge + int(near_edge.sum())
        keep = ~hidden & ~near_edge
        errs.append(np.abs(zj[keep] - dj[keep]))
    errs = np.concatenate(errs)
    print(f"check 2b: {len(errs)} points on fronto-parallel surfaces away from depth edges, frame pairs "
          f"(0, {N_FRAMES - 1}) both ways and all neighbours: |z_j - depth_j| max {1000 * errs.max():.4f} mm, median "
          f"{1000 * np.median(errs):.4f} mm; left out: {n_out} outside frame j, {n_hidden} hidden in j, {n_edge} "
          f"near a depth edge in j")
    assert errs.max() < 1e-3

    # 3. a row across an occluding front-face edge takes exactly two depth values
    centre = traj[mid][:3, 3]
    for b in range(len(BOXES)):
        x0, x1, y0, _, z0, z1 = box_extent(b)
        edge_x = x1 if (x0 + x1) / 2 > centre[0] else x0  # the side face beyond this edge faces away from the camera
        ue = CX + FX * (edge_x - centre[0]) / y0
        vr = int(round(CY + FY * (centre[2] - (z0 + z1) / 2) / y0))
        sign = 1 if edge_x == x1 else -1
        cols = np.arange(int(round(ue)) - sign * 15, int(round(ue)) + sign * 16, sign)
        if (vr - CY) / FY * WALL_DIST > centre[2] or not (0 <= cols.min() and cols.max() < W):
            continue  # the row meets the floor, not the wall, behind the box
        _, idx = ray_cast(traj[mid], qs)
        if {qs[k][0] for k in idx[vr, cols]} != {f"box{b}", "wall"}:
            continue
        vals = np.unique(raw[mid][vr, cols])
        print(f"check 3: frame {mid}, row {vr}, columns {cols.min()}-{cols.max()} across the "
              f"{'right' if sign > 0 else 'left'} front edge of box{b}: depth values {vals / cam['scale']} m")
        assert len(vals) == 2 and set(vals) == {round(y0 * DEPTH_SCALE), round(WALL_DIST * DEPTH_SCALE)}
        break
    else:
        raise AssertionError("no box edge with the wall right behind it in the middle frame")

    print(f"disparity per step (fx * baseline / z), dense {SPACING} m / sparse {SPARSE_STRIDE * SPACING:.2f} m: wall "
          f"{FX * SPACING / WALL_DIST:.2f} / {FX * SPARSE_STRIDE * SPACING / WALL_DIST:.2f} px; "
          + "; ".join(f"box{b} at {BOXES[b][1]:.2f} m {FX * SPACING / BOXES[b][1]:.2f} / "
                      f"{FX * SPARSE_STRIDE * SPACING / BOXES[b][1]:.2f} px" for b in range(len(BOXES))))


def surface_shares(idx, qs):
    names = np.array([q[0] for q in qs])[idx]
    shares = {s: float((names == s).mean()) for s in dict.fromkeys(q[0] for q in qs)}
    box = sum(v for s, v in shares.items() if s.startswith("box"))
    return shares, box / (box + shares["wall"])


def figures(out, fig_dir, qs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    res = out / SCENE / "results"
    mid = N_FRAMES // 2
    for i in (0, mid, N_FRAMES - 1):
        shutil.copy(res / f"frame{i:06d}.jpg", fig_dir / f"frame{i:06d}.jpg")
    depth = np.array(Image.open(res / f"depth{mid:06d}.png")).astype(float) / DEPTH_SCALE
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(depth, cmap="viridis")
    fig.colorbar(im, ax=ax, label="z-depth (m)", shrink=0.8)
    ax.set_title(f"true depth, frame {mid}")
    ax.axis("off")
    fig.savefig(fig_dir / f"depth{mid:06d}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    rgb = np.array(Image.open(res / f"frame{mid:06d}.jpg"))
    rgb[depth_edges(depth)] = (255, 0, 0)
    Image.fromarray(rgb).save(fig_dir / f"depth_edges_frame{mid:06d}.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    fw, fd = FLOOR_SIZE
    ax.add_patch(plt.Rectangle((-fw / 2, WALL_DIST - fd), fw, fd, color="0.9", label="floor"))
    ax.plot([-WALL_SIZE[0] / 2, WALL_SIZE[0] / 2], [WALL_DIST, WALL_DIST], "k", lw=3, label="wall")
    for b in range(len(BOXES)):
        x0, x1, y0, y1, _, _ = box_extent(b)
        stacked = BOXES[b][5] is not None
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--" if stacked else "-",
                                   ec=f"C{b}"))
        label = f"box{b}" + (f" on box{BOXES[b][5]}" if stacked else "")
        ax.text((x0 + x1) / 2, y0 - 0.25 if stacked else y1 + 0.05, label, ha="center", fontsize=7, color=f"C{b}")
    cs = np.array(cam_centres())
    ax.plot(cs[:, 0], cs[:, 1], "o", ms=3, color="0.4", label="cameras")
    ax.plot(cs[::SPARSE_STRIDE, 0], cs[::SPARSE_STRIDE, 1], "o", ms=6, mfc="none", color="C3",
            label=f"sparse (every {SPARSE_STRIDE})")
    half = np.arctan2(CX + 0.5, FX)
    for c, ls in ((cs[0], ":"), (cs[-1], "--")):
        for s in (-1, 1):
            ax.plot([c[0], c[0] + s * WALL_DIST * np.tan(half)], [0, WALL_DIST], ls, color="0.3", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y, towards the wall (m)")
    ax.set_title("top view: field of view of the first (dotted) and last (dashed) camera")
    ax.legend(fontsize=7, loc="lower left")
    fig.savefig(fig_dir / "top_view.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    global SCENE, SPACING, BOXES
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="raw root: gets cam_params.json and boxes/")
    ap.add_argument("--textures", type=Path, required=True, help="download cache for the texture maps")
    ap.add_argument("--figures", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=SAMPLES)
    ap.add_argument("--scene", default=SCENE, help="scene name, for a second version of the scene")
    ap.add_argument("--spacing", type=float, default=SPACING, help="m between consecutive cameras")
    ap.add_argument("--layout", type=int, help="seed of a drawn box layout (default: the fixed BOXES)")
    args = ap.parse_args()
    SCENE, SPACING = args.scene, args.spacing
    if args.layout is not None:
        BOXES = draw_layout(args.layout)

    qs = quads()
    poses = [c2w(c) for c in cam_centres()]
    depths, idxs = zip(*[ray_cast(T, qs) for T in poses])
    assert all(np.isfinite(z).all() for z in depths), "a pixel ray misses every surface"
    assert max(z.max() for z in depths) * DEPTH_SCALE < 65535
    shares, coverage = surface_shares(idxs[N_FRAMES // 2], qs)
    print("pixel share per surface, middle frame:", {s: round(v, 4) for s, v in shares.items()})
    print(f"box coverage, middle frame: box / (box + wall) pixels = {coverage:.3f}")

    textures = fetch_textures(args.textures)
    res = args.out / SCENE / "results"
    res.mkdir(parents=True, exist_ok=True)
    cam = {"w": W, "h": H, "fx": FX, "fy": FY, "cx": CX, "cy": CY, "scale": DEPTH_SCALE}
    (args.out / "cam_params.json").write_text(json.dumps({"camera": cam}, indent=1))
    np.savetxt(args.out / SCENE / "traj.txt", np.array([T.ravel() for T in poses]), fmt="%.10f")
    for i, z in enumerate(depths):
        Image.fromarray(np.round(z * DEPTH_SCALE).astype(np.uint16)).save(res / f"depth{i:06d}.png")

    scene, cobj = build_blender(qs, textures, args.samples)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for i, c in enumerate(cam_centres()):
            render(scene, cobj, c, Path(tmp) / f"{i}.png")
            Image.open(Path(tmp) / f"{i}.png").convert("RGB").save(res / f"frame{i:06d}.jpg", quality=JPEG_QUALITY,
                                                                  subsampling=0)
        render_time = time.time() - t0
        mid = N_FRAMES // 2
        render(scene, cobj, cam_centres()[mid], Path(tmp) / "z.exr", z_pass=True)
        zb, channel = read_z(Path(tmp) / "z.exr")
    print(f"render: {N_FRAMES} frames, {args.samples} samples, {scene.cycles.device}: {render_time:.0f} s")

    # Blender's Z pass against the analytic z-depth, away from depth edges
    v, u = np.mgrid[0:H, 0:W]
    ray_len = np.linalg.norm(np.stack([(u - CX) / FX, (v - CY) / FY, np.ones((H, W))], -1), axis=-1)
    if zb.shape != (H, W):
        zb = zb.reshape(H, W)
    away = ~sliding_window_view(np.pad(depth_edges(depths[mid]), 2), (5, 5)).any((-1, -2))  # no edge within 2 px
    for name, z in (("as z-depth", zb), ("as ray distance", zb / ray_len)):
        e = np.abs(z - depths[mid])[away]
        print(f"Blender Z pass ({channel}) {name}: |minus analytic| over {away.sum()} pixels away from depth edges: "
              f"max {1000 * e.max():.4f} mm, median {1000 * np.median(e):.4f} mm")

    meta = {
        "scene": SCENE, "world": "x right, y towards the wall, z up; cameras at y = 0", "wall_dist": WALL_DIST,
        "wall_size": WALL_SIZE, "floor_size": FLOOR_SIZE, "cam_height": CAM_HEIGHT, "layout": args.layout,
        "boxes": [dict(zip(("x", "front", "width", "height", "depth", "on"), b), extent=box_extent(i))
                  for i, b in enumerate(BOXES)],
        "n_frames": N_FRAMES, "spacing": SPACING, "intrinsics": cam, "samples": args.samples, "seed": SEED,
        "world_strength": WORLD_STRENGTH, "area_light": AREA_LIGHT, "jpeg_quality": JPEG_QUALITY,
        "traj": "camera-to-world, OpenCV camera axes", "textures": {k: {kk: vv for kk, vv in t.items() if kk != "path"}
                                                                     for k, t in textures.items()},
        "uv": "one copy of the texture per surface, centred crop to the surface aspect; a box's faces are disjoint "
              "pieces of its texture (unfolded net)",
        "pixel_share_middle_frame": shares, "box_coverage_middle_frame": coverage,
        "blender": __import__("bpy").app.version_string, "render_seconds": round(render_time),
    }
    (args.out / SCENE / "scene.json").write_text(json.dumps(meta, indent=1))
    checks(args.out, qs)
    figures(args.out, args.figures, qs)


if __name__ == "__main__":
    main()
