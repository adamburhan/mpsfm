"""Why the true depth is not among the two candidates of a wrong read in the box scene (scripts/make_box_scene.py).

Usage (inside the container, CPU):
    python scripts/inspect_modes_synthetic.py <experiment> --out <dir> [--config gt_maxmix] [--modes sparse dense]
        [--n 20] [--seed 0] [--mask <skyseg.h5>]

Repeat 0 of the config. Observations, exact reference and read labels as in scripts/analyze_synthetic.py. Population:
wrong reads with two modes neither of which lies within LOG_THRESH of z_ref (wrong reads with one mode are counted).
The read and the two modes are reported apart: mode 0 is the read unless the config fits it (mixture_pin false).
The patch is the mixture's fitting disk (mpsfm/sfm/scene/image/mixture.py): radius reconstruction.image.depth.
mixture_radius cells of the internal prior map (normscale / max(w, h) of the image, bilinear resize of the prior)
around floor(kp * scale), kp in COLMAP pixels; a cell is valid where the resized validity is 1 and the sky mask,
resized by nearest neighbour, is > 0.5 (Depth._init). A cell's surface is the quad hit by the ray through the
full-resolution pixel nearest to the cell's sample position.
Cause, first that applies: (0) the true surface is in the patch only in cells the sky mask removed; (1) it is not
in the patch; (2) three or more surfaces in the valid cells; (3) it is slanted (floor, box side or top) and its
depths in the patch spread over more than LOG_THRESH or a candidate lies on it away from z_ref; (4) blended read: the
read is not within LOG_THRESH of any surface of the patch and the second mode lies on another surface; (5) other.
Writes keypoints.csv, causes.csv, examples.csv and sheets (sheet_00.png, ...).
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

# scripts/ is on sys.path when run as a script
import make_box_scene as scene  # noqa: E402
from analyze_replica import LOG_THRESH, REPO, last_global_dumps, write_csv  # noqa: E402
from analyze_synthetic import FRONTO, OwnIds, analyze_run, cam_to_world  # noqa: E402
from inspect_modes_eth3d import CROP, PER_SHEET, SPAN, disk_cells, rel_log, window  # noqa: E402
from table import parse_experiment, read_yaml  # noqa: E402

NORMSCALE = 387  # MpsfmReconstruction default: internal map side = normscale / max(w, h) of the image
CAUSES = ["masked", "outside", "three_surfaces", "slanted", "blended", "other"]
CAUSE_TEXT = {
    "masked": "(0) true surface only in sky-masked cells",
    "outside": "(1) true surface outside the patch",
    "three_surfaces": "(2) three or more surfaces in the patch",
    "slanted": "(3) slanted true surface",
    "blended": "(4) blended read, mode 1 on the other surface",
    "other": "(5) other",
}


def run_settings(config):
    """(mixture radius, sky mask used) of a config, with the pipeline defaults."""
    conf = yaml.safe_load(open(REPO / "configs" / f"{config}.yaml"))
    radius = ((conf.get("reconstruction") or {}).get("image") or {}).get("depth", {}).get("mixture_radius", 6)
    return radius, "sky" in conf.get("masks", ["sky"])


def internal_maps(depth, mask, scale):
    """Internal prior map and its validity, as Depth._init builds them, and each cell's sample position."""
    h, w = depth.shape
    H, W = round(h * scale), round(w * scale)
    prior = cv2.resize(depth.astype(np.float32), (W, H))
    valid = cv2.resize((depth > 0).astype(float), (W, H)) == 1
    unmasked = np.ones((H, W), bool)
    if mask is not None:
        unmasked = cv2.resize(mask.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
    # cv2's bilinear sample of cell (r, c) sits at ((c + 0.5) w / W - 0.5, (r + 0.5) h / H - 0.5) in pixel indices
    xs = np.clip(np.round((np.arange(W) + 0.5) * w / W - 0.5).astype(int), 0, w - 1)
    ys = np.clip(np.round((np.arange(H) + 0.5) * h / H - 0.5).astype(int), 0, h - 1)
    return prior, valid, unmasked, (ys, xs)


def log_dist(d, zs):
    return float(np.min(np.abs(np.log(d) - np.log(zs)))) if len(zs) else np.inf


def classify(rec):
    """Conditions and the first cause that applies."""
    cond = {
        "masked": rec["true_only_masked"],
        "outside": not rec["true_in_patch"],
        "three_surfaces": rec["n_surfaces_valid"] >= 3,
        "slanted": not rec["true_fronto"] and (rec["true_spread"] > LOG_THRESH or rec["cand_on_true"]),
        "blended": rec["read_dist"] > LOG_THRESH and rec["mode2_surface"] not in ("", rec["true_surface"]) and
        rec["mode2_dist"] <= LOG_THRESH,
    }
    return cond, next((c for c in CAUSES[:-1] if cond[c]), "other")


def inspect_run(mode, scene_name, set_id, imids, run_dir, parser, mask_path, radius):
    """Records of the wrong reads with two modes off the truth, the count of wrong reads with one mode, and the maps
    the sheets need."""
    res = analyze_run(run_dir, set(imids), parser)
    if res is None or "obs" not in res:
        return [], 0, {}
    o, dumps = res["obs"], last_global_dumps(run_dir / "diag")
    own = OwnIds(parser, {i: i for i in imids})
    qs = own.quads
    pop = (o["misread"] == 1) & (o["two_modes"] == 1) & (o["truth_in_modes"] == 0)
    one_mode = int(((o["misread"] == 1) & (o["two_modes"] == 0)).sum())
    recs, maps = [], {}
    for j in np.flatnonzero(pop):
        i, p2d = int(o["imid"][j]), int(o["p2d"][j])
        if i not in maps:
            depth = parser.gt_depth(i)
            name = parser.image_name(i)
            mask = None
            if mask_path is not None:
                with h5py.File(mask_path, "r") as f:
                    mask = f[name]["mask"][()]
            scale = NORMSCALE / max(depth.shape)
            prior, valid, unmasked, (ys, xs) = internal_maps(depth, mask, scale)
            z, idx = scene.ray_cast(cam_to_world(parser.pose(i).matrix()), qs)
            maps[i] = dict(name=name, depth=depth, prior=prior, valid=valid, unmasked=unmasked, scale=scale,
                           cell_quad=idx[np.ix_(ys, xs)], cell_z=z[np.ix_(ys, xs)], rgb=parser.rgb(i))
        m, d = maps[i], dumps[i]
        row = int(np.flatnonzero(d["p2Ds"] == p2d)[0])
        kp, c = d["kps"][row], o["unit"][j]
        read, mode0, mode2 = c * d["obs_depths"][row], c * d["modes"][row, 0], c * d["modes"][row, 1]
        vv, uu = disk_cells(kp, m["scale"], m["scale"], radius, m["prior"].shape)
        cq, cz = m["cell_quad"][vv, uu], m["cell_z"][vv, uu]
        ok = m["valid"][vv, uu] & m["unmasked"][vv, uu]
        tq = int(o["quad"][j])
        names = {q: f"{qs[q][0]} {qs[q][1]}" for q in set(cq.tolist()) | {tq}}
        cand = {"read": read, "mode0": mode0, "mode2": mode2}
        dist = {k: {q: log_dist(r, cz[(cq == q) & ok]) for q in set(cq[ok].tolist())} for k, r in cand.items()}
        near = {k: min(dist[k], key=dist[k].get) if dist[k] else None for k in cand}
        z_true = cz[(cq == tq) & ok]
        on_true_valid = (cq == tq) & m["valid"][vv, uu]
        surfaces = ";".join(f"{names[q]}:{(cq[ok] == q).mean():.2f}:{cz[ok][cq[ok] == q].min():.3f}-"
                            f"{cz[ok][cq[ok] == q].max():.3f}" for q in sorted(set(cq[ok].tolist())))
        rec = {
            "mode": mode, "scene": scene_name, "set": set_id, "imid": i, "name": m["name"], "p2d": p2d,
            "u": float(kp[0]), "v": float(kp[1]), "edge": bool(o["edge"][j]),
            "true_surface": names[tq], "true_fronto": qs[tq][:2] in FRONTO, "z_ref": float(o["z_ref"][j]),
            **{k: float(v) for k, v in cand.items()},
            **{f"e_{k}": float(np.log(v / o["z_ref"][j])) for k, v in cand.items()},
            **{f"{k}_surface": names.get(near[k], "") for k in cand},
            **{f"{k}_dist": dist[k].get(near[k], np.inf) for k in cand},
            "surfaces_valid": surfaces, "n_surfaces_valid": len(set(cq[ok].tolist())),
            "true_in_patch": bool((cq == tq).any()), "true_in_valid": bool(len(z_true)),
            "true_only_masked": bool(on_true_valid.any() and not len(z_true)),
            "masked_share": float(1 - m["unmasked"][vv, uu].mean()),
            "true_spread": float(np.log(z_true.max() / z_true.min())) if len(z_true) else 0.0,
            "cand_on_true": any(log_dist(r, z_true) <= LOG_THRESH for r in (mode0, mode2)),
        }
        rec["best_dist"] = min(abs(rec["e_mode0"]), abs(rec["e_mode2"]))  # best of the two candidates (modes)
        cond, rec["cause"] = classify(rec)
        rec.update({f"cond_{k}": v for k, v in cond.items()})
        recs.append(rec)
    return recs, one_mode, maps


def allocate(counts, n, rng):
    """Sheet examples per cause: at least two per non-empty cause (fewer if it has fewer), the rest in proportion."""
    base = {c: min(2, k) for c, k in counts.items()}
    left = n - sum(base.values())
    rest = {c: k - base[c] for c, k in counts.items()}
    total = sum(rest.values())
    if left > 0 and total:
        quota = {c: left * r / total for c, r in rest.items()}
        extra = {c: min(int(q), rest[c]) for c, q in quota.items()}
        for c in sorted(quota, key=lambda c: quota[c] - int(quota[c]), reverse=True)[: left - sum(extra.values())]:
            extra[c] = min(extra[c] + 1, rest[c])
        base = {c: base[c] + extra[c] for c in base}
    return base


def sheet(examples, path):
    """One row per keypoint: image, true depth, internal prior map (invalid and sky-masked cells grey), relative to
    z_ref on one colour scale, and the patch's valid cells on a log axis with the candidates."""
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.75")
    fig, axes = plt.subplots(len(examples), 4, figsize=(12, 2.9 * len(examples)), squeeze=False)
    for row, (rec, m, radius) in zip(axes, examples):
        x, y, z = rec["u"], rec["v"], rec["z_ref"]
        s = m["scale"]
        disk_c = ((np.floor(x * s) + 0.5) / s, (np.floor(y * s) + 0.5) / s)
        ok = m["valid"] & m["unmasked"]
        crops = [("image", window(m["rgb"], (x, y), CROP / 2, 1, 1)),
                 ("true depth", window(rel_log(m["depth"], m["depth"] > 0, 1.0, z), (x, y), CROP / 2, 1, 1)),
                 ("internal prior map (grey: invalid or sky-masked)",
                  window(rel_log(m["prior"], ok, 1.0, z), (x, y), CROP / 2, s, s))]
        for ax, (title, (img, ext)) in zip(row[:3], crops):
            if title == "image":
                ax.imshow(img, extent=ext)
            else:
                ax.imshow(img, extent=ext, cmap=cmap, vmin=-SPAN, vmax=SPAN, interpolation="nearest")
            ax.plot(x, y, "+", color="k", ms=10, mew=1.2)
            ax.add_patch(plt.Circle(disk_c, (radius + 0.5) / s, fill=False, ec="k", lw=0.8))
            ax.set_xlim(x - CROP / 2, x + CROP / 2)
            ax.set_ylim(y + CROP / 2, y - CROP / 2)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=8)
        ax = row[3]
        vv, uu = disk_cells((x, y), s, s, radius, m["prior"].shape)
        ok = m["valid"][vv, uu] & m["unmasked"][vv, uu]
        vals = np.log(m["prior"][vv, uu][ok])
        if len(vals):
            ax.hist(vals, bins=20, color="0.7")
        lz = np.log(z)
        ax.axvspan(lz - LOG_THRESH, lz + LOG_THRESH, color="g", alpha=0.15)
        lines = [(lz, "g", "-", "true depth"), (np.log(rec["read"]), "k", ":", "read"),
                 (np.log(rec["mode0"]), "b", "-", "mode 0"), (np.log(rec["mode2"]), "r", "-", "mode 1")]
        for v, col, ls, label in lines:
            ax.axvline(v, color=col, ls=ls, lw=1.2, label=label)
        allv = np.r_[vals, lz, np.log(rec["read"]), np.log(rec["mode0"]), np.log(rec["mode2"])]
        ax.set_xlim(allv.min() - 0.1, allv.max() + 0.1)
        ax.set_xlabel("log depth of the patch's valid cells", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6)
        row[0].text(0, 1.12, f"{rec['mode']} {rec['name']} p2d {rec['p2d']} | {CAUSE_TEXT[rec['cause']]} | true "
                    f"{rec['true_surface']} {z:.2f} m | read {100 * rec['e_read']:+.0f} % on {rec['read_surface']} "
                    f"| mode 0 {100 * rec['e_mode0']:+.0f} % on {rec['mode0_surface']} | mode 1 "
                    f"{100 * rec['e_mode2']:+.0f} % on {rec['mode2_surface']} | masked "
                    f"{100 * rec['masked_share']:.0f} % | {rec['surfaces_valid']}",
                    transform=row[0].transAxes, fontsize=7, va="bottom")
    fig.subplots_adjust(left=0.02, right=0.92, top=1 - 0.5 / fig.get_figheight(), hspace=0.5, wspace=0.2)
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-SPAN, SPAN), cmap), cax=fig.add_axes([0.94, 0.3, 0.01, 0.4]),
                 label="log depth - log true depth")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default="gt_maxmix")
    ap.add_argument("--modes", nargs="+", default=["sparse", "dense"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask", type=Path, help="skyseg.h5 the runs used; default <cache_dir>/<scene>/skyseg.h5 when "
                    "the config keeps the sky mask and the experiment does not set NO_MASKS=1")
    args = ap.parse_args()

    from mpsfm.data_proc.replica import ReplicaDataset, ReplicaParser

    exp = parse_experiment(REPO / "experiments" / f"{args.experiment}.sh")
    config = next(c for c in exp["CONFIGS"] if Path(c).stem == args.config)
    radius, sky = run_settings(config)
    sky = args.mask is not None or (sky and exp.get("NO_MASKS", "0") != "1")
    recs, one_mode, maps = [], Counter(), {}
    for scene_name in exp["SCENES"]:
        parser = ReplicaParser(scene_name)
        mask_path = None
        if sky:
            mask_path = args.mask or ReplicaDataset.default_cache_dir / scene_name / "skyseg.h5"
            if not mask_path.exists():
                raise SystemExit(f"{config} uses the sky mask; {mask_path} not found (pass --mask)")
        for mode in args.modes:
            testsets = read_yaml(ReplicaDataset.testsets / scene_name / f"{mode}.yaml") or {}
            for set_id, imids in testsets.items():
                run_dir = ReplicaDataset.default_exp_dir / "reconstruction" / mode / scene_name / str(set_id)
                r, n1, mp = inspect_run(mode, scene_name, set_id, imids, run_dir / f"{args.config}_r0", parser,
                                        mask_path, radius)
                recs += r
                one_mode[mode] += n1
                maps.update({(mode, scene_name, k): v for k, v in mp.items()})
    args.out.mkdir(parents=True, exist_ok=True)
    keys = list(recs[0]) if recs else []
    write_csv(args.out / "keypoints.csv", keys, [[r[k] for k in keys] for r in recs])

    print(f"{config}, repeat 0; patch: disk of radius {radius} cells of the internal map (scale "
          f"{NORMSCALE}/max(w, h)); sky mask {'on: ' + str(mask_path) if sky else 'off'}")
    print("cause precedence: " + " > ".join(CAUSE_TEXT[c] for c in CAUSES))
    rows = []
    for mode in args.modes:
        sel = [r for r in recs if r["mode"] == mode]
        edge = [r for r in sel if r["edge"]]
        print(f"\n{mode}: {len(sel)} wrong reads with two modes off the truth, {one_mode[mode]} wrong reads with one "
              f"mode")
        for c in CAUSES:
            n, ne = sum(r["cause"] == c for r in sel), sum(r["cause"] == c for r in edge)
            best = [r["best_dist"] for r in sel if r["cause"] == c]
            rows.append([c, mode, n, f"{n / max(len(sel), 1):.4f}", ne, f"{ne / max(len(edge), 1):.4f}"])
            print(f"  {CAUSE_TEXT[c]:48s} {n:5d} {100 * n / max(len(sel), 1):5.1f} %  edge {ne:5d} "
                  f"{100 * ne / max(len(edge), 1):5.1f} %  median best-candidate distance "
                  f"{100 * np.median(best) if best else np.nan:.1f} %")
        print("  conditions (not exclusive): " + ", ".join(
            f"{c} {100 * np.mean([r[f'cond_{c}'] for r in sel]) if sel else 0:.1f} %" for c in CAUSES[:-1]))
    write_csv(args.out / "causes.csv", ["cause", "mode", "n", "share", "n_edge", "share_edge"], rows)

    rng = np.random.default_rng(args.seed)
    by_cause = defaultdict(list)
    for r in recs:
        by_cause[r["cause"]].append(r)
    alloc = allocate({c: len(v) for c, v in by_cause.items()}, args.n, rng)
    picked = [by_cause[c][k] for c in CAUSES if c in alloc for k in
              sorted(rng.choice(len(by_cause[c]), alloc[c], replace=False))]
    write_csv(args.out / "examples.csv", keys, [[r[k] for k in keys] for r in picked])
    for s in range(0, len(picked), PER_SHEET):
        chunk = picked[s: s + PER_SHEET]
        sheet([(r, maps[(r["mode"], r["scene"], r["imid"])], radius) for r in chunk],
              args.out / f"sheet_{s // PER_SHEET:02d}.png")
    print(f"\n{len(picked)} examples on {-(-len(picked) // PER_SHEET)} sheets in {args.out}")


if __name__ == "__main__":
    main()
