"""Shifted-depth report of the edge_dense_shift experiment: per (shift, arm) and the max-mixture gain per shift.

Usage: python scripts/report_shift.py --pose <exp>_runs.csv --geometry <exp>_geometry.csv --labels <exp>_labels.csv
           --cameras <cameras csv>
(the runs csv from scripts/table.py, geometry and labels from scripts/analyze_replica.py, cameras from
scripts/analyze_cameras_replica.py <exp>). Standard library only.

An arm's shift is its config suffix (_grow4, _shrink4, none). Per (shift, arm): pose AUC at 1 deg (mean over scenes x
repeats, a missing run counting 0 as in scripts/table.py; the std over repeats of the per-repeat mean over scenes;
the mean over repeats per scene), median over runs of the median camera position error as % of the set's frame
spacing, mean over runs of the median depth error of misread and of correctly read keypoints, misread share of the
prior group (mean over scenes), and mean over runs of the shares with two modes and selected right. Then per shift,
max-mixture robust and its lift version minus unimodal robust at 1 deg: the mean difference, the same in units of
the repeat std (root mean square of the two arms' repeat stds), and the number of scenes where it is positive.
"""

import argparse
import csv
import statistics
from collections import defaultdict

SHIFTS = ["_grow4", "_shrink4"]
BASE, TWO = "gt_unimodal_robust", ["gt_maxmix_robust", "gt_maxmix_robust_lift"]


LEAD = 2.0  # points at 1 degree

def split(stem):
    """(shift, arm) of a config stem; shift "none" for the true depth."""
    for s in SHIFTS:
        if stem.endswith(s):
            return s[1:], stem[: -len(s)]
    return "none", stem


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def mean(vals):
    vals = [float(v) for v in vals if v not in ("", None)]
    return statistics.mean(vals) if vals else None


def median(vals):
    vals = [float(v) for v in vals if v not in ("", None)]
    return statistics.median(vals) if vals else None


def fmt(x, digits=4):
    return "" if x is None else f"{x:.{digits}f}"


def pose_stats(rows):
    """AUC@1 of one (shift, arm): mean, repeat std, per-scene means; rows from the runs csv (one set per scene)."""
    auc = [float(r["AUC-max@1"]) if r["status"] == "ok" else 0.0 for r in rows]
    by_rep, by_scene = defaultdict(list), defaultdict(list)
    for r, a in zip(rows, auc):
        by_rep[r["repeat"]].append(a)
        by_scene[r["scene"]].append(a)
    rep = [statistics.mean(v) for v in by_rep.values()]
    return {
        "mean": statistics.mean(auc), "std": statistics.stdev(rep) if len(rep) > 1 else None,
        "scenes": {s: statistics.mean(v) for s, v in by_scene.items()},
        "missing": sum(r["status"] != "ok" for r in rows),
    }


def main():
    ap = argparse.ArgumentParser()
    for name in ("pose", "geometry", "labels", "cameras"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    pose, geometry, labels, cameras = (read(p) for p in (args.pose, args.geometry, args.labels, args.cameras))

    keys = list(dict.fromkeys(split(r["config"]) for r in pose))
    keys.sort(key=lambda k: (["none"] + [s[1:] for s in SHIFTS]).index(k[0]))
    scenes = list(dict.fromkeys(r["scene"] for r in pose))
    stats = {k: pose_stats([r for r in pose if split(r["config"]) == k]) for k in keys}

    print("misread share per shift")
    for shift in dict.fromkeys(k[0] for k in keys):
        group = "misread_share_gtdepth" + ("" if shift == "none" else "_" + shift)
        print(shift, fmt(mean(r.get(group) for r in labels)), "per scene", " ".join(fmt(r.get(group)) or "-" for r in labels))
    print()
    header = ["shift", "arm", "auc1_mean", "auc1_repeat_std", "missing"] + [f"auc1_{s}" for s in scenes]
    header += ["cam_err_median_pct_spacing", "err_median_misread", "err_median_read_ok", "misread_share"]
    header += ["share_two_modes", "share_selected_right"]
    print(" ".join(header))
    for shift, arm in keys:
        st = stats[(shift, arm)]
        geo = [r for r in geometry if split(r["config"]) == (shift, arm)]
        group = "misread_share_gtdepth" + ("" if shift == "none" else "_" + shift)
        row = [shift, arm, fmt(st["mean"], 2), fmt(st["std"], 2), st["missing"]]
        row += [fmt(st["scenes"].get(s), 2) for s in scenes]
        row += [fmt(median(r["pos_err_median_pct_spacing"] for r in cameras if split(r["arm"]) == (shift, arm)), 2)]
        row += [fmt(mean(r["err_median"] for r in geo if r["subset"] == sub)) for sub in ("misread", "read_ok")]
        row += [fmt(mean(r.get(group) for r in labels))]
        row += [fmt(mean(r[c] for r in geo if r["subset"] == "all")) for c in header[-2:]]
        print(" ".join(str(v) if v != "" else "-" for v in row))

    print("\nshift arm minus_unimodal_robust_auc1 in_repeat_std scenes_positive")
    for shift in dict.fromkeys(k[0] for k in keys):
        base = stats.get((shift, BASE))
        for two in TWO:
            other = stats.get((shift, two))
            if base is None or other is None:
                continue
            diff = other["mean"] - base["mean"]
            std = None if None in (base["std"], other["std"]) else ((base["std"] ** 2 + other["std"] ** 2) / 2) ** 0.5
            units = diff / std if std else None
            both = [s for s in scenes if s in base["scenes"] and s in other["scenes"]]
            pos = sum(other["scenes"][s] > base["scenes"][s] for s in both)
            print(f"{shift} {two} {diff:.2f} {fmt(units, 2) or '-'} {pos}/{len(both)}")

    # the rule fixed before the runs: ahead of unimodal robust in every scene, and a lead at least LEAD points larger
    # than the lead without a shift
    print(f"\nshift arm lead lead_minus_lead_at_none scenes_ahead rule(all scenes ahead and lead gain >= {LEAD})")
    for shift in [s for s in dict.fromkeys(k[0] for k in keys) if s != "none"]:
        for two in TWO:
            a, b = stats.get((shift, two)), stats.get((shift, BASE))
            a0, b0 = stats.get(("none", two)), stats.get(("none", BASE))
            if None in (a, b, a0, b0):
                continue
            lead, gain = a["mean"] - b["mean"], (a["mean"] - b["mean"]) - (a0["mean"] - b0["mean"])
            both = [s for s in scenes if s in a["scenes"] and s in b["scenes"]]
            ahead = sum(a["scenes"][s] > b["scenes"][s] for s in both)
            met = ahead == len(both) and gain >= LEAD
            print(f"{shift} {two} {lead:.2f} {gain:+.2f} {ahead}/{len(both)} {'met' if met else 'not met'}")


if __name__ == "__main__":
    main()
