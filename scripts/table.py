"""Per-run and per-(config, mode) tables of an experiment's results.

Usage: scripts/table.py <experiment> --root <local_dir> --out <out_dir> [--allow-mixed-commits]
Standard library and PyYAML only, so it runs without the pipeline installed.
"""

import argparse
import bisect
import csv
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
THRESHOLDS = [1, 5, 20]  # AggregateRelativePose.default_conf
KINDS = ["max", "R", "t"]


def parse_experiment(path):
    """NAME=value and NAME=( ... ) assignments; anything else is an error."""
    text = "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("#"))
    token = re.compile(r"\s*(?:(\w+)=\(([^()#]*)\)|(\w+)=([^\s()#]+))\s*")
    out, pos = {}, 0
    while pos < len(text):
        m = token.match(text, pos)
        if m is None or m.end() == pos:
            sys.exit(f"{path}: cannot parse near: {text[pos:pos + 40]!r}")
        if m.group(1):
            out[m.group(1)] = m.group(2).split()
        else:
            out[m.group(3)] = m.group(4)
        pos = m.end()
    for key in ["DATASET", "SCENES", "MODES", "CONFIGS", "REPEATS"]:
        if key not in out:
            sys.exit(f"{path}: {key} is not set")
    out["REPEATS"] = int(out["REPEATS"])
    return out


def cal_error_auc(errors, thresholds):
    # mirrors cal_error_auc in mpsfm/eval/sfm/relative_pose.py
    errors = [0.0] + sorted(errors)
    n = len(errors) - 1
    recall = [i / n for i in range(n + 1)]
    aucs = []
    for t in thresholds:
        last = bisect.bisect_left(errors, t)
        r = recall[:last] + [recall[last - 1]]
        e = errors[:last] + [t]
        area = sum((e[k + 1] - e[k]) * (r[k + 1] + r[k]) / 2 for k in range(len(e) - 1))
        aucs.append(round(area / t * 1e4) / 1e4)  # np.round(x, 4)
    return aucs


def read_yaml(path):
    if not path.exists():
        return None
    with open(path) as f:
        return yaml.safe_load(f)


def collect_runs(exp, root):
    runs = []
    for mode in exp["MODES"]:
        for scene in exp["SCENES"]:
            testsets = read_yaml(REPO / "local/testsets" / exp["DATASET"] / scene / f"{mode}.yaml")
            for set_id, imids in (testsets or {}).items():
                for conf in exp["CONFIGS"]:
                    for r in range(exp["REPEATS"]):
                        stem = Path(conf).stem
                        res = root / "reconstruction" / mode / scene / str(set_id) / f"{stem}_r{r}" / "results"
                        full = read_yaml(res / "full_results.yaml")
                        prov = read_yaml(res / "provenance.yaml")
                        # unreadable or unsuccessful results count as missing, as upstream
                        ok = full is not None and full.get("success", False)
                        runs.append(
                            {
                                "config": stem,
                                "mode": mode,
                                "scene": scene,
                                "set": set_id,
                                "repeat": r,
                                "n_set_images": len(imids),
                                "full": full if ok else None,
                                "commit": None if prov is None else prov.get("mpsfm_commit"),
                                "has_prov": prov is not None,
                            }
                        )
    return runs


def runs_rows(runs):
    header = ["config", "mode", "scene", "set", "repeat", "status", "num_images", "num_registered_images"]
    header += [f"AUC-{k}@{t}" for k in KINDS for t in THRESHOLDS] + ["mpsfm_commit"]
    rows = []
    for run in sorted(runs, key=lambda x: (x["config"], x["mode"], x["scene"], int(x["set"]), x["repeat"])):
        full = run["full"]
        row = [run["config"], run["mode"], run["scene"], run["set"], run["repeat"], "ok" if full else "missing"]
        if full:
            row += [full["num_images"], full["num_registered_images"]]
            row += [f"{full['results'][f'AUC-{k}@{t}'] * 100:.2f}" for k in KINDS for t in THRESHOLDS]
        else:
            row += [""] * (2 + len(KINDS) * len(THRESHOLDS))
        rows.append(row + [run["commit"] or ""])
    return header, rows


def dataset_auc(runs):
    """AggregateRelativePose.aggregate: per scene, pool the pairwise max errors of all its sets (180 for every
    ordered pair of a missing set), one AUC per scene, mean over scenes."""
    errors = {}
    for run in runs:
        pooled = errors.setdefault(run["scene"], [])
        if run["full"]:
            pooled += [e for row in run["full"]["full_results"]["max"].values() for e in row.values()]
        else:
            n = run["n_set_images"]
            pooled += [180] * (n * (n - 1))
    aucs = [cal_error_auc(e, THRESHOLDS) for e in errors.values()]
    return [statistics.mean(a[i] for a in aucs) for i in range(len(THRESHOLDS))]


def table_rows(exp, runs):
    header = ["config", "mode", "runs_ok", "registered"]
    header += [f"AUC-mmax@{t}_{s}" for t in THRESHOLDS for s in ["mean", "std"]] + ["repeats"]
    rows = []
    for conf in exp["CONFIGS"]:
        for mode in exp["MODES"]:
            sel = [x for x in runs if x["config"] == Path(conf).stem and x["mode"] == mode]
            ok = [x for x in sel if x["full"]]
            reg = sum(x["full"]["num_registered_images"] for x in ok)
            tot = sum(x["full"]["num_images"] for x in ok)
            # a repeat with no result at all is left out, as upstream skips a config without results
            per_repeat = [
                dataset_auc([x for x in sel if x["repeat"] == r])
                for r in range(exp["REPEATS"])
                if any(x["full"] for x in sel if x["repeat"] == r)
            ]
            row = [Path(conf).stem, mode, f"{len(ok)}/{len(sel)}", f"{reg}/{tot}"]
            for i in range(len(THRESHOLDS)):
                vals = [a[i] * 100 for a in per_repeat]
                row += [f"{statistics.mean(vals):.2f}" if vals else ""]
                row += [f"{statistics.stdev(vals):.2f}" if len(vals) > 1 else ""]
            rows.append(row + [len(per_repeat)])
    return header, rows


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-mixed-commits", action="store_true")
    args = parser.parse_args()

    exp = parse_experiment(REPO / "experiments" / f"{args.experiment}.sh")
    runs = collect_runs(exp, args.root)
    run_header, run_rows = runs_rows(runs)
    tab_header, tab_rows = table_rows(exp, runs)

    for conf in exp["CONFIGS"]:
        sel = [x for x in runs if x["config"] == Path(conf).stem]
        n_ok = sum(1 for x in sel if x["full"])
        print(f"{Path(conf).stem}: {n_ok} ok, {len(sel) - n_ok} missing")
    ok = [x for x in runs if x["full"]]
    commits = Counter(x["commit"] if x["has_prov"] else "<no provenance>" for x in ok)
    for commit, n in commits.most_common():
        print(f"commit {commit}: {n} ok runs")
    print()
    print(" ".join(tab_header))
    for row in tab_rows:
        print(" ".join(str(v) for v in row))

    if len(commits) > 1 and not args.allow_mixed_commits:
        print("\nmixed commits among ok runs (use --allow-mixed-commits to write the tables anyway):")
        for commit, _ in commits.most_common()[1:]:
            for x in ok:
                if (x["commit"] if x["has_prov"] else "<no provenance>") == commit:
                    print(f"  {commit}: {x['config']} {x['mode']} {x['scene']} {x['set']} r{x['repeat']}")
        sys.exit(1)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / f"{args.experiment}_runs.csv", run_header, run_rows)
    write_csv(args.out / f"{args.experiment}.csv", tab_header, tab_rows)


if __name__ == "__main__":
    main()
