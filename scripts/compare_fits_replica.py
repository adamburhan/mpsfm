"""Offline comparison of the em and components mixture fits on the true-depth runs of a Replica experiment.

Usage (inside the container): python scripts/compare_fits_replica.py <experiment> --out <dir>

Observations, misread flags and the track truth come from gt_maxmix_r0. Each fit is redone by building the
mapper without mapping; with the true-depth prior its modes are in metres, the unit of the truth.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from analyze_replica import LOG_THRESH, analyze_run, concat, share, write_csv  # noqa: E402
from table import parse_experiment  # noqa: E402

FITS = ["em", "components"]
REPEAT = 0


def fit_flags(modes, z_trk):
    """Per observation: the fit has two modes; the truth is within LOG_THRESH of either mode."""
    lm = np.log(modes.clip(1e-6, None))
    has_two = np.abs(lm[:, 1] - lm[:, 0]) > 1e-9
    truth_in = np.abs(lm - np.log(z_trk)[:, None]).min(axis=1) < LOG_THRESH
    return has_two, truth_in


def summary_row(head, misread, has_two, truth_in):
    ok = ~misread
    row = head + [int(misread.sum()), share(has_two, misread), share(truth_in, misread)]
    row += [share(truth_in, misread & has_two), int(ok.sum()), share(has_two, ok), share(truth_in, ok)]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # mpsfm imports after numpy: pycolmap loaded first makes matplotlib's ft2font abort
    from mpsfm.data_proc.replica import ReplicaDataset, ReplicaParser
    from mpsfm.sfm.mapper import MpsfmMapper
    from mpsfm.utils.tools import load_cfg
    from mpsfm.vars import gvars

    exp = parse_experiment(REPO / "experiments" / f"{args.experiment}.sh")
    rows, pooled = [], defaultdict(list)
    for scene in exp["SCENES"]:
        parser = ReplicaParser(scene)
        for mode in exp["MODES"]:
            path = ReplicaDataset.testsets / scene / f"{mode}.yaml"
            if not path.exists():
                continue
            with open(path) as f:
                testsets = yaml.safe_load(f)
            run_root = ReplicaDataset.default_exp_dir / "reconstruction" / mode / scene
            per_set = [
                analyze_run(run_root / str(s) / f"gt_maxmix_r{REPEAT}", s, ims, parser, defaultdict(int))
                for s, ims in testsets.items()
            ]
            per_set = [o for o in per_set if o is not None]
            if not per_set:
                print(f"{scene} {mode}: gt_maxmix_r{REPEAT} missing, skipped")
                continue
            obs = concat(per_set)
            ref_imids = sorted({i for ims in testsets.values() for i in ims})

            for fit in FITS:
                conf = load_cfg(gvars.SFM_CONFIG_DIR / "thesis/gt_maxmix.yaml", return_name=False)
                conf.verbose = 0
                conf.extract = []
                conf.reconstruction.image.depth.mixture_method = fit
                MpsfmMapper.freeze_conf = False
                mapper = MpsfmMapper(
                    conf=conf,
                    references=[parser.rec.images[i].name for i in ref_imids],
                    cache_dir=parser.dataset.default_cache_dir / scene,
                    sfm_outputs_dir=args.out / "sfm_tmp" / f"{scene}_{mode}_{fit}",
                    scene_parser=parser,
                    ref_imids=ref_imids,
                )
                images = mapper.mpsfm_rec.images
                for imid in sorted({k[1] for k in obs["key"]}):
                    if images[imid].name != parser.image_name(imid):
                        sys.exit(f"{scene} {mode} {imid}: mapper image {images[imid].name} is not the parser's")
                if fit == "components":
                    no_mask = [i for i, im in images.items() if getattr(im.depth, "continuity_mask", None) is None]
                    if no_mask:
                        sys.exit(f"{scene} {mode}: no continuity mask for {no_mask}; components fell back to em")
                modes = np.array([images[k[1]].depth.mixture["modes"][k[2]] for k in obs["key"]])
                has_two, truth_in = fit_flags(modes, obs["z_trk"])
                if fit == "em":
                    bad = int((has_two != obs["two_modes"]).sum())
                    if bad:
                        sys.exit(
                            f"{scene} {mode}: em mapper and gt_maxmix run disagree on two modes for "
                            f"{bad}/{len(has_two)} observations; ids or config do not line up"
                        )
                rows.append(summary_row([scene, mode, fit], obs["misread"], has_two, truth_in))
                pooled[(mode, fit)].append((obs["misread"], has_two, truth_in))

    header = ["scene", "mode", "fit", "n_misread", "misread_two_modes", "misread_truth_in", "misread_two_truth_in"]
    header += ["n_read_ok", "read_ok_two_modes", "read_ok_truth_in"]
    pooled_rows = [
        summary_row(["all", mode, fit], *(np.concatenate(a) for a in zip(*pooled[(mode, fit)])))
        for mode in exp["MODES"]
        for fit in FITS
        if pooled[(mode, fit)]
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / f"{args.experiment}_fits.csv", header, rows + pooled_rows)
    print(" ".join(header))
    for row in pooled_rows:
        print(" ".join(str(v) for v in row))


if __name__ == "__main__":
    main()
