"""Write TUM sensor depth into the extraction cache as the cache-only 'sensordepth' depth prior
(<cache_dir>/<scene>/sensordepth.h5), for the sensor-depth BA arms (extractors.depth: sensordepth).

Covers the union of frames over each scene's testset yamls. depth is metres (0 = missing), valid = depth > 0 and
depth_variance = sigma_z(z)^2 + (REL_SIGMA z)^2. sigma_z is the Kinect axial noise model of Nguyen, Izadi and Lovell,
"Modeling Kinect Sensor Noise for Improved 3D Reconstruction and Tracking", 3DIMPVT 2012, eq. 3:
sigma_z = 0.0012 + 0.0019 (z - 0.4)^2 m (fitted on a flat target for 0.5 to 2.75 m and 10 to 60 degrees). REL_SIGMA
is what that model leaves out (registration to the colour image, timing): clean reads of one feature from two views
of this sequence, moved with the true poses, differ with a per-read sigma of 0.45 to 0.66 % between 0.5 and 3 m
against the model's 0.19 to 0.40 %, an excess of 0.40 to 0.56 % in quadrature, measured before any reconstruction
was run. Missing pixels get the variance at z = 0; Depth._init marks them invalid anyway.

Run inside the container (needs pycolmap for the scene parsers):
  python scripts/write_sensor_depth_tum.py            # all scenes, all modes
  python scripts/write_sensor_depth_tum.py -s fr3_long_office -m smoke
"""

import sys
from argparse import ArgumentParser
from pathlib import Path

import h5py
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mpsfm.data_proc.tum import TUMDataset, TUMParser


REL_SIGMA = 0.005  # relative error on top of the axial noise model


def sigma_z(z):
    """Kinect axial noise in metres (Nguyen, Izadi, Lovell 2012, eq. 3)."""
    return 0.0012 + 0.0019 * (z - 0.4) ** 2


def main():
    parser = ArgumentParser()
    parser.add_argument("-s", "--scenes", nargs="+", help="Subset of scenes (default: all with testsets)")
    parser.add_argument("-m", "--mode", help="Only frames from this testset yaml (default: union of all modes)")
    parser.add_argument("-o", "--overwrite", action="store_true")
    args = parser.parse_args()

    for scene in args.scenes or TUMDataset.scenes:
        testset_dir = TUMDataset.testsets / scene
        yamls = [testset_dir / f"{args.mode}.yaml"] if args.mode else sorted(testset_dir.glob("*.yaml"))
        imids = set()
        for y in yamls:
            with open(y) as f:
                for window in yaml.safe_load(f).values():
                    imids.update(window)

        scene_parser = TUMParser(scene)
        out_dir = TUMDataset.default_cache_dir / scene
        out_dir.mkdir(parents=True, exist_ok=True)
        n_written = 0
        with h5py.File(out_dir / "sensordepth.h5", "a", libver="latest") as fd:
            for imid in sorted(imids):
                name = Path(scene_parser.image_name(imid)).name
                if name in fd:
                    if not args.overwrite:
                        continue
                    del fd[name]
                depth = scene_parser.sensor_depth(imid).astype(np.float32)
                grp = fd.create_group(name)
                grp.create_dataset("depth", data=depth)
                grp.create_dataset("depth_variance", data=sigma_z(depth) ** 2 + (REL_SIGMA * depth) ** 2)
                grp.create_dataset("valid", data=depth > 0)
                n_written += 1
        print(f"{scene}: {n_written}/{len(imids)} frames written to {out_dir / 'sensordepth.h5'}")


if __name__ == "__main__":
    main()
