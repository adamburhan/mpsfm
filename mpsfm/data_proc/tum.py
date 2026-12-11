"""TUM RGB-D dataset and parser for MP-SfM pipeline."""

import json

import numpy as np
import torch
from PIL import Image

from mpsfm.vars import gvars, lvars

from .basedataset import BaseDataset, BaseDatasetParser


class TUMDataset(BaseDataset, torch.utils.data.Dataset):
    """Dataset class for TUM RGB-D sequences."""

    data_dir = lvars.TUM_DATA_DIR
    default_exp_dir = lvars.TUM_EXP_DIR
    default_cache_dir = lvars.TUM_CACHE_DIR
    testsets = gvars.TESTSETS_DIR / "tum"
    scenes = [el.name for el in testsets.iterdir()] if testsets.exists() else []


class TUMParser(BaseDatasetParser):
    """Parser for TUM scenes prepared by mpsfm/data_proc/prepare/tum.py."""

    dataset = TUMDataset

    def __init__(self, scene=None, *args, **kwargs):
        super().__init__(scene, *args, **kwargs)
        with open(self.dataset.data_dir / self.scene / "meta.json") as f:
            self.meta = json.load(f)

    def sensor_depth(self, imid):
        """Sensor depth of the frame associated with the image: metres (float64), 0 = missing."""
        path = self.dataset.data_dir / self.scene / "depth" / self.meta["depth"][self.image_name(imid)]
        arr = np.array(Image.open(path))
        # Pillow reads 16-bit PNGs as uint16 or int32 (mode 'I') depending on version
        assert arr.dtype in (np.uint16, np.int32), f"{path.name}: expected 16-bit PNG, got {arr.dtype}"
        return arr.astype(np.float64) / self.meta["depth_factor"]
