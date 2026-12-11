from mpsfm.data_proc.tum import TUMDataset, TUMParser

from .basetest import BaseTest


class TUMTest(BaseTest):
    """TUM Test class for evaluating reconstruction performance on TUM RGB-D frame sets."""

    dataset = TUMDataset
    parser = TUMParser

    def _auto_download(self):
        raise RuntimeError(
            "TUM cannot be auto-downloaded. Prepare it with "
            "mpsfm/data_proc/prepare/tum.py on the machine holding the raw sequence, "
            f"then place data under {self.dataset.data_dir} and testsets under {self.dataset.testsets}."
        )
