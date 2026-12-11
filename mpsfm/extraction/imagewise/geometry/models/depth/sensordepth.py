"""Cache-only sensor-depth "extractor" for the TUM RGB-D experiments: the per-scene sensordepth.h5 must be
pre-populated (scripts/write_sensor_depth_tum.py), after which extraction finds every image cached and never
instantiates this model. It exists only to fail loudly if the cache is incomplete."""

from mpsfm.extraction.base_model import BaseModel


class SensorDepth(BaseModel):
    """Placeholder model; sensordepth priors are never extracted at runtime."""

    default_conf = {"require_download": False}

    def _init(self, conf):
        raise RuntimeError(
            "sensordepth is cache-only: images are missing from <cache_dir>/<scene>/sensordepth.h5. "
            "Pre-populate it with scripts/write_sensor_depth_tum.py before running."
        )

    def _forward(self, data):
        raise NotImplementedError
