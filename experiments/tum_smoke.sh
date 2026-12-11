# TUM RGB-D smoke test: two frame sets, the sensor depth as the prior, unimodal and max-mixture.
DATASET=tum
SCENES=(fr3_long_office)
MODES=(smoke)
CONFIGS=(thesis/sensor_unimodal thesis/sensor_maxmix)
REPEATS=1
DIAG=1
