# TUM RGB-D fr3 long office household: the sensor depth as the prior, every depth arm, and COLMAP.
DATASET=tum
SCENES=(fr3_long_office)
MODES=(s10 s05)
CONFIGS=(thesis/colmap thesis/sensor_unimodal thesis/sensor_unimodal_robust thesis/sensor_masked
    thesis/sensor_masked_robust thesis/sensor_maxmix thesis/sensor_maxmix_robust
    thesis/sensor_maxmix_holes thesis/sensor_maxmix_holes_robust)
REPEATS=3
DIAG=1
