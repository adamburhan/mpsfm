# Smoke test of the launch chain: one small scene, two modes, every arm once. Run it on a scene with no cache.
DATASET=eth3d
SCENES=(pipes)
MODES=(minimal all)
CONFIGS=(thesis/unimodal thesis/unimodal_robust thesis/maxmix thesis/maxmix_robust)
REPEATS=1
