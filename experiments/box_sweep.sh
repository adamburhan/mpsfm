# Box scene at three parallaxes (cameras 0.07 and 0.01 m apart; six consecutive frames, every second, every fourth):
# colmap, unimodal robust, masked and unpinned max-mixture with the lift (plain and robust), true depth as the prior.
DATASET=replica
SCENES=(boxes boxes_close)
MODES=(near6 stride2 sparse)
CONFIGS=(thesis/colmap thesis/gt_unimodal_robust thesis/gt_masked thesis/gt_maxmix_free_lift
    thesis/gt_maxmix_robust_free_lift)
REPEATS=3
DIAG=1
# no sky in the scene: the sky mask takes the plain wall for sky
NO_MASKS=1
