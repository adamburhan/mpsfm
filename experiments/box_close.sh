# Box scene with cameras 0.01 m apart (low parallax): every arm with true depth and with monocular depth as the prior.
DATASET=replica
SCENES=(boxes_close)
MODES=(near6 sparse dense)
CONFIGS=(thesis/colmap
    thesis/gt_unimodal thesis/gt_masked thesis/gt_maxmix thesis/gt_maxmix_lift
    thesis/gt_unimodal_robust thesis/gt_masked_robust thesis/gt_maxmix_robust thesis/gt_maxmix_robust_lift
    thesis/gt_maxmix_free thesis/gt_maxmix_robust_free
    thesis/gt_maxmix_free_lift thesis/gt_maxmix_robust_free_lift
    thesis/unimodal thesis/masked thesis/maxmix thesis/maxmix_lift
    thesis/unimodal_robust thesis/masked_robust thesis/maxmix_robust thesis/maxmix_robust_lift
    thesis/maxmix_free thesis/maxmix_robust_free
    thesis/maxmix_free_lift thesis/maxmix_robust_free_lift)
REPEATS=3
DIAG=1
# no sky in the scene: the sky mask takes the plain wall for sky
NO_MASKS=1
