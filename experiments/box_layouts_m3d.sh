# Box scene in five layouts, six consecutive frames 0.01 m apart, monocular depth (Metric3D) as the prior:
# colmap, unimodal robust, masked and unpinned max-mixture with the lift (plain and robust).
DATASET=replica
SCENES=(boxes_close boxes_close_l1 boxes_close_l2 boxes_close_l3 boxes_close_l4)
MODES=(near6)
CONFIGS=(thesis/colmap thesis/unimodal_robust thesis/masked thesis/maxmix_free_lift
    thesis/maxmix_robust_free_lift)
REPEATS=3
DIAG=1
# no sky in the scene: the sky mask takes the plain wall for sky
NO_MASKS=1
