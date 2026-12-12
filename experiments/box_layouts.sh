# Box scene with four drawn layouts (make_box_scene.py --layout 1..4, cameras 0.01 m apart), six consecutive frames:
# colmap, unimodal robust, masked and unpinned max-mixture with the lift (plain and robust), true depth as the prior.
DATASET=replica
SCENES=(boxes_close_l1 boxes_close_l2 boxes_close_l3 boxes_close_l4)
MODES=(near6)
CONFIGS=(thesis/colmap thesis/gt_unimodal_robust thesis/gt_masked thesis/gt_maxmix_free_lift
    thesis/gt_maxmix_robust_free_lift)
REPEATS=3
DIAG=1
# no sky in the scene: the sky mask takes the plain wall for sky
NO_MASKS=1
