# Box scene smoke test: the sparse set, no depth and one true-depth arm, one repeat.
DATASET=replica
SCENES=(boxes)
MODES=(sparse)
CONFIGS=(thesis/colmap thesis/gt_maxmix_robust_lift)
REPEATS=1
DIAG=1
NO_MASKS=1 # no sky: the sky mask takes the plain wall for sky
