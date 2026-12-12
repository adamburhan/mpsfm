# Replica room0 and office3, five sets of six neighbouring frames at about 1 deg of parallax
# (scripts/prep_neighbour_sets_replica.py): colmap, unimodal robust, masked and unpinned max-mixture with the lift, true
# depth as the prior.
DATASET=replica
SCENES=(room0 office3)
MODES=(neighbours)
CONFIGS=(thesis/colmap thesis/gt_unimodal_robust thesis/gt_masked thesis/gt_maxmix_free_lift
    thesis/gt_maxmix_robust_free_lift)
REPEATS=3
DIAG=1
# indoor scenes: no sky
NO_MASKS=1
