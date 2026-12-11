# Lift check: the lift_best_candidate code with the flag off must reproduce gt_maxmix and gt_maxmix_robust.
DATASET=replica
SCENES=(room0 office3)
MODES=(sparse)
CONFIGS=(thesis/gt_maxmix_nolift thesis/gt_maxmix_robust_nolift)
REPEATS=3
DIAG=1
