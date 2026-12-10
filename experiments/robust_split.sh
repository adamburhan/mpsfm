# Robust loss and scale filter taken apart on the Replica check: none, Cauchy only, filter only, both, for both factors.
# The none and both arms exist from replica_check and are skipped.
DATASET=replica
SCENES=(office3 room0)
MODES=(sparse dense)
CONFIGS=(thesis/unimodal thesis/unimodal_cauchy thesis/unimodal_filter thesis/unimodal_robust
    thesis/maxmix thesis/maxmix_cauchy thesis/maxmix_filter thesis/maxmix_robust
    thesis/gt_unimodal thesis/gt_unimodal_cauchy thesis/gt_unimodal_filter thesis/gt_unimodal_robust
    thesis/gt_maxmix thesis/gt_maxmix_cauchy thesis/gt_maxmix_filter thesis/gt_maxmix_robust)
REPEATS=3
DIAG=1
