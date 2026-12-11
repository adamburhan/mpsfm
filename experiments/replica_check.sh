# Replica check, all keypoints: monocular and true depth as the prior, every arm.
DATASET=replica
SCENES=(office3 room0)
MODES=(sparse dense)
CONFIGS=(thesis/unimodal thesis/unimodal_robust thesis/maxmix thesis/maxmix_robust
    thesis/gt_unimodal thesis/gt_unimodal_robust thesis/gt_maxmix thesis/gt_maxmix_robust
    thesis/masked thesis/masked_robust thesis/gt_masked thesis/gt_masked_robust
    thesis/unimodal_cauchy thesis/unimodal_filter thesis/gt_unimodal_cauchy thesis/gt_unimodal_filter
    thesis/gt_maxmix_lift thesis/gt_maxmix_robust_lift)
REPEATS=3
DIAG=1
