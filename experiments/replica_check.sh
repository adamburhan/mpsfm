# Replica check, all keypoints: monocular and true depth as the prior, every arm.
DATASET=replica
SCENES=(office3 room0)
MODES=(sparse dense)
CONFIGS=(thesis/unimodal thesis/unimodal_robust thesis/maxmix thesis/maxmix_robust
    thesis/gt_unimodal thesis/gt_unimodal_robust thesis/gt_maxmix thesis/gt_maxmix_robust)
REPEATS=3
DIAG=1
