# Edge-share check, share 0.00 of edge tracks: room0 and office3 x three draws, true-depth arms.
DATASET=replica
SCENES=(room0_p000_s0 room0_p000_s1 room0_p000_s2 office3_p000_s0 office3_p000_s1 office3_p000_s2)
MODES=(sparse)
CONFIGS=(thesis/gt_unimodal thesis/gt_unimodal_robust thesis/gt_maxmix thesis/gt_maxmix_robust thesis/gt_masked thesis/gt_masked_robust
    thesis/gt_unimodal_cauchy thesis/gt_unimodal_filter thesis/gt_maxmix_cauchy thesis/gt_maxmix_filter)
REPEATS=3
DIAG=1
