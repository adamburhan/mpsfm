# Shifted true depth on the sparse edge-share scenes, share 0.75 of edge tracks: room0 and office3 x three draws; true
# depth and true depth with near surfaces grown or shrunk by 4 px. The unshifted arms exist from edge_p075.
DATASET=replica
SCENES=(room0_p075_s0 room0_p075_s1 room0_p075_s2 office3_p075_s0 office3_p075_s1 office3_p075_s2)
MODES=(sparse)
CONFIGS=(thesis/gt_unimodal_robust thesis/gt_masked_robust thesis/gt_maxmix_robust thesis/gt_maxmix_robust_lift
    thesis/gt_unimodal_robust_grow4 thesis/gt_masked_robust_grow4 thesis/gt_maxmix_robust_grow4
    thesis/gt_maxmix_robust_lift_grow4
    thesis/gt_unimodal_robust_shrink4 thesis/gt_masked_robust_shrink4 thesis/gt_maxmix_robust_shrink4
    thesis/gt_maxmix_robust_lift_shrink4)
REPEATS=3
DIAG=1
