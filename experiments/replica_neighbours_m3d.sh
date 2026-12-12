# Replica room0 and office3, five sets of six neighbouring frames at about 1 deg of parallax
# (scripts/prep_neighbour_sets_replica.py): the arms of replica_neighbours.sh with the Metric3D prior.
DATASET=replica
SCENES=(room0 office3)
MODES=(neighbours)
CONFIGS=(thesis/colmap thesis/unimodal_robust thesis/masked thesis/maxmix_free_lift thesis/maxmix_robust_free_lift)
REPEATS=3
DIAG=1
# indoor scenes: no sky
NO_MASKS=1
