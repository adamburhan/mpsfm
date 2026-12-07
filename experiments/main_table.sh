# Chapter 1 main table: one or two depth modes, with and without robust loss.
DATASET=eth3d
SCENES=(
    botanical_garden
    boulders
    bridge
    courtyard
    delivery_area
    door
    electro
    exhibition_hall
    facade
    kicker
    lecture_room
    living_room
    lounge
    meadow
    observatory
    office
    old_computer
    pipes
    playground
    relief
    relief_2
    statue
    terrace
    terrains
)
MODES=(minimal leq5 leq10 leq30 all)
CONFIGS=(thesis/colmap thesis/unimodal thesis/unimodal_robust thesis/masked thesis/masked_robust
    thesis/maxmix thesis/maxmix_robust)
REPEATS=3
