# Chapter 1 main table, one more row: the final method in the robust configuration (unpinned max-mixture with the lift,
# robust loss and scale filter) on the scenes and splits of main_table.sh.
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
CONFIGS=(thesis/maxmix_robust_free_lift)
REPEATS=3
