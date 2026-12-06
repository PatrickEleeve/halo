"""Task-family names."""

TRAIN_FAMILIES = ("pipeline", "fanout_fanin", "layered_random", "diamond_mesh", "scarce_cap")
HELD_OUT_FAMILIES = ("long_chain", "bursty", "skill_scarce")
ALL_FAMILIES = TRAIN_FAMILIES + HELD_OUT_FAMILIES
