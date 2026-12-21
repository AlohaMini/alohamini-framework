"""Task names and instructions shared by the simulator and training launchers."""

EMBODICHAIN_TASKS = {
    "reach": "Move the right gripper above the blue block.",
    "push": "Push the blue block onto the orange square with the right gripper.",
    "tangram": (
        "Place the green module in the right circular slot, the orange module in the middle "
        "pentagonal slot, then the purple module in the left square slot."
    ),
    "color-sort": "Put each loose block in the basket with the matching color block.",
    "color-sort-handover": (
        "Sort both loose bars into the matching baskets simultaneously. "
        "Use the right arm to place the green wedge on the centre of the table, "
        "then the left arm to put it in the green basket."
    ),
}
