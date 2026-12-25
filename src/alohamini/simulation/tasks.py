"""Task names and instructions shared by the simulator and training launchers."""

EMBODICHAIN_TASKS = {
    "reach": "Move the right gripper above the blue block.",
    "push": "Push the blue block onto the orange square with the right gripper.",
    "tangram": (
        "Place the green module in the right circular slot, the orange module in the middle "
        "pentagonal slot, then the purple module in the left square slot."
    ),
    "color-sort": "Put each loose block in the basket with the matching color block.",
    "mug-tree": (
        "Grasp the red mug, raise the lift as needed, and hang its handle onto a peg on the "
        "mug tree."
    ),
}
