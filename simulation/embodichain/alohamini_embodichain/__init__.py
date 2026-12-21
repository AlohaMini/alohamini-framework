"""AlohaMini tasks for EmbodiChain."""

from importlib import import_module

from alohamini.simulation.embodichain import activate_sdk

activate_sdk()

TASKS = {
    "reach": "Move the right gripper above the blue block.",
    "push": "Push the blue block onto the orange square with the right gripper.",
    "tangram": (
        "Place the green module in the right circular slot, the orange module in the middle "
        "pentagonal slot, then the purple module in the left square slot."
    ),
    "color-sort": "Put each loose block in the basket with the matching color block.",
    "mug-tree": "Hang the red mug and the blue mug onto the pegs of the mug tree.",
}

PRINTED_TASKS = {"tangram": ".tangram", "color-sort": ".color_sort", "mug-tree": ".mug_tree"}


def printed_task(task):
    return import_module(PRINTED_TASKS[task], __name__)
