"""AlohaMini tasks for EmbodiChain."""

from importlib import import_module

from alohamini.simulation.embodichain import activate_sdk
from alohamini.simulation.tasks import EMBODICHAIN_TASKS

activate_sdk()

TASKS = EMBODICHAIN_TASKS
SORT_REGIMES = (
    "same_side_pair",
    "multi_round",
    "single_side",
    "handover_r2l",
    "handover_l2r",
    "single_cross",
    "crossed_swap",
)
PRINTED_TASKS = {
    "tangram": ".tangram",
    "color-sort": ".color_sort",
    "mug-tree": ".mug_tree",
}


def printed_task(task):
    return import_module(PRINTED_TASKS[task], __name__)
