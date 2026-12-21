"""AlohaMini tasks for EmbodiChain."""

from importlib import import_module

from alohamini.simulation.embodichain import activate_sdk
from alohamini.simulation.tasks import EMBODICHAIN_TASKS

activate_sdk()

TASKS = EMBODICHAIN_TASKS
PRINTED_TASKS = {
    "tangram": ".tangram",
    "color-sort": ".color_sort",
    "color-sort-handover": ".color_sort_handover",
}


def printed_task(task):
    return import_module(PRINTED_TASKS[task], __name__)
