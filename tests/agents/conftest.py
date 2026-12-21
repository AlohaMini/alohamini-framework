"""Run harness integrations when the pinned Fast-RUA source is available."""

import pytest


@pytest.fixture(scope="session", autouse=True)
def harness_path():
    from alohamini.agents.fast_rua import load_harness, source_root

    if (source_root() / "harness/src/rua_harness").is_dir():
        load_harness()
