import pytest
from alohamini_mujoco.runtime.model import ModelProfile, build_model


@pytest.fixture(scope="session")
def robot():
    return build_model(
        profile=ModelProfile(initial_positions={"vertical_move": 0.2})
    )


@pytest.fixture(scope="session")
def studio_robot():
    return build_model(profile=ModelProfile(appearance="studio"))
