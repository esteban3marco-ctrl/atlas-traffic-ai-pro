"""The one observation layout shared by the simulator, the camera and the controller."""
import numpy as np

from atlas.observation import (OBSERVATION_DIM, action_to_green, build_observation)


def _measurements():
    return dict(
        queues={"N": 5, "S": 0, "E": 25, "W": 50},
        speeds={"N": 7.5, "S": 15.0, "E": 0.0, "W": 3.0},
        waits={"N": 250, "S": 0, "E": 5000, "W": 10},
        occupancy={"N": 0.5, "S": 0.0, "E": 2.0, "W": 0.1},
    )


def test_layout_and_scaling():
    obs = build_observation(**_measurements(), emergency={"E": 1.0},
                            green_index=1, seconds_in_green=30, min_green=10, max_green=60)
    assert obs.shape == (OBSERVATION_DIM,) and obs.dtype == np.float32
    assert np.allclose(obs[0:5], [0.2, 0.5, 0.5, 0.5, 0.0])     # north
    assert np.allclose(obs[10:15], [1.0, 0.0, 1.0, 1.0, 1.0])   # east: capped wait and occupancy
    assert np.allclose(obs[20:23], [0.0, 1.0, 0.0])             # east-west green
    assert obs[23] == 0.0 and np.isclose(obs[24], 0.5) and obs[25] == 1.0


def test_change_not_allowed_before_minimum_green_or_in_transition():
    early = build_observation(**_measurements(), seconds_in_green=4)
    moving = build_observation(**_measurements(), seconds_in_green=40, in_transition=True)
    assert early[25] == 0.0
    assert moving[23] == 1.0 and moving[25] == 0.0


def test_action_to_green():
    assert action_to_green(0, 1) == 1 and action_to_green(3, 0) == 0
    assert action_to_green(1, 1) == 0 and action_to_green(2, 0) == 1


def test_camera_state_uses_the_same_layout():
    from atlas.production.camera_pipeline import IntersectionState
    state = IntersectionState(
        queue_lengths={"N": 5.0}, vehicle_speeds={"N": 27.0},    # km/h
        wait_times={"N": 250.0}, densities={"N": 0.5},
        emergency_detected=True, emergency_direction="N")
    obs = state.to_observation(green_index=0, seconds_in_green=30)
    expected = build_observation(
        queues={"N": 5}, speeds={"N": 7.5}, waits={"N": 250}, occupancy={"N": 0.5},
        emergency={"N": 1}, green_index=0, seconds_in_green=30)
    assert np.allclose(obs, expected)


def test_published_model_accepts_the_observation():
    import os
    import pytest
    path = os.path.join(os.path.dirname(__file__), "..", "..", "checkpoints_v2", "atlas_v2.pt")
    if not os.path.exists(path):
        pytest.skip("model file not present")
    from atlas.agents import DuelingDDQNAgent
    agent = DuelingDDQNAgent.from_checkpoint(path, device="cpu")
    # A long east-west queue while north-south is green and empty: ask for east-west
    obs = build_observation(
        queues={"N": 0, "S": 0, "E": 12, "W": 10}, speeds={"N": 13, "S": 13, "E": 0, "W": 0},
        waits={"N": 0, "S": 0, "E": 300, "W": 250}, occupancy={"N": 0, "S": 0, "E": 0.5, "W": 0.4},
        green_index=0, seconds_in_green=30)
    assert int(agent.select_action(obs, evaluate=True)) == 2
