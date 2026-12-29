"""
ATLAS - The observation the single-junction model expects
==========================================================
One place that says what the 26 numbers are, so the simulator, the camera
pipeline and the controller adapters all feed the model the same thing.

Per approach, in the order N, S, E, W (5 numbers each):
    halted vehicles / 25
    mean speed in m/s / 15
    summed waiting time of the vehicles on the approach, in s, capped at 500 / 500
    occupancy, 0 to 1 (vehicles on the approach / what fits)
    emergency vehicle on the approach, 0 or 1

Then the signal itself (6 numbers):
    green being served, one-hot over 3 (0 = north-south, 1 = east-west)
    signal in transition (yellow or all-red), 0 or 1
    seconds in the current green / maximum green, capped at 1
    change allowed now (minimum green served and not in transition), 0 or 1

Actions: 0 keep, 1 serve north-south, 2 serve east-west, 3 keep.
"""

from typing import Mapping, Optional, Sequence

import numpy as np

DIRECTIONS = ("N", "S", "E", "W")
OBSERVATION_DIM = 26

ACTION_KEEP = 0
ACTION_NORTH_SOUTH = 1
ACTION_EAST_WEST = 2


def build_observation(
    queues: Mapping[str, float],
    speeds: Mapping[str, float],
    waits: Mapping[str, float],
    occupancy: Mapping[str, float],
    emergency: Optional[Mapping[str, float]] = None,
    green_index: int = 0,
    seconds_in_green: float = 0.0,
    in_transition: bool = False,
    min_green: float = 10.0,
    max_green: float = 60.0,
    directions: Sequence[str] = DIRECTIONS,
) -> np.ndarray:
    """Build the observation from plain measurements (speeds in m/s, times in s)."""
    emergency = emergency or {}
    state = []
    for d in directions:
        state.append(max(float(queues.get(d, 0.0)), 0.0) / 25.0)
        state.append(max(float(speeds.get(d, 0.0)), 0.0) / 15.0)
        state.append(min(max(float(waits.get(d, 0.0)), 0.0), 500.0) / 500.0)
        state.append(min(max(float(occupancy.get(d, 0.0)), 0.0), 1.0))
        state.append(1.0 if emergency.get(d) else 0.0)
    onehot = [0.0, 0.0, 0.0]
    onehot[min(max(int(green_index), 0), 2)] = 1.0
    state.extend(onehot)
    state.append(1.0 if in_transition else 0.0)
    state.append(min(max(float(seconds_in_green), 0.0) / max(float(max_green), 1e-6), 1.0))
    state.append(1.0 if (not in_transition and seconds_in_green >= min_green) else 0.0)
    return np.array(state, dtype=np.float32)


def action_to_green(action: int, current_green: int) -> int:
    """The green an action asks for (the current one if it asks to keep)."""
    if int(action) == ACTION_NORTH_SOUTH:
        return 0
    if int(action) == ACTION_EAST_WEST:
        return 1
    return int(current_green)
