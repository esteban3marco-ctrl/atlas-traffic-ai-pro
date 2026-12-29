"""
ATLAS Pro — Gymnasium-Compatible SUMO Environment
====================================================
Professional traffic signal control environment wrapping SUMO simulator.

Features:
    - Gymnasium (gym) API compatible for use with any RL library
    - Enriched state space (26+ dimensions) with adaptive normalization
    - Multi-intersection support (MARL)
    - Curriculum learning with progressive difficulty
    - Configurable phase constraints and safety limits
"""

import os
import sys
import torch
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, Any, Union
from collections import deque

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces

from atlas.config import EnvironmentConfig, RewardConfig
from atlas.rewards import MultiObjectiveReward, PotentialBasedRewardShaping

logger = logging.getLogger("ATLAS.Env")

# Attempt to import traci (SUMO's Python API)
# With LIBSUMO_AS_TRACI=1 in the environment, traci runs SUMO inside this
# process: several times faster, one simulation at a time, no GUI.
_TRACI_AVAILABLE = False
_USE_LIBSUMO = False
try:
    import traci
    import sumolib
    _TRACI_AVAILABLE = True
    _USE_LIBSUMO = not hasattr(traci, "getConnection")
except ImportError:
    logger.warning("traci/sumolib not found. SUMO simulation unavailable. "
                   "Install with: pip install traci sumolib")


_label_counter = 0


def sumo_available() -> bool:
    """True when a simulation can really be started on this machine."""
    if not _TRACI_AVAILABLE:
        return False
    if _USE_LIBSUMO:
        return True
    import shutil
    return shutil.which("sumo") is not None


def start_sumo(cmd: List[str]):
    """Start SUMO and return the object to talk to it with."""
    global _label_counter
    if not _TRACI_AVAILABLE:
        raise RuntimeError("SUMO (traci) is not installed!")
    if _USE_LIBSUMO:
        traci.start(cmd)
        return traci
    _label_counter += 1
    label = f"atlas_{os.getpid()}_{_label_counter}"
    traci.start(cmd, label=label)
    return traci.getConnection(label)


# =============================================================================
# RUNNING STATISTICS FOR ADAPTIVE NORMALIZATION
# =============================================================================

class RunningMeanStd:
    """
    Tracks running mean and standard deviation for online normalization.
    Uses Welford's algorithm for numerical stability.
    """

    def __init__(self, shape: Tuple[int, ...] = ()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4  # Small initial count for stability

    def update(self, x: np.ndarray):
        batch_mean = np.mean(x, axis=0) if x.ndim > 1 else x
        batch_var = np.var(x, axis=0) if x.ndim > 1 else np.zeros_like(x)
        batch_count = x.shape[0] if x.ndim > 1 else 1
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / total
        self.mean = new_mean
        self.var = m2 / total
        self.count = total

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (np.sqrt(self.var) + 1e-8)


# =============================================================================
# ATLAS TRAFFIC ENVIRONMENT
# =============================================================================

class ATLASTrafficEnv(gym.Env):
    """
    ATLAS Traffic Signal Control Environment.

    Gymnasium-compatible environment wrapping SUMO for traffic signal
    optimization using deep reinforcement learning.

    The environment owns the signal: every green is held until the controller
    asks for a change, so the junction's built-in fixed program never runs
    underneath. A change always goes green -> yellow -> all-red -> green, and
    decisions fall on a regular grid of ``delta_time`` seconds.

    State Space (26 dimensions for single intersection):
        Per direction (N, S, E, W) x 5 features = 20:
            - Halted vehicles, all lanes (/25)
            - Mean speed (/15 m/s)
            - Waiting time of the vehicles on the approach (/500 s)
            - Occupancy (vehicles / capacity of the approach)
            - Emergency vehicle on the approach (0/1)
        Global features (6):
            - Green being served (one-hot, up to 3 greens)
            - Signal in transition (yellow / all-red)
            - Time in the current green (/ max green)
            - Change allowed now (minimum green served)

    Action Space (Discrete, 4 actions):
        0: Keep the current green
        1: Serve the first green (N-S in the stock scenarios)
        2: Serve the second green (E-W in the stock scenarios)
        3: Keep the current green (alias of 0, kept for compatibility)

    Reward:
        Multi-objective, centred on the delay really added during the step.
    """

    metadata = {"render_modes": ["human", "sumo_gui"]}

    # Actions
    ACTION_MAINTAIN = 0
    ACTION_SWITCH_NS = 1
    ACTION_SWITCH_EW = 2
    ACTION_EXTEND = 3
    ACTION_NAMES = ['maintain', 'switch_ns', 'switch_ew', 'extend']

    EMERGENCY_MARKERS = ("emerg", "ambul", "polic", "bomber", "fire")

    def __init__(
        self,
        env_config: EnvironmentConfig = None,
        reward_config: RewardConfig = None,
        render_mode: Optional[str] = None,
        episode_number: int = 0,
    ):
        super().__init__()

        self.env_config = env_config or EnvironmentConfig()
        self.reward_config = reward_config or RewardConfig()
        self.render_mode = render_mode
        self._episode_number = episode_number

        # State dimension
        n_dirs = len(self.env_config.directions)
        self.features_per_dir = 5
        self.global_features = 6  # green_onehot(3) + transition(1) + time_in_green(1) + can_switch(1)
        self.state_dim = n_dirs * self.features_per_dir + self.global_features
        self.base_state_dim = self.state_dim
        # Optional view of the neighbouring signals, per approach:
        # neighbour upstream (0/1), it is feeding us now (0/1), its queue on
        # the same axis, its time in green, room left on our exit link
        self._neighbor_features = bool(getattr(self.env_config, "neighbor_features", False))
        self.neighbor_features_per_dir = 5
        if self._neighbor_features:
            self.state_dim += n_dirs * self.neighbor_features_per_dir

        # Define spaces
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0,
            shape=(self.state_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(4)

        # Reward function
        self._reward_fn = MultiObjectiveReward(self.reward_config)
        self._reward_shaping = PotentialBasedRewardShaping(
            gamma=0.99, scale=0.1
        )

        # State normalization (off by default: features use a fixed scale, so
        # the same traffic always produces the same observation)
        self._obs_rms = RunningMeanStd(shape=(self.state_dim,))
        self._normalize_obs = bool(getattr(self.env_config, "normalize_observations", False))

        # Internal state
        self._connected = False
        self._conn = None
        self._current_phase = 0
        self._step_count = 0
        self._sim_seconds = 0.0
        self._interval_arrived = 0
        self._interval_halt_seconds = 0.0

        # Phase timing (in simulation steps)
        sl = self.env_config.step_length
        self._min_green_steps = max(1, int(round(self.env_config.min_green_time / sl)))
        self._max_green_steps = max(1, int(round(self.env_config.max_green_time / sl)))
        self._yellow_steps = max(0, int(round(self.env_config.yellow_time / sl)))
        self._all_red_steps = max(0, int(round(self.env_config.all_red_time / sl)))
        self._decision_steps = max(1, int(round(self.env_config.delta_time / sl)))

        # Traffic light IDs
        self._tl_ids = list(self.env_config.traffic_light_ids)
        self.n_agents = len(self._tl_ids) if self.env_config.is_multi_agent else 1

        # Per-signal state and layout (filled in when SUMO is connected)
        self._tl_states = {tl_id: self._new_tl_state() for tl_id in self._tl_ids}
        self._tl_layout: Dict[str, Dict[str, Any]] = {}
        self._upstream: Dict[str, Dict[str, Optional[str]]] = {}
        self._interval_halt_tl: Dict[str, float] = {tl_id: 0.0 for tl_id in self._tl_ids}
        self._emergency_types: Dict[str, bool] = {}

        # Curriculum learning
        self._flow_scale = 1.0
        if self.env_config.use_curriculum:
            self._update_curriculum(episode_number)

        self._episode_metrics = self._new_episode_metrics()

        logger.info(f"ATLASTrafficEnv initialized | state_dim={self.state_dim} | "
                    f"flow_scale={self._flow_scale:.1f}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _new_tl_state() -> Dict[str, Any]:
        # "phase" keeps the SUMO phase index of the green being served, so
        # code that read it before keeps working.
        return {"green": 0, "phase": 0, "steps": 0, "stage": "green",
                "countdown": 0, "target": 0}

    @staticmethod
    def _new_episode_metrics() -> Dict[str, Any]:
        return {
            "total_wait_time": 0.0,
            "total_throughput": 0,
            "max_queue": 0,
            "avg_speed": 0.0,
            "phase_changes": 0,
            "total_reward": 0.0,
            "emergency_blocked_steps": 0,
        }

    def _update_curriculum(self, episode: int):
        """Update flow scale based on curriculum stage."""
        for stage in self.env_config.curriculum_stages:
            ep_range = stage["episode_range"]
            if ep_range[0] <= episode < ep_range[1]:
                self._flow_scale = stage["flow_scale"]
                logger.debug(f"Curriculum: {stage['description']} "
                             f"(flow_scale={self._flow_scale})")
                break

    def set_episode(self, episode: int):
        """Update episode number for curriculum learning."""
        self._episode_number = episode
        if self.env_config.use_curriculum:
            self._update_curriculum(episode)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment for a new episode.

        Returns:
            observation: Initial state
            info: Additional information
        """
        super().reset(seed=seed)

        if self._connected:
            self._disconnect()

        self._sumo_seed = seed if seed is not None else self.env_config.seed

        # Demand: curriculum scale, optionally varied per episode
        self._episode_scale = float(self._flow_scale)
        if getattr(self.env_config, "randomize_demand", False):
            lo, hi = self.env_config.demand_range
            self._episode_scale *= float(self.np_random.uniform(lo, hi))

        self._connect()

        # Reset internal state
        self._step_count = 0
        self._sim_seconds = 0.0
        self._interval_arrived = 0
        self._interval_halt_seconds = 0.0
        self._interval_halt_tl = {tl_id: 0.0 for tl_id in self._tl_ids}
        self._emergency_types = {}
        self._reward_fn.reset()
        self._reward_shaping.reset()
        self._episode_metrics = self._new_episode_metrics()

        # Take control of every signal: hold its first green
        self._tl_states = {tl_id: self._new_tl_state() for tl_id in self._tl_ids}
        for tl_id in self._tl_ids:
            self._build_layout(tl_id)
            self._hold_green(tl_id, 0)
        self._find_neighbors()

        # Warmup: let traffic enter before the controller starts deciding
        warmup = int(round(self.env_config.warmup_steps))
        for _ in range(warmup):
            if not self._is_active():
                break
            self._sim_step()
        self._interval_arrived = 0
        self._interval_halt_seconds = 0.0
        self._interval_halt_tl = {tl_id: 0.0 for tl_id in self._tl_ids}

        traffic_data = self._get_traffic_data()
        obs = self._get_observation(traffic_data)
        info = self._get_info()
        info["traffic_data"] = traffic_data

        return obs, info

    def step(self, actions: Union[int, np.ndarray, List[int]]) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one decision step for all agents.

        Args:
            actions: List of actions or a single action (if single agent)

        Returns:
            observation, reward, terminated, truncated, info
        """
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()
        if isinstance(actions, np.ndarray):
            actions = actions.reshape(-1).tolist()
        elif not isinstance(actions, (list, tuple)):
            actions = [int(actions)]

        self._interval_arrived = 0
        self._interval_halt_seconds = 0.0
        self._interval_halt_tl = {tl_id: 0.0 for tl_id in self._tl_ids}

        phase_changed_any, per_agent_info = self._apply_actions(actions)

        # Advance the simulation one decision interval. Yellow and all-red
        # run inside it, so decisions stay on a regular grid.
        steps_done = 0
        for _ in range(self._decision_steps):
            if not self._is_active():
                break
            self._sim_step()
            steps_done += 1

        traffic_data = self._get_traffic_data()
        traffic_data["interval_seconds"] = max(steps_done, 1) * self.env_config.step_length
        obs = self._get_observation(traffic_data)
        reward = self._compute_step_reward(traffic_data, phase_changed_any)

        terminated = not self._is_active()
        truncated = self._sim_seconds >= self.env_config.max_steps

        self._update_episode_metrics(reward, traffic_data, phase_changed_any)

        info = self._get_info()
        info["traffic_data"] = traffic_data
        info["phase_changed"] = phase_changed_any
        info["per_agent"] = per_agent_info
        info["agent_rewards"] = self._agent_rewards(traffic_data, per_agent_info)

        if terminated or truncated:
            info["episode_metrics"] = self._episode_metrics.copy()
            self._disconnect()

        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Signal control
    # ------------------------------------------------------------------

    def _build_layout(self, tl_id: str):
        """Read the junction from SUMO: greens, lanes per approach, lane sizes."""
        conn = self._conn
        logic = None
        current = conn.trafficlight.getProgram(tl_id)
        for candidate in conn.trafficlight.getAllProgramLogics(tl_id):
            if candidate.programID == current:
                logic = candidate
                break
        if logic is None:
            raise RuntimeError(f"Traffic light '{tl_id}' has no program '{current}'")

        states = [p.state for p in logic.phases]
        greens = [i for i, s in enumerate(states)
                  if ("G" in s or "g" in s) and "y" not in s and "Y" not in s]
        if len(greens) < 2:
            raise RuntimeError(
                f"Traffic light '{tl_id}' needs at least two green phases, found {len(greens)}")

        links = conn.trafficlight.getControlledLinks(tl_id)
        incoming = [l[0][0] if l else None for l in links]

        # Lanes of each configured approach that this signal controls
        controlled = {lane for lane in incoming if lane}
        dir_lanes: Dict[str, List[str]] = {}
        dir_edge: Dict[str, Optional[str]] = {}
        if getattr(self.env_config, "auto_layout", False):
            dir_lanes, dir_edge = self._approaches_by_geometry(controlled)
        else:
            all_edges = set(conn.edge.getIDList())
            for direction in self.env_config.directions:
                edge = self.env_config.edges.get(direction, f"{direction.lower()}_in")
                lanes: List[str] = []
                if edge in all_edges:
                    n = conn.edge.getLaneNumber(edge)
                    lanes = [f"{edge}_{i}" for i in range(n)]
                    if len(self._tl_ids) > 1:
                        lanes = [l for l in lanes if l in controlled]
                dir_lanes[direction] = lanes
                dir_edge[direction] = edge if lanes else None

        if not any(dir_lanes.values()):
            raise RuntimeError(
                f"None of the configured edges {self.env_config.edges} reach '{tl_id}'")

        capacity = {}
        for direction, lanes in dir_lanes.items():
            total = sum(conn.lane.getLength(l) for l in lanes)
            capacity[direction] = max(total / 7.5, 1.0)

        # Which approaches each green serves
        green_dirs: List[List[str]] = []
        for g in greens:
            served = []
            for direction, lanes in dir_lanes.items():
                idx = [k for k, lane in enumerate(incoming) if lane in lanes]
                if idx and any(states[g][k] in "Gg" for k in idx):
                    served.append(direction)
            green_dirs.append(served)

        # Action 1 always means "serve the first configured approach" (north
        # in the stock scenarios), whatever order the junction lists its greens in.
        first = self.env_config.directions[0]
        order = sorted(range(len(greens)), key=lambda i: (first not in green_dirs[i], i))
        greens = [greens[i] for i in order]
        green_dirs = [green_dirs[i] for i in order]

        self._tl_layout[tl_id] = {
            "program": current,
            "states": states,
            "greens": greens,
            "green_dirs": green_dirs,
            "dir_lanes": dir_lanes,
            "dir_edge": dir_edge,
            "capacity": capacity,
            "all_lanes": [l for lanes in dir_lanes.values() for l in lanes],
        }

    def _approaches_by_geometry(self, controlled) -> Tuple[Dict[str, List[str]], Dict[str, Optional[str]]]:
        """Sort a signal's incoming lanes into N, S, E, W by where they come from."""
        conn = self._conn
        dir_lanes: Dict[str, List[str]] = {d: [] for d in self.env_config.directions}
        dir_edge: Dict[str, Optional[str]] = {d: None for d in self.env_config.directions}
        for lane in sorted(controlled):
            shape = conn.lane.getShape(lane)
            (x0, y0), (x1, y1) = shape[-2], shape[-1]
            dx, dy = x1 - x0, y1 - y0
            if abs(dy) >= abs(dx):
                origin = "N" if dy < 0 else "S"     # driving south comes from the north
            else:
                origin = "E" if dx < 0 else "W"
            if origin not in dir_lanes:
                continue
            dir_lanes[origin].append(lane)
            if dir_edge[origin] is None:
                dir_edge[origin] = conn.lane.getEdgeID(lane)
        return dir_lanes, dir_edge

    def _find_neighbors(self):
        """For every signal and approach: the signal that feeds that approach, if any."""
        conn = self._conn
        feeds: Dict[str, str] = {}
        for tl_id in self._tl_ids:
            for link in conn.trafficlight.getControlledLinks(tl_id):
                if link:
                    feeds[conn.lane.getEdgeID(link[0][1])] = tl_id
        self._upstream = {}
        for tl_id in self._tl_ids:
            layout = self._tl_layout[tl_id]
            self._upstream[tl_id] = {}
            for direction in self.env_config.directions:
                source = None
                for lane in layout["dir_lanes"][direction]:
                    owner = feeds.get(conn.lane.getEdgeID(lane))
                    if owner and owner != tl_id:
                        source = owner
                        break
                self._upstream[tl_id][direction] = source

    OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}

    def _neighbor_observation(self, tl_id: str, per_tl: Dict[str, Dict]) -> List[float]:
        """What the neighbouring signals are doing, seen from one signal."""
        features: List[float] = []
        noisy: List[int] = []
        for direction in self.env_config.directions:
            up = self._upstream.get(tl_id, {}).get(direction)
            if up is None:
                features.extend([0.0, 0.0, 0.0, 0.0])
            else:
                up_state = self._tl_states[up]
                up_layout = self._tl_layout[up]
                feeding = (up_state["stage"] == "green"
                           and direction in up_layout["green_dirs"][up_state["green"]])
                features.extend([
                    1.0,
                    1.0 if feeding else 0.0,
                    per_tl[up]["queues"][direction] / 25.0,
                    min(up_state["steps"] / max(self._max_green_steps, 1), 1.0),
                ])
                noisy.append(len(features) - 2)
            # Room on the link our traffic leaves by: the next signal's approach
            down = self._upstream.get(tl_id, {}).get(self.OPPOSITE.get(direction, ""))
            if down is not None and self._upstream[down].get(direction) == tl_id:
                features.append(min(per_tl[down]["occupancy"][direction], 1.0))
                noisy.append(len(features) - 1)
            else:
                features.append(0.0)

        if noisy and self.env_config.use_domain_randomization and self.env_config.noise_level > 0:
            noise = self.np_random.normal(0, self.env_config.noise_level, size=len(noisy))
            for k, n in zip(noisy, noise):
                features[k] = float(np.clip(features[k] + n, 0.0, 5.0))
        return features

    def _agent_rewards(self, traffic_data: Dict, per_agent: Dict) -> np.ndarray:
        """One reward per signal: its own delay, plus a share of its neighbours'."""
        w = self.reward_config
        interval = max(traffic_data.get("interval_seconds", 1.0), 1e-6)
        local = {}
        for tl_id in self._tl_ids:
            measured = traffic_data["per_tl"][tl_id]
            r = w.wait_time_weight * self._interval_halt_tl[tl_id] / interval
            if per_agent.get(tl_id, {}).get("phase_changed"):
                r += w.phase_change_penalty
            if any(measured["emergency_blocked"].values()):
                r -= abs(w.emergency_weight)
            local[tl_id] = r
        coop = float(getattr(self.env_config, "cooperation", 0.0))
        out = []
        for tl_id in self._tl_ids:
            near = {n for n in self._upstream.get(tl_id, {}).values() if n}
            r = local[tl_id]
            if near and coop:
                r += coop * float(np.mean([local[n] for n in near]))
            out.append(float(np.clip(r, w.clip_min, 20.0)))
        return np.array(out, dtype=np.float32)

    def _hold_green(self, tl_id: str, green: int):
        """Show a green and keep it until told otherwise."""
        layout = self._tl_layout[tl_id]
        phase = layout["greens"][green]
        conn = self._conn
        conn.trafficlight.setProgram(tl_id, layout["program"])
        conn.trafficlight.setPhase(tl_id, phase)
        conn.trafficlight.setPhaseDuration(tl_id, 1e6)
        st = self._tl_states[tl_id]
        st.update({"green": green, "target": green, "phase": phase,
                   "stage": "green", "countdown": 0, "steps": 0})
        self._current_phase = phase

    def _transition_state(self, tl_id: str, src: int, dst: int, stage: str) -> str:
        """Signal string for the yellow or all-red part of a change."""
        layout = self._tl_layout[tl_id]
        a = layout["states"][layout["greens"][src]]
        b = layout["states"][layout["greens"][dst]]
        out = []
        for x, y in zip(a, b):
            if x in "Gg" and y in "Gg":
                out.append(x)            # stays green through the change
            elif x in "Gg":
                out.append("y" if stage == "yellow" else "r")
            else:
                out.append("r")
        return "".join(out)

    def _start_change(self, tl_id: str, target: int):
        st = self._tl_states[tl_id]
        st["target"] = target
        if self._yellow_steps > 0:
            st["stage"], st["countdown"] = "yellow", self._yellow_steps
        elif self._all_red_steps > 0:
            st["stage"], st["countdown"] = "red", self._all_red_steps
        else:
            self._hold_green(tl_id, target)
            return
        self._conn.trafficlight.setRedYellowGreenState(
            tl_id, self._transition_state(tl_id, st["green"], target, st["stage"]))

    def _advance_signal(self, tl_id: str):
        """Move a signal one simulation step forward through its change."""
        st = self._tl_states[tl_id]
        if st["stage"] == "green":
            st["steps"] += 1
            return
        st["countdown"] -= 1
        if st["countdown"] > 0:
            return
        if st["stage"] == "yellow" and self._all_red_steps > 0:
            st["stage"], st["countdown"] = "red", self._all_red_steps
            self._conn.trafficlight.setRedYellowGreenState(
                tl_id, self._transition_state(tl_id, st["green"], st["target"], "red"))
        else:
            self._hold_green(tl_id, st["target"])

    def _sim_step(self):
        """One simulation step, with everything that must be counted every step."""
        conn = self._conn
        conn.simulationStep()
        self._step_count += 1
        self._sim_seconds += self.env_config.step_length
        self._interval_arrived += conn.simulation.getArrivedNumber()
        halted = 0
        for tl_id in self._tl_ids:
            here = 0
            for lane in self._tl_layout[tl_id]["all_lanes"]:
                here += conn.lane.getLastStepHaltingNumber(lane)
            self._interval_halt_tl[tl_id] += here * self.env_config.step_length
            halted += here
            self._advance_signal(tl_id)
        self._interval_halt_seconds += halted * self.env_config.step_length

    def _other_demand(self, tl_id: str, green: int) -> int:
        """Vehicles halted on approaches the given green does not serve."""
        layout = self._tl_layout[tl_id]
        served = set(layout["green_dirs"][green])
        total = 0
        for direction, lanes in layout["dir_lanes"].items():
            if direction in served:
                continue
            for lane in lanes:
                total += self._conn.lane.getLastStepHaltingNumber(lane)
        return total

    def _apply_actions(self, actions) -> Tuple[bool, Dict]:
        """Start the signal changes the actions ask for, if they are allowed."""
        phase_changed_any = False
        per_agent_info = {}

        for tl_id, action in zip(self._tl_ids, actions):
            action = int(action)
            st = self._tl_states[tl_id]
            n_greens = len(self._tl_layout[tl_id]["greens"])
            p_changed = False

            if st["stage"] == "green":
                target = None
                if action == self.ACTION_SWITCH_NS:
                    target = 0
                elif action == self.ACTION_SWITCH_EW:
                    target = 1

                if (target is not None and target != st["green"]
                        and st["steps"] >= self._min_green_steps):
                    self._start_change(tl_id, target)
                    p_changed = True
                elif (st["steps"] >= self._max_green_steps
                        and self._other_demand(tl_id, st["green"]) > 0):
                    # Maximum green reached while someone else is waiting
                    self._start_change(tl_id, (st["green"] + 1) % n_greens)
                    p_changed = True

            phase_changed_any = phase_changed_any or p_changed
            per_agent_info[tl_id] = {"phase_changed": p_changed}

        return phase_changed_any, per_agent_info

    # ------------------------------------------------------------------
    # Reward and metrics
    # ------------------------------------------------------------------

    def _compute_step_reward(self, traffic_data: Dict, phase_changed: bool) -> float:
        """Compute reward from traffic data."""
        reward = self._reward_fn.compute(
            queue_lengths=traffic_data["queues"],
            wait_times=traffic_data["waits"],
            speeds=traffic_data["speeds"],
            throughput=traffic_data["throughput"],
            phase_changed=phase_changed,
            emergency_waiting=traffic_data.get("emergency", False),
            halted_vehicles=traffic_data.get("halted", None),
            delay_seconds=traffic_data.get("delay_seconds"),
            interval_seconds=traffic_data.get("interval_seconds", 1.0),
        )
        shaping = self._reward_shaping.compute_shaping(traffic_data["queues"])
        return reward + shaping

    def _update_episode_metrics(self, reward: float, traffic_data: Dict, phase_changed: bool):
        """Update running episode metrics."""
        m = self._episode_metrics
        m["total_reward"] += reward
        m["total_throughput"] += traffic_data["throughput"]
        # Seconds of standstill added in this step, summed over vehicles
        m["total_wait_time"] += traffic_data.get("delay_seconds", 0.0)
        m["max_queue"] = max(
            m["max_queue"],
            max(traffic_data["queues"].values()) if traffic_data["queues"] else 0
        )
        if phase_changed:
            m["phase_changes"] += 1
        if traffic_data.get("emergency"):
            m["emergency_blocked_steps"] += 1
        speed_vals = list(traffic_data["speeds"].values())
        if speed_vals:
            m["avg_speed"] = float(np.mean(speed_vals))

    # ------------------------------------------------------------------
    # SUMO connection
    # ------------------------------------------------------------------

    def _connect(self):
        """Connect to SUMO simulator."""
        if not _TRACI_AVAILABLE:
            raise RuntimeError("SUMO (traci) is not installed!")

        cfg = self.env_config
        use_gui = cfg.gui or self.render_mode == "sumo_gui"
        sumo_binary = "sumo-gui" if use_gui else "sumo"

        cmd = [
            sumo_binary,
            "-c", cfg.sumo_cfg_file,
            "--step-length", str(cfg.step_length),
            "--no-warnings", "true",
            "--no-step-log", "true",
            "--waiting-time-memory", "1000",
            "--time-to-teleport", "-1",
        ]

        seed = getattr(self, "_sumo_seed", None)
        if seed is not None:
            cmd += ["--seed", str(int(seed) % (2 ** 31 - 1))]
        else:
            cmd += ["--random"]

        scale = getattr(self, "_episode_scale", self._flow_scale)
        if abs(scale - 1.0) > 1e-9:
            cmd += ["--scale", f"{scale:.4f}"]

        jitter = float(getattr(cfg, "depart_jitter", 0.0) or 0.0)
        if jitter > 0:
            cmd += ["--random-depart-offset", str(jitter)]

        trip_file = getattr(cfg, "tripinfo_output", None)
        if trip_file:
            cmd += ["--tripinfo-output", trip_file,
                    "--tripinfo-output.write-unfinished", "true"]

        self._conn = start_sumo(cmd)
        self._connected = True
        logger.debug("Connected to SUMO")

    def _disconnect(self):
        """Disconnect from SUMO."""
        if self._connected:
            try:
                self._conn.close()
            except Exception as exc:  # the simulator may already be gone
                logger.debug(f"SUMO close: {exc}")
            self._connected = False

    def _is_active(self) -> bool:
        """Check if simulation has vehicles remaining."""
        if not self._connected:
            return False
        return self._conn.simulation.getMinExpectedNumber() > 0

    def _change_phase(self, tl_id: str, new_phase: int):
        """
        Change to the green at SUMO phase index ``new_phase`` and wait until it
        is showing (yellow and all-red included). Kept for scripts that drive
        the signal directly; ``step`` does not need it.
        """
        greens = self._tl_layout[tl_id]["greens"]
        if new_phase not in greens:
            raise ValueError(f"Phase {new_phase} is not a green of '{tl_id}' ({greens})")
        target = greens.index(new_phase)
        if target == self._tl_states[tl_id]["green"]:
            return
        self._start_change(tl_id, target)
        while self._tl_states[tl_id]["stage"] != "green" and self._is_active():
            self._sim_step()

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _is_emergency(self, vid: str) -> bool:
        conn = self._conn
        vtype = conn.vehicle.getTypeID(vid)
        known = self._emergency_types.get(vtype)
        if known is None:
            name = vtype.lower()
            known = any(m in name for m in self.EMERGENCY_MARKERS)
            if not known:
                known = conn.vehicle.getVehicleClass(vid) in ("emergency", "authority")
            self._emergency_types[vtype] = known
        return known

    def _measure_tl(self, tl_id: str) -> Dict[str, Dict[str, float]]:
        """Raw per-approach measurements for one signal."""
        conn = self._conn
        layout = self._tl_layout[tl_id]
        st = self._tl_states[tl_id]
        served = set(layout["green_dirs"][st["green"]]) if st["stage"] == "green" else set()

        out = {"queues": {}, "waits": {}, "speeds": {}, "occupancy": {},
               "emergency": {}, "emergency_blocked": {}}
        for direction in self.env_config.directions:
            lanes = layout["dir_lanes"][direction]
            edge = layout["dir_edge"][direction]
            if not lanes:
                for key in out:
                    out[key][direction] = 0.0
                continue

            queue = sum(conn.lane.getLastStepHaltingNumber(l) for l in lanes)
            n_veh = sum(conn.lane.getLastStepVehicleNumber(l) for l in lanes)
            wait = sum(conn.lane.getWaitingTime(l) for l in lanes)
            speed = conn.edge.getLastStepMeanSpeed(edge)

            emergency = False
            blocked = False
            if n_veh:
                for lane in lanes:
                    for vid in conn.lane.getLastStepVehicleIDs(lane):
                        if self._is_emergency(vid):
                            emergency = True
                            if direction not in served or conn.vehicle.getSpeed(vid) < 0.5:
                                blocked = True

            out["queues"][direction] = float(queue)
            out["waits"][direction] = float(wait)
            out["speeds"][direction] = float(speed)
            out["occupancy"][direction] = float(n_veh) / layout["capacity"][direction]
            out["emergency"][direction] = 1.0 if emergency else 0.0
            out["emergency_blocked"][direction] = 1.0 if blocked else 0.0
        return out

    def _get_observation(self, traffic_data: Optional[Dict] = None) -> np.ndarray:
        """Collect observations for all traffic lights."""
        if traffic_data is None:
            traffic_data = self._get_traffic_data()
        per_tl = traffic_data["per_tl"]
        obs = np.array([self._get_tl_observation(tl_id, per_tl[tl_id], per_tl)
                        for tl_id in self._tl_ids], dtype=np.float32)

        if self.env_config.is_multi_agent:
            return obs  # [N_agents, State_dim]
        return obs[0]   # [State_dim]

    def _get_tl_observation(self, tl_id: str, measured: Optional[Dict] = None,
                            per_tl: Optional[Dict] = None) -> np.ndarray:
        """Build observation for a single traffic light."""
        if measured is None:
            measured = self._measure_tl(tl_id)
        st = self._tl_states[tl_id]

        sensed = []
        flags = []
        for direction in self.env_config.directions:
            sensed.append([
                measured["queues"][direction] / 25.0,
                measured["speeds"][direction] / 15.0,
                min(measured["waits"][direction], 500.0) / 500.0,
                min(measured["occupancy"][direction], 1.0),
            ])
            flags.append(measured["emergency"][direction])
        sensed = np.array(sensed, dtype=np.float32)

        # Domain randomization: noise on what detectors measure. The signal's
        # own state and the emergency request are known exactly.
        if self.env_config.use_domain_randomization and self.env_config.noise_level > 0:
            noise = self.np_random.normal(0, self.env_config.noise_level, size=sensed.shape)
            sensed = np.clip(sensed + noise.astype(np.float32), 0.0, 5.0)

        state = []
        for row, flag in zip(sensed, flags):
            state.extend(row.tolist())
            state.append(flag)

        green_onehot = [0.0, 0.0, 0.0]
        green_onehot[min(st["target"], 2)] = 1.0
        state.extend(green_onehot)
        in_transition = st["stage"] != "green"
        state.append(1.0 if in_transition else 0.0)
        state.append(min(st["steps"] / max(self._max_green_steps, 1), 1.0))
        state.append(1.0 if (not in_transition and st["steps"] >= self._min_green_steps) else 0.0)

        if self._neighbor_features:
            if per_tl is None:
                per_tl = {t: self._measure_tl(t) for t in self._tl_ids}
            state.extend(self._neighbor_observation(tl_id, per_tl))

        obs = np.array(state, dtype=np.float32)

        if self._normalize_obs:
            self._obs_rms.update(obs)
            obs = np.clip(self._obs_rms.normalize(obs), -5.0, 5.0).astype(np.float32)

        return obs

    def _get_traffic_data(self) -> Dict[str, Any]:
        """Extract comprehensive traffic metrics from SUMO."""
        per_tl = {tl_id: self._measure_tl(tl_id) for tl_id in self._tl_ids}

        # Totals per direction across signals (one signal: its own values)
        queues = {d: 0.0 for d in self.env_config.directions}
        waits = {d: 0.0 for d in self.env_config.directions}
        speeds = {d: [] for d in self.env_config.directions}
        emergency_dirs = {d: False for d in self.env_config.directions}
        emergency_blocked = False
        for measured in per_tl.values():
            for d in self.env_config.directions:
                queues[d] += measured["queues"][d]
                waits[d] += measured["waits"][d]
                speeds[d].append(measured["speeds"][d])
                if measured["emergency"][d]:
                    emergency_dirs[d] = True
                if measured["emergency_blocked"][d]:
                    emergency_blocked = True

        return {
            "queues": queues,
            "waits": waits,
            "speeds": {d: float(np.mean(v)) if v else 0.0 for d, v in speeds.items()},
            "halted": dict(queues),
            "throughput": int(self._interval_arrived),
            "delay_seconds": float(self._interval_halt_seconds),
            "emergency": emergency_blocked,
            "emergency_dirs": emergency_dirs,
            "per_tl": per_tl,
        }

    def _get_info(self) -> Dict[str, Any]:
        """Get additional info dict."""
        n_vehicles = self._conn.vehicle.getIDCount() if self._connected else 0

        tl_id = self._tl_ids[0]
        st = self._tl_states[tl_id]
        layout = self._tl_layout.get(tl_id, {})
        green_dirs = layout.get("green_dirs", [[], []])
        served = green_dirs[st["target"]] if green_dirs else []
        sl = self.env_config.step_length

        return {
            "step": self._step_count,
            "sim_time": self._sim_seconds,
            "phase": "-".join(served) if served else str(st["target"]),
            "green_index": st["target"],
            "green_dirs": [list(g) for g in green_dirs],
            "time_in_phase": st["steps"] * sl,
            "in_transition": st["stage"] != "green",
            "can_switch": st["stage"] == "green" and st["steps"] >= self._min_green_steps,
            "delta_time": self._decision_steps * sl,
            "vehicles_in_network": n_vehicles,
            "episode": self._episode_number,
            "flow_scale": getattr(self, "_episode_scale", self._flow_scale),
        }

    def close(self):
        """Clean up environment."""
        self._disconnect()

    def render(self):
        """Rendering is handled by SUMO GUI when render_mode='sumo_gui'."""
        pass


# =============================================================================
# MOCK ENVIRONMENT (for testing without SUMO)
# =============================================================================

class MockTrafficEnv(gym.Env):
    """
    Mock traffic environment for testing without SUMO.

    Generates realistic synthetic traffic data for unit testing,
    CI/CD pipelines, and agent development.
    """

    metadata = {"render_modes": []}

    def __init__(self, state_dim: int = 26, action_dim: int = 4, max_steps: int = 500):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_steps = max_steps

        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(state_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(action_dim)

        self._step_count = 0
        self._queues = {"N": 0, "S": 0, "E": 0, "W": 0}
        self._current_phase = 0
        self._rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._queues = {d: self._rng.integers(0, 10) for d in ["N", "S", "E", "W"]}
        self._current_phase = 0
        obs = self._get_obs()
        return obs, {}

    def step(self, action: int):
        self._step_count += 1

        # Simulate traffic dynamics
        for d in self._queues:
            # Arrivals
            self._queues[d] += self._rng.poisson(2)
            # Departures (more for green direction)
            green_bonus = 3 if (
                (action in [1, 3] and d in ["N", "S"]) or
                (action == 2 and d in ["E", "W"])
            ) else 1
            departures = min(self._queues[d], self._rng.poisson(green_bonus))
            self._queues[d] -= departures

        # Reward: negative total queue
        total_queue = sum(self._queues.values())
        reward = -total_queue * 0.1

        obs = self._get_obs()
        terminated = False
        truncated = self._step_count >= self.max_steps

        info = {
            "step": self._step_count,
            "queues": self._queues.copy(),
            "total_queue": total_queue,
        }

        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        state = []
        for d in ["N", "S", "E", "W"]:
            q = self._queues[d]
            state.extend([
                q / 25.0,                      # queue_norm
                self._rng.uniform(0, 1),        # speed_norm
                q * 2.0 / 500.0,               # wait_norm
                q / 50.0,                       # density
                max(0, q - 2) / 20.0,          # halted_norm
            ])
        # Global features
        phase_onehot = [0.0] * 4
        phase_onehot[self._current_phase % 4] = 1.0
        state.extend(phase_onehot)
        state.append(self._step_count / self.max_steps)  # time_in_phase
        state.append(0.5)                                 # time_of_day
        return np.array(state, dtype=np.float32)
