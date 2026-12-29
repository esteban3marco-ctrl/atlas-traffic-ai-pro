# -*- coding: utf-8 -*-
"""
Tests of the things that were wrong in the SUMO environment and its
surroundings: the signal not being held, half the lanes not being read,
emergencies never detected, the reward sign, baselines counting their own
phase, and checkpoints that would not load.

The tests that need the simulator are skipped where SUMO is not installed.
"""

import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from atlas.config import AgentConfig, EnvironmentConfig, RewardConfig
from atlas.sumo_env import ATLASTrafficEnv, sumo_available

needs_sumo = pytest.mark.skipif(not sumo_available(), reason="SUMO is not installed")


def make_env(scenario="simple", horizon=600, noise=0.0, **overrides):
    params = dict(
        sumo_cfg_file=os.path.join(ROOT, "simulations", scenario, "simulation.sumocfg"),
        max_steps=horizon, delta_time=5, step_length=1.0,
        min_green_time=10, max_green_time=60, yellow_time=3, all_red_time=1,
        warmup_steps=20, use_curriculum=False,
        use_domain_randomization=noise > 0, noise_level=noise,
    )
    params.update(overrides)
    return ATLASTrafficEnv(env_config=EnvironmentConfig(**params))


def signal(env):
    return env._conn.trafficlight.getRedYellowGreenState("center")


# =============================================================================
# ENVIRONMENT (needs SUMO)
# =============================================================================

@needs_sumo
class TestSignalControl:

    def test_green_is_held_until_asked(self):
        """The junction's own 42 s program must not run underneath."""
        env = make_env(max_green_time=600)
        try:
            env.reset(seed=1)
            first = signal(env)
            for _ in range(30):                      # 150 s of "keep"
                _, _, _, _, info = env.step(0)
                assert signal(env) == first
                assert info["green_index"] == 0
        finally:
            env.close()

    def test_change_goes_yellow_then_red_then_green(self):
        env = make_env()
        try:
            env.reset(seed=1)
            for _ in range(3):
                env.step(0)
            green_a = signal(env)
            env._apply_actions([2])
            seen = []
            for _ in range(5):
                seen.append(signal(env))
                env._sim_step()
            assert "y" in seen[0] and "G" not in seen[0]
            assert all("y" in s for s in seen[:3])
            assert set(seen[3]) == {"r"}             # all-red clearance
            assert seen[4] != green_a and "G" in seen[4]
            assert env._tl_states["center"]["green"] == 1
        finally:
            env.close()

    def test_minimum_green_is_respected(self):
        env = make_env(warmup_steps=0)
        try:
            env.reset(seed=1)
            _, _, _, _, info = env.step(2)           # too early: 0 s of green
            assert info["phase_changed"] is False
            _, _, _, _, info = env.step(2)           # 5 s
            assert info["phase_changed"] is False
            _, _, _, _, info = env.step(2)           # 10 s: allowed
            assert info["phase_changed"] is True
        finally:
            env.close()

    def test_environment_phase_matches_simulator(self):
        env = make_env()
        rng = np.random.default_rng(0)
        try:
            env.reset(seed=3)
            done = False
            while not done:
                _, _, term, trunc, info = env.step(int(rng.integers(0, 4)))
                done = term or trunc
                if done:
                    break
                st = env._tl_states["center"]
                if st["stage"] == "green":
                    assert env._conn.trafficlight.getPhase("center") == st["phase"]
        finally:
            env.close()

    def test_every_lane_is_read(self):
        env = make_env()
        try:
            env.reset(seed=1)
            lanes = env._tl_layout["center"]["dir_lanes"]
            assert lanes["N"] == ["north_in_0", "north_in_1"]
            assert all(len(v) == 2 for v in lanes.values())
        finally:
            env.close()

    def test_same_seed_same_episode(self):
        totals = []
        for _ in range(2):
            env = make_env(horizon=300)
            try:
                env.reset(seed=7)
                done, total = False, 0.0
                while not done:
                    _, _, term, trunc, info = env.step(0)
                    total += info["traffic_data"]["delay_seconds"]
                    done = term or trunc
                totals.append(total)
            finally:
                env.close()
        assert totals[0] == totals[1] and totals[0] > 0

    def test_episode_ends_at_the_horizon_every_time(self):
        """The step counter used to survive reset() and cut later episodes short."""
        env = make_env(horizon=120)
        try:
            for _ in range(2):
                env.reset(seed=1)
                steps, done = 0, False
                while not done:
                    _, _, term, trunc, _ = env.step(0)
                    steps += 1
                    done = term or trunc
                assert steps == (120 - 20) // 5
        finally:
            env.close()

    def test_throughput_counts_the_whole_interval(self):
        env = make_env(horizon=600)
        try:
            env.reset(seed=1)
            total, done = 0, False
            while not done:
                action = 2 if total % 2 else 1
                _, _, term, trunc, info = env.step(action)
                total += info["traffic_data"]["throughput"]
                done = term or trunc
            assert total == info["episode_metrics"]["total_throughput"]
            assert total > 50
        finally:
            env.close()

    def test_emergency_vehicles_are_detected(self):
        env = make_env("simple_emergencias", horizon=1200)
        try:
            env.reset(seed=1)
            seen, done = False, False
            while not done and not seen:
                obs, _, term, trunc, info = env.step(2)   # hold east-west: north is red
                seen = any(info["traffic_data"]["emergency_dirs"].values())
                if seen:
                    assert obs[4] == 1.0                  # flag of the north approach
                    assert info["traffic_data"]["emergency"] is True
                done = term or trunc
            assert seen, "no emergency vehicle was ever detected"
        finally:
            env.close()

    def test_t_junction_orders_greens_from_the_first_approach(self):
        env = make_env("cruce_t")
        try:
            env.reset(seed=1)
            layout = env._tl_layout["center"]
            assert "N" in layout["green_dirs"][0]
            assert layout["dir_lanes"]["S"] == []
        finally:
            env.close()

    def test_missing_edges_fail_loudly(self):
        env = make_env(edges={"N": "nope_1", "S": "nope_2", "E": "nope_3", "W": "nope_4"})
        try:
            with pytest.raises(RuntimeError):
                env.reset(seed=1)
        finally:
            env.close()


# =============================================================================
# REWARD
# =============================================================================

class TestRewardFixes:

    ARGS = ({"N": 2, "S": 2, "E": 2, "W": 2}, {"N": 5, "S": 5, "E": 5, "W": 5},
            {"N": 8, "S": 8, "E": 8, "W": 8}, 3, False)

    @pytest.mark.parametrize("weight", [5.0, -5.0])
    def test_holding_an_emergency_vehicle_always_costs(self, weight):
        from atlas.rewards import MultiObjectiveReward
        fn = MultiObjectiveReward(RewardConfig(emergency_weight=weight))
        free = fn.compute(*self.ARGS, emergency_waiting=False)
        fn.reset()
        held = fn.compute(*self.ARGS, emergency_waiting=True)
        assert held < free

    def test_more_standstill_means_less_reward(self):
        from atlas.rewards import MultiObjectiveReward
        fn = MultiObjectiveReward(RewardConfig())
        low = fn.compute(*self.ARGS, delay_seconds=10.0, interval_seconds=5.0)
        fn.reset()
        high = fn.compute(*self.ARGS, delay_seconds=40.0, interval_seconds=5.0)
        assert high < low

    def test_reward_is_not_renormalised_by_default(self):
        from atlas.rewards import MultiObjectiveReward
        fn = MultiObjectiveReward(RewardConfig())
        first = fn.compute(*self.ARGS, delay_seconds=10.0, interval_seconds=5.0)
        fn.reset()
        again = fn.compute(*self.ARGS, delay_seconds=10.0, interval_seconds=5.0)
        assert first == again


# =============================================================================
# BASELINES READING THE REAL SIGNAL
# =============================================================================

def observation(green=0, seconds=0.0, allowed=True, ns=0.0, ew=0.0):
    state = np.zeros(26, dtype=np.float32)
    state[0] = state[5] = ns / 2
    state[10] = state[15] = ew / 2
    state[20 + green] = 1.0
    state[24] = seconds / 60.0
    state[25] = 1.0 if allowed else 0.0
    return state


class TestBaselinesFromObservation:

    def test_fixed_time_follows_the_real_clock(self):
        from atlas.baselines import get_baseline
        policy = get_baseline("fixed_time", green_ns=40, green_ew=20, from_observation=True)
        assert policy.select_action(observation(green=0, seconds=30)) == 0
        assert policy.select_action(observation(green=0, seconds=40)) == 2
        assert policy.select_action(observation(green=1, seconds=20)) == 1

    def test_no_policy_switches_before_it_is_allowed(self):
        from atlas.baselines import get_baseline, BASELINES
        for name in BASELINES:
            policy = get_baseline(name, from_observation=True)
            state = observation(green=0, seconds=55, allowed=False, ns=0.0, ew=2.0)
            assert policy.select_action(state) == 0, name

    def test_max_pressure_serves_the_longer_queue(self):
        from atlas.baselines import get_baseline
        policy = get_baseline("max_pressure", hysteresis=1.0, urgency_weight=0.0,
                              from_observation=True)
        assert policy.select_action(observation(green=0, ns=0.2, ew=0.8)) == 2
        assert policy.select_action(observation(green=1, ns=0.2, ew=0.8)) == 0
        assert policy.select_action(observation(green=1, ns=0.9, ew=0.1)) == 1

    def test_policy_does_not_drift_when_the_signal_ignores_it(self):
        """Its own counter used to say 'east-west' while the junction showed north-south."""
        from atlas.baselines import get_baseline
        policy = get_baseline("max_pressure", hysteresis=1.0, urgency_weight=0.0,
                              from_observation=True)
        state = observation(green=0, ns=0.1, ew=0.9)
        assert [policy.select_action(state) for _ in range(5)] == [2] * 5

    def test_webster_gives_more_green_to_the_busier_group(self):
        from atlas.baselines import get_baseline
        policy = get_baseline("webster", critical_flows={"NS": 600, "EW": 200},
                              from_observation=True)
        assert policy.green_seconds[0] > policy.green_seconds[1]
        assert 30 <= policy.cycle_seconds <= 120


# =============================================================================
# AGENT
# =============================================================================

class TestAgentFixes:

    def _fill(self, agent, n=200):
        rng = np.random.default_rng(0)
        state = rng.random(26).astype(np.float32)
        for i in range(n):
            nxt = rng.random(26).astype(np.float32)
            agent.store_transition(state, int(rng.integers(0, 4)), float(-rng.random()),
                                   nxt, i == n - 1)
            state = nxt

    def test_plain_double_dqn_trains(self):
        from atlas.agents import DuelingDDQNAgent
        cfg = AgentConfig(hidden_dims=[64, 64, 32], num_atoms=1, use_transformer=False,
                          use_world_model=False, batch_size=32, min_buffer_size=64)
        agent = DuelingDDQNAgent(config=cfg, device="cpu")
        self._fill(agent)
        losses = [agent.train_step() for _ in range(5)]
        assert all(l is not None and np.isfinite(l) for l in losses)
        assert agent.online_net.get_q_values(torch.zeros(3, 26)).shape == (3, 4)

    def test_distributional_step_trains(self):
        from atlas.agents import DuelingDDQNAgent
        cfg = AgentConfig(hidden_dims=[64, 64, 32], num_atoms=21, v_min=-20.0, v_max=0.0,
                          use_transformer=False, use_world_model=False,
                          batch_size=32, min_buffer_size=64)
        agent = DuelingDDQNAgent(config=cfg, device="cpu")
        assert float(agent.online_net.support[0]) == -20.0     # v_min reaches both networks
        self._fill(agent)
        assert np.isfinite(agent.train_step())

    def test_projection_keeps_probability_mass(self):
        from atlas.agents import DuelingDDQNAgent
        cfg = AgentConfig(hidden_dims=[32, 32, 16], num_atoms=11, v_min=-5.0, v_max=5.0,
                          use_transformer=False, use_world_model=False)
        agent = DuelingDDQNAgent(config=cfg, device="cpu")
        dist = torch.softmax(torch.randn(6, 11), dim=1)
        out = agent._project_distribution(torch.tensor([-9., -1., 0., 0.3, 2., 9.]),
                                          torch.tensor([0., 0., 1., 0., 0., 1.]), dist)
        assert torch.allclose(out.sum(dim=1), torch.ones(6), atol=1e-5)
        assert (out >= 0).all()

    def test_checkpoint_rebuilds_its_own_network(self, tmp_path):
        from atlas.agents import DuelingDDQNAgent
        cfg = AgentConfig(hidden_dims=[48, 40, 24], num_atoms=1, use_transformer=False,
                          use_world_model=False)
        agent = DuelingDDQNAgent(config=cfg, device="cpu")
        path = str(tmp_path / "model.pt")
        agent.save(path)

        loaded = DuelingDDQNAgent.from_checkpoint(path, device="cpu")
        assert loaded.config.hidden_dims == [48, 40, 24]
        state = np.random.default_rng(1).random(26).astype(np.float32)
        assert loaded.select_action(state, evaluate=True) == agent.select_action(state, evaluate=True)

    def test_wrong_network_is_refused_with_a_reason(self, tmp_path):
        from atlas.agents import DuelingDDQNAgent
        small = DuelingDDQNAgent(config=AgentConfig(
            hidden_dims=[32, 32, 16], num_atoms=1, use_transformer=False,
            use_world_model=False), device="cpu")
        path = str(tmp_path / "small.pt")
        small.save(path)
        other = DuelingDDQNAgent(config=AgentConfig(use_world_model=False), device="cpu")
        with pytest.raises(RuntimeError):
            other.load(path)

    @pytest.mark.parametrize("name", ["checkpoints_extended/atlas_final.pt",
                                      "checkpoints_extended/atlas_best.pt"])
    def test_published_checkpoints_load(self, name):
        from atlas.agents import DuelingDDQNAgent
        path = os.path.join(ROOT, name)
        if not os.path.exists(path):
            pytest.skip(f"{name} is not in this checkout")
        agent = DuelingDDQNAgent.from_checkpoint(path, device="cpu")
        action = agent.select_action(np.zeros(agent.state_dim, dtype=np.float32), evaluate=True)
        assert 0 <= action < agent.action_dim


# =============================================================================
# SHARED OBSERVATION AND SEVERAL JUNCTIONS (needs SUMO)
# =============================================================================

@needs_sumo
class TestObservationContract:

    def test_environment_matches_the_documented_layout(self):
        """The simulator and atlas/observation.py must describe the same 26 numbers."""
        from atlas.observation import build_observation
        env = make_env("simple_hora_punta")
        try:
            obs, _ = env.reset(seed=3)
            for _ in range(12):
                obs, _, _, _, info = env.step(2)
            measured = info["traffic_data"]["per_tl"]["center"]
            expected = build_observation(
                measured["queues"], measured["speeds"], measured["waits"],
                measured["occupancy"], measured["emergency"],
                green_index=info["green_index"], seconds_in_green=info["time_in_phase"],
                in_transition=info["in_transition"], min_green=10, max_green=60)
            assert np.allclose(obs, expected, atol=1e-5)
        finally:
            env.close()


def make_network(scenario="malla3x3", horizon=300, **overrides):
    sys.path.insert(0, ROOT)
    from benchmark_network import make_network_env
    return make_network_env(scenario, horizon, noise=0.0, **overrides)


@needs_sumo
class TestSeveralJunctions:

    def test_every_signal_gets_its_own_view(self):
        env = make_network()
        try:
            obs, _ = env.reset(seed=1)
            assert obs.shape == (9, 46)
            assert env.state_dim == 46 and env.base_state_dim == 26
            for tl_id in env._tl_ids:
                lanes = env._tl_layout[tl_id]["dir_lanes"]
                assert all(len(lanes[d]) == 2 for d in "NSEW"), (tl_id, lanes)
        finally:
            env.close()

    def test_neighbours_are_found_from_the_network(self):
        env = make_network()
        try:
            env.reset(seed=1)
            centre = env._upstream["J11"]
            assert centre == {"N": "J21", "S": "J01", "E": "J12", "W": "J10"}
            corner = env._upstream["J00"]
            assert corner["W"] is None and corner["S"] is None
            assert corner["E"] == "J01" and corner["N"] == "J10"
        finally:
            env.close()

    def test_signals_are_controlled_one_by_one(self):
        env = make_network("arteria4")
        try:
            env.reset(seed=1)
            for _ in range(4):
                _, _, _, _, info = env.step([2, 0, 0, 0])
            states = [env._tl_states[t]["green"] for t in env._tl_ids]
            assert states == [1, 0, 0, 0]
            assert info["agent_rewards"].shape == (4,)
        finally:
            env.close()

    def test_a_signal_is_charged_for_its_neighbours_too(self):
        alone = make_network("arteria4", cooperation=0.0)
        shared = make_network("arteria4", cooperation=1.0)
        try:
            totals = []
            for env in (alone, shared):
                env.reset(seed=5)
                total = np.zeros(4)
                for _ in range(40):
                    _, _, _, _, info = env.step([0, 0, 0, 0])
                    total += info["agent_rewards"]
                totals.append(total)
            assert np.all(totals[1] < totals[0])
        finally:
            alone.close()
            shared.close()

    def test_neighbour_view_does_not_change_the_base_observation(self):
        env = make_network("arteria4")
        try:
            obs, _ = env.reset(seed=2)
            for _ in range(10):
                obs, _, _, _, info = env.step([0, 2, 0, 2])
            # Second signal: fed from the west by the first, from the east by the third
            extra = obs[1, 26:].reshape(4, 5)
            assert extra[2, 0] == 1.0 and extra[3, 0] == 1.0     # E and W have a neighbour
            assert extra[0, 0] == 0.0 and extra[1, 0] == 0.0     # N and S do not
        finally:
            env.close()
