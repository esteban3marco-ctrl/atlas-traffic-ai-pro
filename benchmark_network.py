"""
ATLAS - Comparativa con varios cruces
======================================
La misma medida que benchmark.py (espera media por vehiculo segun SUMO), en
redes con varios semaforos: una arteria de 4 cruces y una malla de 3x3.

Metodos:
    - Programa de la red: los semaforos tal como vienen, todos a la vez.
    - Onda verde: tiempo fijo con desfases para que el pelotón encuentre verde.
    - Webster, actuado y max pressure: cada cruce por su cuenta.
    - ATLAS de un cruce: el modelo de un solo cruce copiado en cada semaforo.
    - ATLAS coordinado: un modelo que ademas ve lo que hacen los vecinos.

Uso:
    python benchmark_network.py --scenarios arteria4 malla3x3 \
        --single ATLAS=checkpoints_v2/atlas_v2.pt \
        --coordinated checkpoints_v2/atlas_red.pt
"""

import argparse
import json
import logging
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas.config import EnvironmentConfig, RewardConfig
from atlas.sumo_env import ATLASTrafficEnv
from atlas.baselines import get_baseline
from benchmark import SEEDS, aggregate, parse_trips, run_static, scenario_cfg

BASE_DIM = 26
WAVE_SPEED = 12.5          # m/s, a bit under the 13.89 limit
SLOT = 5                   # s, the decision grid


def read_network(scenario):
    """Signal ids and their position, from the network file."""
    sim_dir = os.path.dirname(scenario_cfg(scenario))
    cfg = ET.parse(scenario_cfg(scenario)).getroot()
    net = ET.parse(os.path.join(sim_dir, cfg.find("input/net-file").get("value"))).getroot()
    ids = sorted(t.get("id") for t in net.findall("tlLogic"))
    pos = {j.get("id"): (float(j.get("x")), float(j.get("y")))
           for j in net.findall("junction") if j.get("id") in ids}
    return ids, pos


def edge_flows(scenario):
    """Vehicles per hour on every edge, counted from the route file."""
    sim_dir = os.path.dirname(scenario_cfg(scenario))
    cfg = ET.parse(scenario_cfg(scenario)).getroot()
    route_file = cfg.find("input/route-files").get("value").split(",")[0]
    routes = ET.parse(os.path.join(sim_dir, route_file)).getroot()
    edges_of = {r.get("id"): r.get("edges").split() for r in routes.findall("route")}
    per_edge = {}
    for flow in routes.findall("flow"):
        if flow.get("vehsPerHour"):
            rate = float(flow.get("vehsPerHour"))
        elif flow.get("period"):
            rate = 3600.0 / float(flow.get("period"))
        elif flow.get("probability"):
            rate = 3600.0 * float(flow.get("probability"))
        else:
            continue
        for edge in edges_of.get(flow.get("route"), []):
            per_edge[edge] = per_edge.get(edge, 0.0) + rate
    return per_edge


def make_network_env(scenario, horizon, noise=0.05, trip_file=None, randomize_demand=False,
                     cooperation=0.5, reward_config=None):
    ids, _ = read_network(scenario)
    cfg = EnvironmentConfig(
        sumo_cfg_file=scenario_cfg(scenario),
        gui=False, max_steps=horizon, delta_time=SLOT, step_length=1.0,
        min_green_time=10, max_green_time=60, yellow_time=3, all_red_time=1,
        warmup_steps=30, use_curriculum=False,
        use_domain_randomization=noise > 0, noise_level=noise,
        randomize_demand=randomize_demand, depart_jitter=10.0,
        tripinfo_output=trip_file,
        is_multi_agent=True, traffic_light_ids=ids,
        directions=["N", "S", "E", "W"],
        auto_layout=True, neighbor_features=True, cooperation=cooperation,
    )
    return ATLASTrafficEnv(env_config=cfg, reward_config=reward_config or RewardConfig())


def junction_flows(env, per_edge):
    """Critical lane flow of each axis at each signal (for Webster)."""
    out = {}
    for tl_id in env._tl_ids:
        layout = env._tl_layout[tl_id]

        def lane_flow(direction):
            lanes = layout["dir_lanes"][direction]
            edge = layout["dir_edge"][direction]
            return per_edge.get(edge, 0.0) / max(len(lanes), 1) if edge else 0.0

        out[tl_id] = {"NS": max(lane_flow("N"), lane_flow("S")),
                      "EW": max(lane_flow("E"), lane_flow("W"))}
    return out


# ---------------------------------------------------------------- controllers

class PerJunction:
    """One classic policy per signal; each sees only its own junction."""

    def __init__(self, policies):
        self.policies = policies
        for p in policies:
            p.reset()

    def act(self, obs, info):
        return [p.select_action(o[:BASE_DIM]) for p, o in zip(self.policies, obs)]


class GreenWave:
    """Fixed plan shared by all signals, shifted by the travel time between them."""

    def __init__(self, ids, pos, flows):
        # One common cycle, sized for the busiest junction
        busiest = max(flows.values(), key=lambda f: f["NS"] + f["EW"])
        plan = get_baseline("webster", critical_flows=busiest, from_observation=True,
                            max_green_time=60.0)
        g_ns, g_ew = plan.green_seconds
        self.slot_ns = max(3, int(round((g_ns + 4) / SLOT)))
        self.slot_ew = max(3, int(round((g_ew + 4) / SLOT)))
        self.cycle = (self.slot_ns + self.slot_ew) * SLOT
        ymax = max(y for _, y in pos.values())
        # Progression for traffic driving east and for traffic driving south
        self.offset = {t: int(round(((pos[t][0] + (ymax - pos[t][1])) / WAVE_SPEED) / SLOT)) * SLOT
                       for t in ids}
        self.ids = ids

    def act(self, obs, info):
        t = info["sim_time"]
        actions = []
        for tl_id in self.ids:
            where = (t - self.offset[tl_id]) % self.cycle
            actions.append(2 if where < self.slot_ew * SLOT else 1)   # 2 = east-west green
        return actions


class Agent:
    """A learned model shared by all signals."""

    def __init__(self, agent, dim):
        self.agent, self.dim = agent, dim

    def act(self, obs, info):
        return list(self.agent.select_action(np.ascontiguousarray(obs[:, :self.dim]),
                                             evaluate=True))


def build_controllers(scenario, single, coordinated, classic=True):
    """Name -> function(env) that returns a fresh controller for one episode."""
    common = {"from_observation": True, "max_green_time": 60.0}
    per_edge = edge_flows(scenario)
    ids, pos = read_network(scenario)

    def each(make):
        return lambda env: PerJunction([make(env, t) for t in env._tl_ids])

    controllers = {
        "Onda verde (tiempo fijo coordinado)":
            lambda env: GreenWave(ids, pos, junction_flows(env, per_edge)),
        "Webster":
            lambda env: PerJunction([
                get_baseline("webster", critical_flows=f, **common)
                for f in junction_flows(env, per_edge).values()]),
        "Actuado": each(lambda env, t: get_baseline("actuated", **common)),
        "Max pressure": each(lambda env, t: get_baseline(
            "max_pressure", hysteresis=1.0, urgency_weight=0.0, **common)),
    }
    if not classic:
        controllers = {}
    from atlas.agents import DuelingDDQNAgent
    for name, path in single.items():
        agent = DuelingDDQNAgent.from_checkpoint(path, device="cpu")
        controllers[name] = (lambda env, a=agent: Agent(a, BASE_DIM))
    for name, path in coordinated.items():
        agent = DuelingDDQNAgent.from_checkpoint(path, device="cpu")
        controllers[name] = (lambda env, a=agent: Agent(a, a.state_dim))
    return controllers


def run_network_episode(factory, scenario, horizon, seed, noise, tmp_dir):
    trip_file = os.path.join(tmp_dir, f"trips_{os.getpid()}_{time.time_ns()}.xml")
    env = make_network_env(scenario, horizon, noise=noise, trip_file=trip_file)
    try:
        obs, info = env.reset(seed=seed)
        controller = factory(env)
        done, changes, blocked = False, 0, 0
        while not done:
            obs, _, terminated, truncated, info = env.step(controller.act(obs, info))
            changes += sum(int(a["phase_changed"]) for a in info["per_agent"].values())
            blocked += int(info["traffic_data"]["emergency"])
            done = terminated or truncated
        n = len(env._tl_ids)
    finally:
        env.close()
    result = parse_trips(trip_file)
    os.remove(trip_file)
    result.update({"cambios_por_cruce": changes / n, "pasos_emergencia_retenida": blocked})
    return result


def benchmark(scenarios, horizon, seeds, noise, single, coordinated, classic=True):
    results = {}
    with tempfile.TemporaryDirectory(prefix="atlas_net_") as tmp_dir:
        for scenario in scenarios:
            results[scenario] = {}
            if classic:
                results[scenario]["Programa de la red (sin control)"] = aggregate(
                    [run_static(scenario, horizon, s, tmp_dir) for s in seeds])
                print(f"  {scenario:16s} {'Programa de la red (sin control)':38s} "
                      f"{results[scenario]['Programa de la red (sin control)']['espera_media_s']['media']:6.2f} s",
                      flush=True)
            for name, factory in build_controllers(scenario, single, coordinated, classic).items():
                rows = [run_network_episode(factory, scenario, horizon, s, noise, tmp_dir)
                        for s in seeds]
                results[scenario][name] = aggregate(rows)
                print(f"  {scenario:16s} {name:38s} "
                      f"{results[scenario][name]['espera_media_s']['media']:6.2f} s", flush=True)
    return results


def named(items, default):
    out = {}
    for item in items:
        name, _, path = item.rpartition("=")
        out[name or default] = path
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", nargs="+",
                        default=["doble", "arteria4", "arteria4_punta", "malla3x3", "malla3x3_punta"])
    parser.add_argument("--horizon", type=int, default=3600)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--single", action="append", default=[],
                        help="modelo de un cruce, copiado en cada semaforo (nombre=ruta)")
    parser.add_argument("--coordinated", action="append", default=[],
                        help="modelo que ve a los vecinos (nombre=ruta)")
    parser.add_argument("--only-models", action="store_true",
                        help="medir solo los modelos, sin repetir los metodos clasicos")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    results = benchmark(args.scenarios, args.horizon, args.seeds, args.noise,
                        named(args.single, "ATLAS de un cruce"),
                        named(args.coordinated, "ATLAS coordinado"),
                        classic=not args.only_models)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"horizon": args.horizon, "seeds": args.seeds, "noise": args.noise,
                       "results": results}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
