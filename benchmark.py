"""
ATLAS - Comparativa reproducible
=================================
Mide cada metodo con lo que sufre un conductor: la espera media por vehiculo
que escribe el propio SUMO (tripinfo), no una puntuacion interna.

Todos los metodos pasan por el mismo entorno, con las mismas semillas, el
mismo amarillo, el mismo rojo de despeje y las mismas lecturas (con el mismo
ruido de sensor). Los vehiculos que no han terminado al acabar el tiempo
tambien cuentan.

Uso:
    python benchmark.py --scenarios simple simple_hora_punta --horizon 3600
    python benchmark.py --checkpoint checkpoints_v2/atlas_best.pt --noise 0.05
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
from atlas.sumo_env import ATLASTrafficEnv, start_sumo
from atlas.baselines import get_baseline

SEEDS = [11, 22, 33, 44, 55]
ROOT = os.path.dirname(os.path.abspath(__file__))


def scenario_cfg(scenario: str) -> str:
    return os.path.join(ROOT, "simulations", scenario, "simulation.sumocfg")


def make_env(scenario, horizon, noise=0.05, trip_file=None, delta_time=5,
             depart_jitter=10.0, randomize_demand=False, reward_config=None):
    """El entorno de la comparativa. El entrenamiento usa esta misma funcion."""
    cfg = EnvironmentConfig(
        sumo_cfg_file=scenario_cfg(scenario),
        gui=False, max_steps=horizon, delta_time=delta_time, step_length=1.0,
        min_green_time=10, max_green_time=60, yellow_time=3, all_red_time=1,
        warmup_steps=30, use_curriculum=False,
        use_domain_randomization=noise > 0, noise_level=noise,
        randomize_demand=randomize_demand,
        depart_jitter=depart_jitter,
        tripinfo_output=trip_file,
        traffic_light_ids=["center"],
        directions=["N", "S", "E", "W"],
        edges={"N": "north_in", "S": "south_in", "E": "east_in", "W": "west_in"},
    )
    return ATLASTrafficEnv(env_config=cfg, reward_config=reward_config or RewardConfig())


def parse_trips(path):
    waits, losses, finished = [], [], 0
    for trip in ET.parse(path).getroot():
        if trip.tag != "tripinfo":
            continue
        waits.append(float(trip.get("waitingTime")))
        losses.append(float(trip.get("timeLoss")))
        if float(trip.get("arrival", "-1")) >= 0:
            finished += 1
    if not waits:
        raise RuntimeError(f"SUMO no escribio ningun vehiculo en {path}")
    return {
        "vehiculos": len(waits),
        "terminados": finished,
        "espera_media_s": float(np.mean(waits)),
        "espera_p95_s": float(np.percentile(waits, 95)),
        "espera_max_s": float(np.max(waits)),
        "tiempo_perdido_s": float(np.mean(losses)),
    }


def critical_flows(scenario):
    """Vehiculos por hora en el carril mas cargado de cada grupo (para Webster)."""
    sim_dir = os.path.dirname(scenario_cfg(scenario))
    cfg = ET.parse(scenario_cfg(scenario)).getroot()
    route_file = cfg.find("input/route-files").get("value").split(",")[0]
    net_file = cfg.find("input/net-file").get("value")
    routes = ET.parse(os.path.join(sim_dir, route_file)).getroot()
    net = ET.parse(os.path.join(sim_dir, net_file)).getroot()

    lanes = {e.get("id"): len(e.findall("lane")) for e in net.findall("edge")}
    first_edge = {r.get("id"): r.get("edges").split()[0] for r in routes.findall("route")}
    per_edge = {}
    for flow in routes.findall("flow"):
        edge = first_edge.get(flow.get("route")) or flow.get("from")
        if flow.get("vehsPerHour"):
            rate = float(flow.get("vehsPerHour"))
        elif flow.get("period"):
            rate = 3600.0 / float(flow.get("period"))
        elif flow.get("probability"):
            rate = 3600.0 * float(flow.get("probability"))
        else:
            continue
        per_edge[edge] = per_edge.get(edge, 0.0) + rate

    def lane_flow(edge):
        return per_edge.get(edge, 0.0) / max(lanes.get(edge, 1), 1)

    return {"NS": max(lane_flow("north_in"), lane_flow("south_in")),
            "EW": max(lane_flow("east_in"), lane_flow("west_in"))}


def build_policies(scenario, checkpoints):
    """Nombre -> funcion que crea la politica (una nueva por episodio)."""
    common = {"from_observation": True, "max_green_time": 60.0}
    flows = critical_flows(scenario)
    policies = {
        "Tiempo fijo 42 s": lambda: get_baseline(
            "fixed_time", green_ns=42, green_ew=42, **common),
        "Webster": lambda: get_baseline(
            "webster", critical_flows=flows, **common),
        "Actuado": lambda: get_baseline("actuated", **common),
        "Max pressure": lambda: get_baseline(
            "max_pressure", hysteresis=1.0, urgency_weight=0.0, **common),
    }
    for name, path in checkpoints.items():
        from atlas.agents import DuelingDDQNAgent
        agent = DuelingDDQNAgent.from_checkpoint(path, device="cpu")
        policies[name] = (lambda a=agent: a)
    return policies


def run_episode(policy, scenario, horizon, seed, noise, tmp_dir, **env_kwargs):
    trip_file = os.path.join(tmp_dir, f"trips_{os.getpid()}_{time.time_ns()}.xml")
    env = make_env(scenario, horizon, noise=noise, trip_file=trip_file, **env_kwargs)
    is_agent = hasattr(policy, "online_net")
    try:
        obs, info = env.reset(seed=seed)
        if not is_agent:
            policy.reset()
        done, score, changes, blocked = False, 0.0, 0, 0
        while not done:
            action = policy.select_action(obs, evaluate=True) if is_agent \
                else policy.select_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            score += reward
            changes += int(info["phase_changed"])
            blocked += int(info["traffic_data"]["emergency"])
            done = terminated or truncated
    finally:
        env.close()
    result = parse_trips(trip_file)
    os.remove(trip_file)
    result.update({"puntuacion": score, "cambios": changes,
                   "pasos_emergencia_retenida": blocked})
    return result


def run_static(scenario, horizon, seed, tmp_dir, depart_jitter=10.0):
    """Referencia: el programa fijo que trae la red, sin tocar nada."""
    trip_file = os.path.join(tmp_dir, f"trips_static_{os.getpid()}_{time.time_ns()}.xml")
    cmd = ["sumo", "-c", scenario_cfg(scenario), "--step-length", "1.0",
           "--no-warnings", "true", "--no-step-log", "true",
           "--time-to-teleport", "-1", "--seed", str(seed),
           "--random-depart-offset", str(depart_jitter),
           "--tripinfo-output", trip_file, "--tripinfo-output.write-unfinished", "true"]
    conn = start_sumo(cmd)
    try:
        for _ in range(int(horizon)):
            conn.simulationStep()
    finally:
        conn.close()
    result = parse_trips(trip_file)
    os.remove(trip_file)
    return result


def aggregate(rows):
    out = {}
    for key in rows[0]:
        values = [r[key] for r in rows]
        out[key] = {"media": float(np.mean(values)), "desv": float(np.std(values))}
    return out


def benchmark(scenarios, horizon, seeds, noise, checkpoints, include_static=True):
    results = {}
    with tempfile.TemporaryDirectory(prefix="atlas_bench_") as tmp_dir:
        for scenario in scenarios:
            results[scenario] = {}
            if include_static:
                results[scenario]["Programa de la red (sin control)"] = aggregate(
                    [run_static(scenario, horizon, s, tmp_dir) for s in seeds])
            for name, factory in build_policies(scenario, checkpoints).items():
                rows = [run_episode(factory(), scenario, horizon, s, noise, tmp_dir)
                        for s in seeds]
                results[scenario][name] = aggregate(rows)
                print(f"  {scenario:22s} {name:34s} "
                      f"{results[scenario][name]['espera_media_s']['media']:6.2f} s", flush=True)
    return results


def to_markdown(results, horizon, seeds, noise):
    lines = [f"Espera media por vehiculo, en segundos. {len(seeds)} semillas, "
             f"{horizon} s simulados, ruido de sensor {noise:.0%}.", ""]
    for scenario, methods in results.items():
        lines += [f"### {scenario}", "",
                  "| Metodo | Espera media | Desv. | Percentil 95 | Tiempo perdido | Cambios |",
                  "|---|---|---|---|---|---|"]
        ordered = sorted(methods.items(), key=lambda kv: kv[1]["espera_media_s"]["media"])
        for name, m in ordered:
            changes = f"{m['cambios']['media']:.0f}" if "cambios" in m else "-"
            lines.append(
                f"| {name} | {m['espera_media_s']['media']:.2f} | "
                f"{m['espera_media_s']['desv']:.2f} | {m['espera_p95_s']['media']:.1f} | "
                f"{m['tiempo_perdido_s']['media']:.2f} | {changes} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", nargs="+", default=["simple"])
    parser.add_argument("--horizon", type=int, default=3600)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--checkpoint", action="append", default=[],
                        help="modelo a medir; se puede repetir. Formato: ruta o nombre=ruta")
    parser.add_argument("--out", default=None, help="carpeta donde guardar json y md")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    checkpoints = {}
    for item in args.checkpoint:
        name, _, path = item.rpartition("=")
        checkpoints[name or f"ATLAS ({os.path.basename(path)})"] = path

    results = benchmark(args.scenarios, args.horizon, args.seeds, args.noise, checkpoints)
    table = to_markdown(results, args.horizon, args.seeds, args.noise)
    print()
    print(table)

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        tag = f"h{args.horizon}_ruido{int(round(args.noise * 100))}"
        with open(os.path.join(args.out, f"benchmark_{tag}.json"), "w", encoding="utf-8") as f:
            json.dump({"horizon": args.horizon, "seeds": args.seeds, "noise": args.noise,
                       "results": results}, f, indent=2, ensure_ascii=False)
        with open(os.path.join(args.out, f"benchmark_{tag}.md"), "w", encoding="utf-8") as f:
            f.write(table + "\n")


if __name__ == "__main__":
    main()
