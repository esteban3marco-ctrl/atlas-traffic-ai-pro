"""
ATLAS - Entrenamiento
======================
Entrena el agente en el mismo entorno que usa la comparativa (benchmark.py),
con ruido de sensor y con la cantidad de trafico variando en cada episodio.

El mejor modelo se elige por la espera media real de los vehiculos en
episodios de validacion con semillas fijas, no por la recompensa de un
episodio de entrenamiento. Las semillas de validacion son distintas de las de
la comparativa final.

Si un episodio falla, el entrenamiento se para y ensena el error.

Uso:
    python train.py --episodes 600 --out checkpoints_v2 --seed 1
"""

import argparse
import json
import logging
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas.config import AgentConfig, RewardConfig
from atlas.agents import DuelingDDQNAgent
from benchmark import make_env, run_episode

TRAIN_SCENARIOS = [
    "simple", "simple_hora_punta", "simple_noche",
    "hora_punta", "noche",
    "simple_emergencias", "emergencias", "evento",
    "complejo", "avenida", "cruce_t",
]
VALIDATION = [("simple", 101), ("simple", 202),
              ("simple_hora_punta", 101), ("simple_hora_punta", 202),
              ("hora_punta", 101), ("emergencias", 101), ("noche", 101),
              ("cruce_t", 101)]


def make_agent(total_steps, lr, gamma, device="cpu"):
    cfg = AgentConfig(
        algorithm="dueling_ddqn", state_dim=26, action_dim=4,
        hidden_dims=[256, 256, 128],
        lr=lr, gamma=gamma, tau=0.005, target_update_freq=1,
        batch_size=64, buffer_size=200_000, min_buffer_size=2_000,
        n_step=3, per_alpha=0.6, per_beta_start=0.4, per_beta_frames=total_steps,
        use_noisy_nets=True, noisy_sigma=0.5,
        num_atoms=1,                 # Double DQN con perdida de Huber
        use_transformer=False, use_layer_norm=True, use_world_model=False,
        max_grad_norm=10.0,
    )
    return DuelingDDQNAgent(state_dim=26, action_dim=4, config=cfg, device=device)


def validate(agent, horizon, noise, tmp_dir):
    waits = []
    for scenario, seed in VALIDATION:
        result = run_episode(agent, scenario, horizon, seed, noise, tmp_dir)
        waits.append(result["espera_media_s"])
    return float(np.mean(waits)), waits


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--horizon", type=int, default=1800)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--out", default="checkpoints_v2")
    parser.add_argument("--scenarios", nargs="+", default=TRAIN_SCENARIOS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--train-every", type=int, default=2,
                        help="pasos del entorno por cada paso de aprendizaje")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(os.path.join(args.out, "training.log"), encoding="utf-8")])
    for noisy in ("ATLAS.Env", "ATLAS.Agent", "ATLAS.Baseline"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log = logging.getLogger("train")

    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    steps_per_episode = args.horizon // 5
    agent = make_agent(args.episodes * steps_per_episode, args.lr, args.gamma)
    reward_config = RewardConfig()

    history = {"args": vars(args), "episodes": [], "validation": []}
    best_wait = float("inf")
    total_steps = 0
    started = time.time()

    with tempfile.TemporaryDirectory(prefix="atlas_train_") as tmp_dir:
        for episode in range(args.episodes):
            scenario = args.scenarios[episode % len(args.scenarios)]
            env = make_env(scenario, args.horizon, noise=args.noise,
                           randomize_demand=True, reward_config=reward_config)
            try:
                obs, _ = env.reset(seed=int(rng.integers(1, 2 ** 30)))
                done, ep_reward, steps = False, 0.0, 0
                while not done:
                    action = agent.select_action(obs)
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    # Cortar por tiempo no es un final real: el valor sigue
                    agent.store_transition(obs, action, reward, next_obs, terminated)
                    total_steps += 1
                    if total_steps % args.train_every == 0:
                        agent.train_step()
                    ep_reward += reward
                    steps += 1
                    obs = next_obs
            finally:
                env.close()

            metrics = info.get("episode_metrics", {})
            history["episodes"].append({
                "episode": episode + 1, "scenario": scenario, "reward": ep_reward,
                "steps": steps, "delay_s": metrics.get("total_wait_time", 0.0),
                "changes": metrics.get("phase_changes", 0)})

            if (episode + 1) % args.eval_every == 0 or episode + 1 == args.episodes:
                mean_wait, waits = validate(agent, args.horizon, args.noise, tmp_dir)
                history["validation"].append(
                    {"episode": episode + 1, "espera_media_s": mean_wait, "detalle": waits})
                marker = ""
                if mean_wait < best_wait:
                    best_wait = mean_wait
                    agent.save(os.path.join(args.out, "atlas_best.pt"))
                    marker = "  << mejor"
                recent = np.mean([e["reward"] for e in history["episodes"][-args.eval_every:]])
                log.info(f"Ep {episode + 1:4d}/{args.episodes} | recompensa media {recent:8.1f} | "
                         f"validacion {mean_wait:6.2f} s {['%.1f' % w for w in waits]} | "
                         f"{(time.time() - started) / 60:5.1f} min{marker}")
                with open(os.path.join(args.out, "training_history.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(history, f, indent=1)

    agent.save(os.path.join(args.out, "atlas_final.pt"))
    log.info(f"Hecho: {args.episodes} episodios, mejor validacion {best_wait:.2f} s, "
             f"{(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
