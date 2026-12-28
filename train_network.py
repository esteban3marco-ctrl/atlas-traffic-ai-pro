"""
ATLAS - Entrenamiento con varios cruces
========================================
Un solo modelo, compartido por todos los semaforos. Cada semaforo ve su cruce
(las 26 medidas de siempre) y ademas lo que hacen sus vecinos (20 medidas
mas): si el cruce de antes le esta mandando trafico, cuanta cola tiene y
cuanto sitio queda en la calle por la que sale el suyo.

Cada semaforo cobra por la espera en su cruce y por una parte de la de sus
vecinos, para que no resuelva lo suyo a costa del de al lado.

Parte del modelo de un cruce (checkpoints_v2/atlas_v2.pt): las entradas nuevas
empiezan a cero, asi que el primer dia se comporta igual que el.

Uso:
    python train_network.py --episodes 120 --out checkpoints_v2/red1 --seed 1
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

from atlas.config import AgentConfig
from atlas.agents import DuelingDDQNAgent
from benchmark_network import Agent, make_network_env, run_network_episode

TRAIN_SCENARIOS = ["doble", "arteria4", "arteria4_punta", "malla3x3", "malla3x3_punta"]
VALIDATION = [(s, 101) for s in TRAIN_SCENARIOS]
STATE_DIM = 46


def make_agent(total_steps, lr, gamma, init=None, device="cpu"):
    cfg = AgentConfig(
        algorithm="dueling_ddqn", state_dim=STATE_DIM, action_dim=4,
        hidden_dims=[256, 256, 128],
        lr=lr, gamma=gamma, tau=0.005, target_update_freq=1,
        batch_size=64, buffer_size=300_000, min_buffer_size=3_000,
        n_step=1,                    # las transiciones de varios semaforos van mezcladas
        per_alpha=0.6, per_beta_start=0.4, per_beta_frames=total_steps,
        use_noisy_nets=True, noisy_sigma=0.5, num_atoms=1,
        use_transformer=False, use_layer_norm=True, use_world_model=False,
        max_grad_norm=10.0,
    )
    agent = DuelingDDQNAgent(state_dim=STATE_DIM, action_dim=4, config=cfg, device=device)
    if init:
        old = torch.load(init, map_location="cpu", weights_only=False)["online_net"]
        new = agent.online_net.state_dict()
        for key, value in old.items():
            if key not in new:
                continue
            if new[key].shape == value.shape:
                new[key] = value.clone()
            elif key.endswith("weight_mu"):        # first layer: new inputs start at zero
                new[key].zero_()
                new[key][:, :value.shape[1]] = value
            elif key.endswith("weight_sigma"):
                new[key][:, :value.shape[1]] = value
        agent.online_net.load_state_dict(new)
        agent.target_net.load_state_dict(new)
    return agent


def validate(agent, horizon, noise, tmp_dir):
    waits = [run_network_episode(lambda env: Agent(agent, STATE_DIM), scenario, horizon,
                                 seed, noise, tmp_dir)["espera_media_s"]
             for scenario, seed in VALIDATION]
    return float(np.mean(waits)), waits


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--horizon", type=int, default=1800)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--cooperation", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--init", default="checkpoints_v2/atlas_v2.pt",
                        help="modelo de un cruce del que partir ('' para empezar de cero)")
    parser.add_argument("--out", default="checkpoints_v2/red")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--transitions-per-update", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(os.path.join(args.out, "training_log.txt"), encoding="utf-8")])
    for noisy in ("ATLAS.Env", "ATLAS.Agent", "ATLAS.Baseline"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log = logging.getLogger("train")

    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    agent = make_agent(args.episodes * (args.horizon // 5) * 2, args.lr, args.gamma,
                       init=args.init or None)
    history = {"args": vars(args), "episodes": [], "validation": []}
    best_wait, pending, started = float("inf"), 0, time.time()

    with tempfile.TemporaryDirectory(prefix="atlas_trainnet_") as tmp_dir:
        if args.init:
            mean_wait, waits = validate(agent, args.horizon, args.noise, tmp_dir)
            history["validation"].append({"episode": 0, "espera_media_s": mean_wait, "detalle": waits})
            best_wait = mean_wait
            agent.save(os.path.join(args.out, "atlas_best.pt"))
            log.info(f"Punto de partida | validacion {mean_wait:6.2f} s {['%.1f' % w for w in waits]}")

        for episode in range(args.episodes):
            scenario = TRAIN_SCENARIOS[episode % len(TRAIN_SCENARIOS)]
            env = make_network_env(scenario, args.horizon, noise=args.noise,
                                   randomize_demand=True, cooperation=args.cooperation)
            try:
                obs, _ = env.reset(seed=int(rng.integers(1, 2 ** 30)))
                done, ep_reward, steps = False, 0.0, 0
                while not done:
                    actions = list(agent.select_action(obs))
                    next_obs, _, terminated, truncated, info = env.step(actions)
                    done = terminated or truncated
                    rewards = info["agent_rewards"]
                    for i in range(len(actions)):
                        agent.store_transition(obs[i], int(actions[i]), float(rewards[i]),
                                               next_obs[i], terminated)
                    pending += len(actions)
                    while pending >= args.transitions_per_update:
                        agent.train_step()
                        pending -= args.transitions_per_update
                    ep_reward += float(np.mean(rewards))
                    steps += 1
                    obs = next_obs
            finally:
                env.close()
            history["episodes"].append({"episode": episode + 1, "scenario": scenario,
                                        "reward": ep_reward, "steps": steps})

            if (episode + 1) % args.eval_every == 0 or episode + 1 == args.episodes:
                mean_wait, waits = validate(agent, args.horizon, args.noise, tmp_dir)
                history["validation"].append(
                    {"episode": episode + 1, "espera_media_s": mean_wait, "detalle": waits})
                marker = ""
                if mean_wait < best_wait:
                    best_wait = mean_wait
                    agent.save(os.path.join(args.out, "atlas_best.pt"))
                    marker = "  << mejor"
                log.info(f"Ep {episode + 1:4d}/{args.episodes} | validacion {mean_wait:6.2f} s "
                         f"{['%.1f' % w for w in waits]} | "
                         f"{(time.time() - started) / 60:5.1f} min{marker}")
                with open(os.path.join(args.out, "training_history.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(history, f, indent=1)

    log.info(f"Hecho: {args.episodes} episodios, mejor validacion {best_wait:.2f} s, "
             f"{(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
