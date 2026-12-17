"""
Evaluate a trained run on IDM and Aggressive vehicle configs.

The same fixed list of seeds is replayed for every (run, test_vehicle) pair so
that the in-distribution / out-of-distribution comparison is paired and
reproducible across runs.

Usage:
    python src/evaluate.py --run DQN_Kinematics_IDM_baseline_s0
    python src/evaluate.py --algo PPO --obs Kinematics --preset tuned --seed 1
"""
import argparse
import json
import os

import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np
from gymnasium.wrappers import FlattenObservation, FrameStackObservation
from stable_baselines3 import DQN, PPO

from config import VEHICLE_AGGRESSIVE, VEHICLE_IDM, make_config
from train import run_name

ALGOS = {"DQN": DQN, "PPO": PPO}
VEHICLES = {"IDM": VEHICLE_IDM, "Aggressive": VEHICLE_AGGRESSIVE}

N_EVAL = 50
BASE_SEED = 1000


def load_meta(run: str) -> dict:
    with open(os.path.join("models", run, "meta.json")) as f:
        return json.load(f)


def make_eval_env(obs_type: str, test_vehicle: str, frame_stack: int, reward: str = "spec"):
    env = gym.make("merge-v0", render_mode=None)
    env.unwrapped.configure(make_config(obs_type, VEHICLES[test_vehicle], reward))
    env.reset()
    if frame_stack > 1:
        env = FlattenObservation(FrameStackObservation(env, frame_stack))
    return env


def evaluate(run: str, test_vehicle: str, n_episodes: int = N_EVAL):
    meta = load_meta(run)
    model_path = os.path.join("models", run, "best_model.zip")
    if not os.path.exists(model_path):
        model_path = os.path.join("models", run, "final_model.zip")
    model = ALGOS[meta["algo"]].load(model_path)

    # On évalue dans les conditions d'entraînement du run : un modèle appris
    # avec la récompense `speed` est jugé sur cette même récompense.
    env = make_eval_env(meta["obs"], test_vehicle, meta.get("frame_stack", 1),
                        meta.get("reward", "spec"))

    # Mêmes graines pour tous les runs et les deux types de véhicules
    # -> comparaison appariée.
    rewards, lengths, crashes, speeds = [], [], [], []
    for seed in (BASE_SEED + i for i in range(n_episodes)):
        obs, _ = env.reset(seed=seed)
        ego = env.unwrapped.vehicle
        done = False
        ep_reward, ep_len, crashed, ep_speeds = 0.0, 0, False, []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_len += 1
            ep_speeds.append(float(ego.speed))
            done = terminated or truncated
            if info.get("crashed", False):
                crashed = True
        rewards.append(float(ep_reward))
        lengths.append(int(ep_len))
        crashes.append(int(crashed))
        speeds.append(float(np.mean(ep_speeds)))
    env.close()

    r = np.asarray(rewards)
    results = {
        "run": run,
        "algo": meta["algo"],
        "obs": meta["obs"],
        "preset": meta.get("preset", "baseline"),
        "frame_stack": meta.get("frame_stack", 1),
        "reward": meta.get("reward", "spec"),
        "train_seed": meta.get("seed", 0),
        "train_vehicle": meta["train_vehicle"],
        "test_vehicle": test_vehicle,
        "model_path": model_path,
        "mean_reward": float(r.mean()),
        "std_reward": float(r.std()),
        "sem_reward": float(r.std(ddof=1) / np.sqrt(len(r))),
        "mean_length": float(np.mean(lengths)),
        "crash_rate": float(np.mean(crashes)),
        "mean_reward_per_step": float(np.mean(r / np.asarray(lengths))),
        # Vitesse moyenne de l'ego : révèle les politiques qui freinent en
        # permanence pour allonger l'épisode et gonfler la récompense cumulée.
        "mean_speed": float(np.mean(speeds)),
        "n_episodes": n_episodes,
        "base_seed": BASE_SEED,
        "episode_rewards": rewards,
        "episode_lengths": lengths,
        "episode_crashed": crashes,
        "episode_speeds": speeds,
    }

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", f"{run}_test_{test_vehicle}.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps({k: v for k, v in results.items()
                      if not k.startswith("episode_")}, indent=2), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Nom de run complet (sinon reconstruit depuis les options)")
    parser.add_argument("--algo", choices=["DQN", "PPO"])
    parser.add_argument("--obs", choices=["Kinematics", "TimeToCollision"])
    parser.add_argument("--vehicle", choices=["IDM", "Aggressive"], default="IDM")
    parser.add_argument("--preset", default="baseline")
    parser.add_argument("--frame-stack", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reward", default="spec", choices=["spec", "speed", "safe", "strict"])
    parser.add_argument("--n-episodes", type=int, default=N_EVAL)
    args = parser.parse_args()

    run = args.run or run_name(args.algo, args.obs, args.vehicle, args.preset,
                               args.frame_stack, args.seed, args.reward)
    for test_v in ["IDM", "Aggressive"]:
        evaluate(run, test_v, args.n_episodes)
