"""
Train DQN or PPO on merge-v0 for a given (obs_type, vehicle_type) pair.

Usage:
    python src/train.py --algo DQN --obs Kinematics --vehicle IDM
    python src/train.py --algo PPO --obs TimeToCollision --preset tuned
    python src/train.py --algo DQN --obs TimeToCollision --preset tuned --frame-stack 4
"""
import argparse
import json
import os

import gymnasium as gym
import highway_env  # noqa: F401 — registers envs
from gymnasium.wrappers import FlattenObservation, FrameStackObservation
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from config import VEHICLE_AGGRESSIVE, VEHICLE_IDM, make_config
from hyperparams import PRESETS

ALGOS = {"DQN": DQN, "PPO": PPO}
VEHICLES = {"IDM": VEHICLE_IDM, "Aggressive": VEHICLE_AGGRESSIVE}

TRAIN_STEPS = 100_000
EVAL_FREQ = 5_000       # en pas d'environnement
N_EVAL_EPISODES = 10


def run_name(algo: str, obs: str, vehicle: str, preset: str = "baseline",
             frame_stack: int = 1, seed: int = 0, reward: str = "spec") -> str:
    """`DQN_Kinematics_IDM_baseline_s0`, `PPO_TimeToCollision_IDM_tuned_speed_s2`, ..."""
    name = f"{algo}_{obs}_{vehicle}_{preset}"
    if reward != "spec":
        name += f"_{reward}"
    if frame_stack > 1:
        name += f"_stack{frame_stack}"
    return f"{name}_s{seed}"


def make_env(obs_type: str, vehicle_key: str, frame_stack: int = 1, seed: int | None = None,
             reward: str = "spec"):
    cfg = make_config(obs_type, VEHICLES[vehicle_key], reward)

    def _init():
        env = gym.make("merge-v0", render_mode=None)
        env.unwrapped.configure(cfg)
        # reset() avant d'empiler : highway-env ne recalcule son observation_space
        # qu'au reset, et FrameStackObservation lit cet espace à la construction.
        env.reset(seed=seed)
        if frame_stack > 1:
            # Empile les `frame_stack` dernières observations : donne à l'agent
            # l'information de vitesse relative que TimeToCollision n'expose pas.
            env = FlattenObservation(FrameStackObservation(env, frame_stack))
            env.reset(seed=seed)
        return Monitor(env)

    return _init


def train(algo_name: str, obs_type: str, vehicle_key: str, preset: str = "baseline",
          frame_stack: int = 1, seed: int = 0, train_steps: int = TRAIN_STEPS,
          device: str = "auto", reward: str = "spec"):
    name = run_name(algo_name, obs_type, vehicle_key, preset, frame_stack, seed, reward)
    log_dir = os.path.join("logs", name)
    model_dir = os.path.join("models", name)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    kwargs = dict(PRESETS[preset][algo_name])
    n_envs = kwargs.pop("n_envs", 1)

    env = DummyVecEnv([make_env(obs_type, vehicle_key, frame_stack, seed + i, reward)
                       for i in range(n_envs)])
    eval_env = DummyVecEnv([make_env(obs_type, vehicle_key, frame_stack, 10_000 + seed, reward)])

    # Note : avec une MlpPolicy, SB3 tourne plus vite sur CPU que sur GPU — les
    # réseaux sont minuscules et le coût est dominé par la simulation de l'env.
    model = ALGOS[algo_name](env=env, verbose=1, seed=seed, device=device,
                             tensorboard_log=log_dir, **kwargs)

    # EvalCallback compte les *appels*, soit un tous les n_envs pas d'environnement.
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=model_dir,
        log_path=log_dir,
        eval_freq=max(EVAL_FREQ // n_envs, 1),
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
    )

    model.learn(total_timesteps=train_steps, callback=eval_callback, progress_bar=True)
    model.save(os.path.join(model_dir, "final_model"))

    # Métadonnées : évite d'avoir à ré-analyser le nom du run en aval.
    with open(os.path.join(model_dir, "meta.json"), "w") as f:
        json.dump({"algo": algo_name, "obs": obs_type, "train_vehicle": vehicle_key,
                   "preset": preset, "frame_stack": frame_stack, "seed": seed,
                   "reward": reward, "n_envs": n_envs, "train_steps": train_steps,
                   "hyperparams": {k: str(v) for k, v in kwargs.items()}}, f, indent=2)
    with open(os.path.join(log_dir, "meta.json"), "w") as f:
        json.dump({"algo": algo_name, "obs": obs_type, "train_vehicle": vehicle_key,
                   "preset": preset, "frame_stack": frame_stack, "seed": seed,
                   "reward": reward}, f, indent=2)

    print(f"Saved to {model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["DQN", "PPO"], required=True)
    parser.add_argument("--obs", choices=["Kinematics", "TimeToCollision"], required=True)
    parser.add_argument("--vehicle", choices=["IDM", "Aggressive"], default="IDM")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="baseline")
    parser.add_argument("--frame-stack", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--reward", default="spec", choices=["spec", "speed", "safe", "strict"])
    args = parser.parse_args()
    train(args.algo, args.obs, args.vehicle, args.preset, args.frame_stack,
          args.seed, args.train_steps, args.device, args.reward)
