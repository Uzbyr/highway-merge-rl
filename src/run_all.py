"""
Grille d'expériences complète.

    python src/run_all.py                      # entraînement + évaluation, 3 graines
    python src/run_all.py --presets tuned      # seulement le préréglage réglé
    python src/run_all.py --eval-only          # ré-évalue les runs déjà entraînés
    python src/run_all.py --jobs 6             # 6 entraînements en parallèle

Les runs sont lancés en sous-processus parallèles ; chacun est bridé à un thread
BLAS pour éviter que 6 processus PyTorch ne se disputent les 8 cœurs.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import run_name  # noqa: E402

ALGOS = ["DQN", "PPO"]
OBSERVATIONS = ["Kinematics", "TimeToCollision"]
SEEDS = [0, 1, 2]

ENV = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
       "TOKENIZERS_PARALLELISM": "false"}


def run(cmd, log_path):
    with open(log_path, "w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=ENV)
    status = "ok" if result.returncode == 0 else f"ÉCHEC ({result.returncode})"
    print(f"  [{status}] {' '.join(cmd[2:])}", flush=True)
    return result.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--presets", nargs="+", default=["baseline", "tuned"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--frame-stack", type=int, default=1)
    parser.add_argument("--reward", default="spec", choices=["spec", "speed", "safe", "strict"])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--train-only", action="store_true",
                        help="S'arrête après l'entraînement, sans enchaîner sur l'évaluation.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--train-steps", type=int, default=100_000)
    parser.add_argument("--log-dir", default="logs/_runner")
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    python = sys.executable

    grid = [(preset, algo, obs, seed)
            for preset in args.presets
            for algo in ALGOS
            for obs in OBSERVATIONS
            for seed in args.seeds]

    if not args.eval_only:
        print(f"Entraînement : {len(grid)} runs, {args.jobs} en parallèle", flush=True)
        jobs = []
        for preset, algo, obs, seed in grid:
            name = run_name(algo, obs, "IDM", preset, args.frame_stack, seed, args.reward)
            cmd = [python, "src/train.py", "--algo", algo, "--obs", obs,
                   "--vehicle", "IDM", "--preset", preset, "--seed", str(seed),
                   "--frame-stack", str(args.frame_stack), "--device", args.device,
                   "--reward", args.reward,
                   "--train-steps", str(args.train_steps)]
            jobs.append((cmd, os.path.join(args.log_dir, f"train_{name}.log")))
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            codes = list(pool.map(lambda j: run(*j), jobs))
        if any(codes):
            print("Des entraînements ont échoué, voir les logs.", flush=True)

    if args.train_only:
        return

    print(f"\nÉvaluation : {len(grid)} runs x 2 types de véhicules", flush=True)
    jobs = []
    for preset, algo, obs, seed in grid:
        name = run_name(algo, obs, "IDM", preset, args.frame_stack, seed, args.reward)
        cmd = [python, "src/evaluate.py", "--run", name,
               "--n-episodes", str(args.n_episodes)]
        jobs.append((cmd, os.path.join(args.log_dir, f"eval_{name}.log")))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda j: run(*j), jobs))


if __name__ == "__main__":
    main()
