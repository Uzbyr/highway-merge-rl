"""
Version sans interface de la grille, pour HF Jobs (ou n'importe quelle machine
distante). Lance les entraînements, les évaluations, puis pousse les artefacts
vers un dataset du Hub.

    python job.py --presets baseline tuned --seeds 3 --jobs 8

Variables d'environnement :
    HF_DATASET_REPO   dataset où pousser les résultats (sinon : pas de push)
    HF_TOKEN          jeton en écriture
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = Path(__file__).parent


def n_cpus() -> int:
    """vCPU réellement utilisables : l'affinité, bornée par le quota cgroup.

    Sur un Space ou un Job HF, le conteneur voit tous les cœurs de l'hôte (64)
    alors que son quota n'en autorise que 8 : sans cette borne, on lance trop de
    threads par processus et ils se marchent dessus.
    """
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            n = min(n, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return n


def push(repo: str, token: str) -> None:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", exist_ok=True)
    for name in ("results", "logs", "models"):
        folder = ROOT / name
        if folder.exists():
            api.upload_folder(folder_path=str(folder), path_in_repo=name,
                              repo_id=repo, repo_type="dataset",
                              ignore_patterns=["*/events.out.tfevents.*", "_runner/*"])
    print(f"Artefacts poussés vers https://huggingface.co/datasets/{repo}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--presets", nargs="+", default=["baseline", "tuned"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--train-steps", type=int, default=100_000)
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--reward", nargs="+", default=["spec"],
                        choices=["spec", "speed", "safe", "strict"],
                        help="Plusieurs pondérations : lancées en parallèle sur la même machine.")
    parser.add_argument("--jobs", type=int, default=0, help="0 = un par vCPU")
    # cpu et non auto : avec une MlpPolicy, SB3 est plus lent sur GPU que sur CPU.
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    n_runs = len(args.presets) * 4 * args.seeds * len(args.reward)  # 2 algos x 2 obs
    # Inutile de lancer plus de processus que de runs : au-delà, les cœurs
    # restants servent mieux en threads BLAS par processus.
    jobs = args.jobs or min(n_runs, max(1, n_cpus() - 1))
    threads = max(1, min(4, n_cpus() // max(jobs, 1)))
    print(f"{n_cpus()} vCPU pour {n_runs} runs -> {jobs} processus x {threads} thread(s)",
          flush=True)

    per_reward = max(1, jobs // len(args.reward))

    def cmd(reward, *extra):
        return [sys.executable, str(ROOT / "src" / "run_all.py"),
                "--presets", *args.presets,
                "--seeds", *[str(s) for s in range(args.seeds)],
                "--train-steps", str(args.train_steps),
                "--n-episodes", str(args.n_episodes),
                "--jobs", str(per_reward),
                "--device", args.device,
                "--reward", reward,
                "--log-dir", f"logs/_runner/{reward}", *extra]

    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
           "PYTHONPATH": str(ROOT / "src"), "PYTHONUNBUFFERED": "1"}

    def run_all(*extra) -> int:
        # Une grille run_all.py par pondération, toutes en même temps.
        procs = [subprocess.Popen(cmd(r, *extra), cwd=str(ROOT), env=env) for r in args.reward]
        return max(p.wait() for p in procs)

    repo, token = os.environ.get("HF_DATASET_REPO"), os.environ.get("HF_TOKEN")
    if not (repo and token):
        print("HF_DATASET_REPO ou HF_TOKEN absent : artefacts laissés sur le disque local.",
              flush=True)

    # Entraînement et évaluation sont deux appels séparés, avec un push entre les
    # deux : un job tué par son timeout ne doit pas faire perdre les
    # entraînements déjà terminés. C'est arrivé.
    code = run_all("--train-only")
    if repo and token:
        print("-- push des modèles entraînés", flush=True)
        push(repo, token)
    if code:
        return code

    code = run_all("--eval-only")
    if repo and token:
        print("-- push des résultats d'évaluation", flush=True)
        push(repo, token)
    return code


if __name__ == "__main__":
    sys.exit(main())
