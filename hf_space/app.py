"""
Space Hugging Face : lance la grille d'expériences highway-merge et affiche les
résultats.

À savoir avant de choisir le matériel : cette charge n'est **pas** limitée par le
GPU. Les politiques sont des MLP [256, 256] — quelques centaines de milliers de
paramètres — et le temps est dominé par la simulation Python de `highway-env`,
qui est mono-thread par environnement. Ce qui accélère la grille, c'est le nombre
de **vCPU**, pas la présence d'une carte. Voir README.md pour le détail.
"""
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

# highway-env importe pygame : sans écran, il faut un driver vidéo factice.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).parent
SRC = ROOT / "src"
# Un Space créé depuis l'interface web reçoit plus facilement un zip qu'un dossier :
# si src/ manque mais que src.zip est là, on le décompresse au démarrage.
if not SRC.exists() and (ROOT / "src.zip").exists():
    with zipfile.ZipFile(ROOT / "src.zip") as _zf:
        _zf.extractall(ROOT)
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"

ALGOS = ["DQN", "PPO"]
OBSERVATIONS = ["Kinematics", "TimeToCollision"]

# Dépôt de données où pousser les artefacts, pour qu'ils survivent à un
# redémarrage du Space. Renseigner HF_DATASET_REPO et le secret HF_TOKEN.
DATASET_REPO = os.environ.get("HF_DATASET_REPO", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()

_state = {"proc": None, "lines": [], "started": None}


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


def hardware_banner() -> str:
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "aucun"
    except Exception:
        gpu = "torch indisponible"
    return (f"**Matériel détecté** — {n_cpus()} vCPU · GPU : {gpu}\n\n"
            "Le facteur limitant est le nombre de vCPU : la grille lance un "
            "entraînement par cœur et chaque entraînement est dominé par la "
            "simulation `highway-env`, en Python et mono-thread. Un GPU "
            "n'accélère pas des MLP de cette taille — Stable-Baselines3 le "
            "signale d'ailleurs lui-même pour `MlpPolicy`.")


def _pump(proc):
    """Consomme la sortie du sous-processus dans un thread dédié."""
    for raw in iter(proc.stdout.readline, ""):
        line = raw.rstrip()
        if line:
            _state["lines"].append(line)
    proc.stdout.close()


def progress_table() -> pd.DataFrame:
    rows = []
    for meta in sorted(MODELS.glob("*/meta.json")):
        run = meta.parent.name
        steps = ""
        logs = list((LOGS / "_runner").rglob(f"train_{run}.log"))
        log = logs[0] if logs else None
        if log is not None:
            for line in reversed(log.read_text(errors="ignore").splitlines()):
                if "total_timesteps" in line:
                    steps = line.split("|")[-2].strip()
                    break
        rows.append({"run": run,
                     "pas": steps,
                     "terminé": (meta.parent / "final_model.zip").exists()})
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["run", "pas", "terminé"])


def results_table() -> pd.DataFrame:
    import json
    rows = []
    for path in sorted(RESULTS.glob("*_test_*.json")):
        r = json.loads(path.read_text())
        rows.append({"préréglage": r.get("preset", "?"),
                     "récompense poids": r.get("reward", "spec"),
                     "paire": f"{r['algo']} + {r['obs']}",
                     "graine": r.get("train_seed", 0),
                     "test": r["test_vehicle"],
                     "récompense": round(r["mean_reward"], 2),
                     "récomp./pas": round(r.get("mean_reward_per_step", float("nan")), 3),
                     "collisions": f"{r['crash_rate']:.0%}",
                     "durée": r["mean_length"]})
    if not rows:
        return pd.DataFrame(columns=["préréglage", "paire", "graine", "test"])
    return pd.DataFrame(rows).sort_values(["préréglage", "paire", "test", "graine"])


def make_archive() -> str:
    out = ROOT / "highway_merge_artifacts.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder, patterns in [(RESULTS, ["*.json", "*.csv", "figures/*.png"]),
                                 (LOGS, ["*/evaluations.npz", "*/meta.json"]),
                                 (MODELS, ["*/best_model.zip", "*/meta.json"])]:
            for pattern in patterns:
                for path in folder.glob(pattern):
                    zf.write(path, path.relative_to(ROOT))
    return str(out)


def push_to_hub() -> str:
    if not (DATASET_REPO and HF_TOKEN):
        return "Pas de push : renseigner la variable HF_DATASET_REPO et le secret HF_TOKEN."
    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    api.create_repo(DATASET_REPO, repo_type="dataset", exist_ok=True)
    for folder in (RESULTS, LOGS, MODELS):
        if folder.exists():
            api.upload_folder(folder_path=str(folder), path_in_repo=folder.name,
                              repo_id=DATASET_REPO, repo_type="dataset",
                              ignore_patterns=["*/events.out.tfevents.*", "_runner/*"])
    return f"Artefacts poussés vers https://huggingface.co/datasets/{DATASET_REPO}"


def launch(presets, rewards, seeds, train_steps, jobs, n_episodes, device, do_push):
    if _state["proc"] and _state["proc"].poll() is None:
        yield "Une grille tourne déjà.", progress_table(), results_table(), None
        return
    if not presets or not rewards:
        yield "Sélectionner au moins un préréglage et une récompense.", progress_table(), results_table(), None
        return

    _state["lines"] = []
    _state["started"] = time.time()
    # job.py enchaîne entraînement puis évaluation, une grille par récompense en
    # parallèle, et pousse vers HF_DATASET_REPO si le secret HF_TOKEN existe.
    cmd = [sys.executable, str(ROOT / "job.py"),
           "--presets", *presets,
           "--reward", *rewards,
           "--seeds", str(int(seeds)),
           "--train-steps", str(int(train_steps)),
           "--jobs", str(int(jobs)),
           "--n-episodes", str(int(n_episodes)),
           "--device", device]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if not do_push:
        env.pop("HF_DATASET_REPO", None)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    _state["proc"] = proc
    threading.Thread(target=_pump, args=(proc,), daemon=True).start()

    n_runs = len(presets) * len(rewards) * len(ALGOS) * len(OBSERVATIONS) * int(seeds)
    while proc.poll() is None:
        elapsed = time.time() - _state["started"]
        header = (f"{n_runs} runs · {int(elapsed // 60)} min {int(elapsed % 60):02d} s écoulées\n\n"
                  + "\n".join(_state["lines"][-25:]))
        yield header, progress_table(), results_table(), None
        time.sleep(5)

    tail = "\n".join(_state["lines"][-25:])
    message = f"Terminé en {int((time.time() - _state['started']) // 60)} min.\n\n{tail}"
    # job.py a déjà poussé vers le Hub si HF_DATASET_REPO et HF_TOKEN sont définis.
    yield message, progress_table(), results_table(), make_archive()


with gr.Blocks(title="Highway Merge — grille d'expériences") as demo:
    gr.Markdown("# Highway Merge — apprentissage et généralisation\n"
                "Entraîne DQN et PPO sur `merge-v0` avec les observations Kinematics et "
                "TimeToCollision, puis évalue la généralisation `IDMVehicle` → `AggressiveVehicle`.")
    gr.Markdown(hardware_banner())

    with gr.Row():
        presets = gr.CheckboxGroup(["baseline", "tuned"], value=["baseline", "tuned"],
                                   label="Préréglages d'hyperparamètres")
        rewards = gr.CheckboxGroup(["spec", "speed", "safe", "strict"], value=["safe", "strict"],
                                   label="Pondérations de la récompense (voir src/config.py)")
        seeds = gr.Slider(1, 5, value=3, step=1, label="Graines par configuration")
        jobs = gr.Slider(1, 48, value=max(1, n_cpus() - 1), step=1,
                         label="Entraînements en parallèle (≈ nombre de vCPU)")
    with gr.Row():
        train_steps = gr.Slider(10_000, 300_000, value=100_000, step=10_000,
                                label="Pas d'entraînement par run")
        n_episodes = gr.Slider(10, 200, value=50, step=10, label="Épisodes de test")
        device = gr.Radio(["auto", "cpu", "cuda"], value="cpu", label="Device torch",
                          info="cpu est le bon choix ici : les MLP sont trop petits pour un GPU.")
    do_push = gr.Checkbox(value=bool(DATASET_REPO), label="Pousser les artefacts vers le dataset Hub à la fin")

    start = gr.Button("Lancer la grille", variant="primary")
    status = gr.Textbox(label="Journal", lines=14, max_lines=14)
    with gr.Row():
        progress = gr.Dataframe(label="Runs", wrap=True)
        results = gr.Dataframe(label="Résultats", wrap=True)
    with gr.Row():
        refresh = gr.Button("Rafraîchir les tableaux")
        pack = gr.Button("Préparer le zip des artefacts")
    archive = gr.File(label="Artefacts (zip)")
    refresh.click(lambda: (progress_table(), results_table()), None, [progress, results])
    pack.click(make_archive, None, archive)

    start.click(launch, [presets, rewards, seeds, train_steps, jobs, n_episodes, device, do_push],
                [status, progress, results, archive])
    demo.load(lambda: (progress_table(), results_table()), None, [progress, results])

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
