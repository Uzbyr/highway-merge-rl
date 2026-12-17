---
title: Highway Merge RL
emoji: 🚗
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.26.0
app_file: app.py
pinned: false
short_description: DQN/PPO sur merge-v0, généralisation IDM → AggressiveVehicle
suggested_hardware: cpu-upgrade
suggested_storage: small
---

# Highway Merge — grille d'expériences sur Hugging Face

Lance les 24 entraînements de l'étude (2 préréglages × 2 algorithmes × 2 formats
d'observation × 3 graines) et les 48 évaluations, avec suivi en direct.

## Lire ceci avant de payer un GPU

**Cette charge n'est pas limitée par le GPU, et un GPU ne l'accélérera pas.**

- Les politiques sont des MLP `[256, 256]` : quelques centaines de milliers de
  paramètres, des lots de 64 à 128 vecteurs. Stable-Baselines3 avertit lui-même
  que `MlpPolicy` tourne généralement **plus vite sur CPU que sur GPU** — le coût
  de transfert vers la carte dépasse le gain de calcul.
- Le temps est dominé par la simulation de `highway-env` : de la physique en
  Python pur, mono-thread par environnement. Une carte graphique n'y touche pas.

Ce qui accélère réellement la grille, c'est le **nombre de vCPU** : un
entraînement par cœur, en parallèle. Sur une machine à 8 cœurs, les 24 runs de
100 000 pas prennent environ 2 h ; le même travail se répartit sur 48 cœurs en
une vingtaine de minutes.

| Matériel | vCPU | Prix/h | 24 runs × 100k pas |
|---|---|---|---|
| CPU Basic | 2 | gratuit | ~8 h |
| **CPU Upgrade** | **8** | **0,03 $** | **~2 h — le meilleur rapport ici** |
| Nvidia T4 medium | 8 | 0,60 $ | ~2 h (le GPU ne sert à rien) |
| 4× Nvidia L4 | 48 | 3,80 $ | ~25 min |
| 8× Nvidia L40S | 192 | 23,50 $ | ~10 min (surdimensionné) |

Autrement dit : payer un GPU revient à acheter les vCPU qui viennent avec. Si
l'objectif est d'aller vite, `4x Nvidia L4` à 3,80 $/h coûte environ **1,60 $**
pour la grille complète. Si l'objectif est de dépenser le moins possible,
`CPU Upgrade` à 0,03 $/h coûte **6 centimes** pour le même résultat en 2 h.

Tarifs et configurations relevés sur la
[page matériel des Spaces](https://huggingface.co/docs/hub/spaces-gpus) — à
revérifier, ils changent.

`gradio` n'apparaît pas dans `requirements.txt` : le Space installe la version
déclarée par `sdk_version` dans l'en-tête ci-dessus (6.26.0, celle sur laquelle
l'application a été testée). Pour lancer l'app en local, installer gradio à part.

## Déployer

```bash
# depuis la racine du projet
hf auth login
hf repo create <votre-compte>/highway-merge-rl --repo-type space --space_sdk gradio

git clone https://huggingface.co/spaces/<votre-compte>/highway-merge-rl /tmp/space
cp hf_space/{app.py,job.py,requirements.txt,packages.txt,README.md} /tmp/space/
cp -r src /tmp/space/src

cd /tmp/space && git add -A && git commit -m "Grille highway-merge" && git push
```

Ou, plus court, avec le script fourni :

```bash
./hf_space/deploy.sh <votre-compte>/highway-merge-rl
```

Puis, dans les *Settings* du Space :

- **Hardware** → `CPU upgrade` (ou `4x Nvidia L4` si la vitesse prime) ;
- **Persistent storage** → `small`, sinon les modèles disparaissent au
  redémarrage ;
- **Variables** → `HF_DATASET_REPO = <votre-compte>/highway-merge-results` ;
- **Secrets** → `HF_TOKEN`, un jeton en écriture, pour que les artefacts soient
  poussés vers ce dataset à la fin de la grille.

## Une alternative souvent meilleure : HF Jobs

Un Space est fait pour héberger une application qui tourne en continu. Pour un
calcul par lots qui se termine, [HF Jobs](https://huggingface.co/docs/hub/jobs-overview)
est plus adapté — pas d'interface à maintenir, la facturation s'arrête à la fin
du script :

```bash
hf jobs run --flavor cpu-upgrade --timeout 4h \
  --secrets HF_TOKEN \
  --env HF_DATASET_REPO=<votre-compte>/highway-merge-results \
  python:3.12 \
  bash -c "pip install -r https://huggingface.co/spaces/<votre-compte>/highway-merge-rl/raw/main/requirements.txt && python job.py"
```

`hf jobs hardware` liste les flavors disponibles. Le script `job.py` fourni ici
fait la même chose que le Space, sans interface.
