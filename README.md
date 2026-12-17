# Highway Merge — étude (algorithme × format d'observation) et généralisation

Étude de 4 paires (algorithme, format d'observation) sur l'environnement
[`merge-v0`](https://highway-env.farama.org/environments/merge/) de `highway-env`, avec analyse de la
**généralisation à des comportements non vus pendant l'entraînement** : les modèles sont entraînés
face à des `IDMVehicle` puis testés face à des `AggressiveVehicle`.

| # | Algorithme | Observation |
|---|---|---|
| 1 | DQN | Kinematics |
| 2 | DQN | TimeToCollision |
| 3 | PPO | Kinematics |
| 4 | PPO | TimeToCollision |

L'analyse complète est dans **[`notebooks/analysis.ipynb`](notebooks/analysis.ipynb)** (exécuté,
sorties incluses).

---

## Le résultat principal est un résultat négatif

**La récompense cumulée de `merge-v0` mesure surtout la lenteur.** Sur les 48 évaluations de l'étude :

```
corr(récompense cumulée, vitesse de l'ego)   = -0,91
corr(récompense cumulée, durée d'épisode)    = +0,96
```

La cause est structurelle. `merge-v0` termine l'épisode quand l'ego dépasse la bretelle
(`position[0] > 370`) et ne tronque jamais sur le temps — la clé `duration` de la configuration n'est
pas utilisée. La récompense d'un pas est normalisée sur `[-1.5, 0.3]`, donc elle vaut encore ≈ 0,89 à
la vitesse minimale. Chaque pas gagné en ralentissant rapporte presque autant qu'un pas rapide :
rouler à 20 m/s rapporte 16,4 au total, contre 12,3 à 30 m/s.

Les agents trouvent cet optimum. `PPO + Kinematics`, **meilleur score de l'étude**, choisit `SLOWER`
dans 89 % de ses pas et roule à 20,4 m/s — le plancher exact de `reward_speed_range`. Ses six runs
(3 graines × 2 préréglages) rendent des résultats *bit à bit identiques*, signature d'une politique
saturée sur une action.

Conséquence méthodologique : conclure « PPO domine DQN » à partir de la récompense cumulée serait faux
au fond — PPO gagne en conduisant plus mal. L'étude s'appuie donc sur la **vitesse moyenne de l'ego**
et le **taux de collision**, qui ne sont pas manipulables de cette façon.

`gamma = 0.8`, qui pourrait passer pour un réglage myope sur un horizon de 17 décisions, est en fait le
seul garde-fou contre cette dérive : c'est la seule valeur testée pour laquelle rouler vite reste
optimal. À 0.9 et au-delà, l'optimum théorique est de traîner.

---

## Résultats

Moyennes sur 3 graines et 50 épisodes de test.

| Paire | Vitesse (m/s) | Collisions | Récompense cumulée |
|---|---|---|---|
| DQN + Kinematics | 23,6 | 7,8 % | 12,30 |
| DQN + TimeToCollision | **24,9** | 3,3 % | 12,11 |
| PPO + Kinematics | 20,4 *(plancher)* | 4,0 % | **14,21** |
| PPO + TimeToCollision | 23,2 | **0,8 %** | 13,15 |

Le classement par récompense est l'inverse quasi exact du classement par vitesse.

**TimeToCollision bat Kinematics pour les deux algorithmes**, à la fois en vitesse et en collisions
(24,1 m/s et 2,1 % contre 22,0 m/s et 5,9 %). C'est contre-intuitif — la grille TTC est bien plus
pauvre que 15 véhicules × 5 features — et c'est probablement pour cette raison : elle encode
directement la quantité utile à la décision, là où Kinematics laisse cette transformation à apprendre.

**Le réglage des hyperparamètres ne change rien** (§ 4 du notebook). Réseau `[256, 256]` au lieu de
`[64, 64]`, exploration DQN raccourcie de 70 000 à 20 000 pas, `ent_coef` de PPO divisé par 10,
rollouts quadruplés : le préréglage `tuned` gagne un peu de vitesse et perd autant en collisions, et
laisse `PPO + Kinematics` exactement sur sa politique de freinage. Le facteur limitant n'est pas
l'optimiseur, c'est l'objectif.

**Les véhicules `Aggressive` ne rendent pas la tâche plus difficile.** Mesuré sans agent appris : le
trafic circule à ~24 m/s au lieu de ~16 m/s. `AggressiveVehicle` est une sous-classe de
`LinearVehicle` réglée sur une vitesse cible élevée, avec un seuil de changement de voie cinq fois
plus strict — un trafic plus fluide et plus prévisible, qui laisse plus de place à l'ego. La
dégradation existe mais se lit sur les collisions, et touche surtout `DQN + Kinematics`.

### Validation : corriger l'objectif

L'accusation portée contre la récompense se teste. Porter `high_speed_reward` de 0,2 à 2,0 élargit
l'échelle de normalisation et inverse l'optimum théorique (12,0 contre 8,0, au lieu de 12,0 contre
16,0) — un seul champ de configuration, l'environnement n'est pas modifié. Les 4 paires ont été
réentraînées ainsi, 3 graines, même budget de 100 000 pas.

| Paire | Vitesse énoncé | Vitesse corrigée | Collisions énoncé | Collisions corrigée |
|---|---|---|---|---|
| DQN + Kinematics | 23,2 | **28,6** | 6 % | 17 % |
| DQN + TimeToCollision | 24,6 | **28,2** | 1 % | 9 % |
| PPO + Kinematics | 20,4 *(plancher)* | **27,3** | 4 % | 27 % |
| PPO + TimeToCollision | 21,9 | **29,3** | 1 % | 20 % |

**Le diagnostic est confirmé.** Les 4 paires quittent le plancher, `PPO + Kinematics` en tête
(20,4 → 27,3 m/s). Plus aucune politique ne freine en permanence. Aucun réglage d'hyperparamètres
n'avait entamé ce comportement ; un champ de configuration suffit à le faire disparaître.

**Et la correction sur-corrige.** Les collisions passent de 4 % à 27 % pour `PPO + Kinematics`. La
cause est encore la normalisation `lmap`, qui s'étale sur
`[collision_reward + merging_speed_reward, high_speed_reward + right_lane_reward]` : augmenter
`high_speed_reward` seul élargit l'échelle par le haut et **dilue le coût relatif d'une collision**,
qui passe de 0,56 à 0,28 sur une échelle où un pas propre rapide vaut 1,0. Les agents roulent vite
parce que c'est enfin payant, et acceptent les chocs parce qu'ils sont devenus bon marché.

La leçon est générale : sur un environnement dont la récompense est normalisée par `lmap`, on ne peut
pas toucher à un poids isolément — c'est le rapport entre les termes *et* l'amplitude de l'échelle qui
fixent le comportement.

### Les récompenses équilibrées, entraînées

Deux pondérations rééquilibrent les deux termes ensemble : `safe` (`high_speed_reward = 5`,
`collision_reward = -5`) et `strict` (`8` et `-10`). La condition pour que traîner ne paie pas
s'écrit `W > 0,5 × (0,6 − collision_reward)` ; les deux la respectent avec de la marge et gardent
un coût de collision proche de l'énoncé (0,47 et 0,54 contre 0,56). Elles ont été entraînées sur la
grille complète (2 préréglages × 4 paires × 3 graines, 48 runs de 100 000 pas, sur 4 Spaces Hugging
Face en CPU).

| Récompense | Vitesse moyenne | Collisions (IDM) | Collisions (Aggressive) | Collisions moy. |
|---|---|---|---|---|
| énoncé | 23,0 | 4,0 % | 4,0 % | 4,0 % |
| `speed` | 28,4 | 29,3 % | 7,0 % | 18,2 % |
| `safe` | **28,1** | 9,9 % | 4,4 % | **7,2 %** |
| `strict` | **28,1** | 10,0 % | 3,8 % | **6,9 %** |

Les récompenses équilibrées roulent presque aussi vite que `speed`, avec **2,5 fois moins de
collisions**, et aucune paire ne reste au plancher de 20 m/s. `strict` n'apporte rien de mesurable de
plus que `safe`.

**Configuration recommandée : `PPO + TimeToCollision`, récompense `safe`, préréglage baseline.**
28,7 m/s (+4,1 m/s, +17 % par rapport à la meilleure politique de l'énoncé), 2,3 % de collisions,
**aucune face au trafic agressif** sur 150 épisodes, et un comportement stable d'une graine à
l'autre (27,3 à 29,8 m/s), là où la même paire sous la récompense de l'énoncé retombe à 21 m/s pour
une graine sur trois.

Le prix est réel : la politique la plus prudente de l'énoncé ne percute qu'une fois en 300 épisodes.
Au critère strict (pas plus de collisions que l'énoncé, à 1 point près), aucune configuration rapide ne
passe. Le notebook (§ 8.3) donne les deux critères et le front de Pareto vitesse / collisions, que
`PPO + TimeToCollision` occupe presque entièrement.

```bash
python src/run_all.py --presets baseline tuned --reward safe --seeds 0 1 2 --jobs 12
python src/run_all.py --presets baseline tuned --reward strict --seeds 0 1 2 --jobs 12
```

L'interface Gradio de [`hf_space/`](hf_space/) lance la même grille sur un Space Hugging Face.

---

## Protocole

**Environnement.** Config commune dans [`src/config.py`](src/config.py) : `DiscreteMetaAction`,
`simulation_frequency = 15`, `policy_frequency = 1`, `duration = 40`, rendu hors écran. Deux champs
varient : `observation` (`Kinematics` — 15 véhicules, features `presence, x, y, vx, vy`, relatif,
normalisé, trié — ou `TimeToCollision`, horizon 10) et `other_vehicles_type`.

**Grille.** 2 préréglages d'hyperparamètres × 2 algorithmes × 2 observations × **3 graines** = 24
entraînements de 100 000 pas, `MlpPolicy`, `gamma = 0.8`. Détail et justification dans
[`src/hyperparams.py`](src/hyperparams.py).

**Test.** 50 épisodes déterministes, avec **la même liste de graines** (1000–1049) rejouée pour les 24
runs et les deux types de véhicules. La comparaison IDM vs Aggressive est donc *appariée* : on calcule
un écart épisode par épisode et son intervalle de confiance, au lieu de comparer deux moyennes
indépendantes.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduire

```bash
python src/run_all.py                      # grille complète : 24 entraînements + 48 évaluations
python src/run_all.py --eval-only          # ré-évalue les modèles versionnés
python src/run_all.py --presets tuned --seeds 0
python src/train.py --algo DQN --obs Kinematics --preset tuned --seed 0
python src/evaluate.py --run DQN_Kinematics_IDM_tuned_s0 --n-episodes 50
```

`run_all.py` lance les entraînements en parallèle (`--jobs`, un par cœur). `evaluate.py` teste
automatiquement sur IDM **et** sur Aggressive.

Le notebook se régénère avec `python notebooks/build_notebook.py` puis
`jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb`.

## Lancer sur du matériel loué

[`hf_space/`](hf_space) contient un Space Gradio et une variante sans interface pour HF Jobs. Le
[README du Space](hf_space/README.md) explique pourquoi un GPU n'accélère pas cette charge — les MLP
sont trop petits, le coût est dans la simulation Python de `highway-env` — et ce qu'il faut regarder à
la place : le nombre de vCPU.

---

## Pipeline de monitoring de l'entraînement

Trois niveaux, du plus fin au plus agrégé.

### 1. Métriques en cours d'entraînement — TensorBoard

Chaque run écrit ses scalaires dans `logs/<run>/` :

```bash
tensorboard --logdir logs/
# → http://localhost:6006
```

| Métrique | Ce qu'elle sert à détecter |
|---|---|
| `rollout/ep_rew_mean` | progression sur les épisodes d'entraînement |
| `rollout/ep_len_mean` | **à lire avec la récompense** : sur `merge-v0` les deux montent ensemble quand l'agent apprend à ralentir |
| `eval/mean_reward`, `eval/mean_ep_length` | performance de la politique déterministe, sans bruit d'exploration |
| `train/loss`, `train/value_loss`, `train/entropy_loss`, `train/approx_kl`, `train/clip_fraction` (PPO) | stabilité de l'optimisation ; un `entropy_loss` qui s'effondre annonce une politique saturée |
| `rollout/exploration_rate` (DQN) | position dans le schedule ε-greedy |

### 2. Évaluation périodique — `EvalCallback`

Un [`EvalCallback`](https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html) tourne sur
un **environnement d'évaluation séparé** (même config, instance distincte, pour ne pas perturber la
collecte de rollouts) :

- toutes les **5 000 pas**, 10 épisodes en politique déterministe ;
- sauvegarde du meilleur modèle → `models/<run>/best_model.zip` ;
- historique complet dans `logs/<run>/evaluations.npz` (`timesteps`, `results` — matrice
  `n_évaluations × 10` — et `ep_lengths`).

Ce n'est pas qu'un outil d'observation : le modèle testé est `best_model.zip`, donc le callback
**sélectionne** le modèle rendu. Sur ces runs les meilleures évaluations arrivent tôt (5 000 à 35 000
pas) et certaines courbes dérivent ensuite ; sans cette sélection, les résultats seraient nettement
plus mauvais.

Avec plusieurs environnements en parallèle, `eval_freq` est divisé par `n_envs` — le callback compte
les appels, pas les pas d'environnement. C'est une source d'erreur classique.

### 3. Résultats de test — JSON par condition

`evaluate.py` écrit `results/<run>_test_<vehicle>.json` avec les agrégats **et** les séries par
épisode :

```json
{
  "run": "PPO_Kinematics_IDM_tuned_s0", "algo": "PPO", "obs": "Kinematics",
  "preset": "tuned", "train_seed": 0, "reward": "spec",
  "train_vehicle": "IDM", "test_vehicle": "Aggressive",
  "mean_reward": ..., "mean_speed": ..., "crash_rate": ..., "mean_length": ...,
  "n_episodes": 50, "base_seed": 1000,
  "episode_rewards": [...], "episode_lengths": [...],
  "episode_crashed": [...], "episode_speeds": [...]
}
```

Deux choix de conception qui portent l'analyse :

- **`mean_speed`** est enregistré en plus de la récompense. C'est ce qui a rendu visible le
  détournement de récompense : sans lui, `PPO + Kinematics` passait pour le meilleur modèle.
- **Les épisodes individuels** sont conservés, pas seulement les moyennes. C'est ce qui permet les
  intervalles de confiance, les écarts appariés et les corrélations du notebook.

Chaque run écrit aussi un `meta.json` (algorithme, observation, préréglage, graine, pondération de
récompense, hyperparamètres), pour que l'analyse en aval ne dépende jamais de l'analyse du nom de
fichier.

### Ce qui est versionné

`results/` (JSON de test, CSV, figures) et le notebook exécuté sont versionnés : toute l'analyse se lit
sans rien relancer. `models/` et `logs/` (TensorBoard et `evaluations.npz`, ~120 Mo pour les 120 runs)
ne sont pas sur GitHub à cause de leur taille ; je peux les transmettre sur demande. Ils se régénèrent
avec `src/run_all.py`, et sont nécessaires pour ré-exécuter les sections du notebook qui lisent les
courbes d'apprentissage.

---

## Structure du projet

```
highway-merge-rl/
├── src/
│   ├── config.py         # configs d'environnement (observation × véhicules × récompense)
│   ├── hyperparams.py    # préréglages baseline / tuned, avec leur justification
│   ├── train.py          # entraînement + EvalCallback + meta.json
│   ├── evaluate.py       # test 50 épisodes à graines fixes → JSON
│   └── run_all.py        # grille parallèle
├── notebooks/
│   ├── analysis.ipynb    # analyse, figures et discussion (exécuté)
│   └── build_notebook.py # régénère le notebook
├── hf_space/             # Space Gradio + variante HF Jobs
├── models/<run>/         # best_model.zip, final_model.zip, meta.json
├── logs/<run>/           # TensorBoard + evaluations.npz
├── results/              # JSON par condition, summary.csv, figures/
└── requirements.txt
```
