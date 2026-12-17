"""
Jeux d'hyperparamètres.

`baseline` = configuration de la première série d'expériences (valeurs de la
documentation highway-env). `tuned` = configuration révisée, motivée par les
défauts observés sur les courbes d'apprentissage de la baseline :

- réseau [64, 64] (défaut SB3) trop petit pour 75 features (Kinematics) → [256, 256] ;
- DQN explorait encore à 70 000 pas (`exploration_fraction = 0.7`) et rafraîchissait
  sa cible tous les 50 pas : courbe d'évaluation bruitée et dérive à la baisse ;
- PPO tournait avec `ent_coef = 0.1`, dix fois la valeur usuelle, ce qui maintient
  la politique volontairement stochastique — et seulement 4 époques sur des
  rollouts de 256 pas.

`gamma` reste à 0.8 dans les deux cas, et ce n'est pas un oubli : un épisode de
`merge-v0` se termine au bout de la bretelle, sans troncature temporelle, donc
rouler lentement allonge l'épisode et augmente la récompense cumulée. gamma = 0.8
est la seule valeur testée pour laquelle rouler vite reste optimal ; à 0.9 ou plus,
la politique optimale est de traîner (voir la section « gamma » du notebook).
"""

GAMMA = 0.8

PRESETS = {
    "baseline": {
        "DQN": dict(
            policy="MlpPolicy",
            learning_rate=5e-4,
            batch_size=32,
            buffer_size=15_000,
            learning_starts=200,
            gamma=GAMMA,
            train_freq=1,
            gradient_steps=1,
            target_update_interval=50,
            exploration_fraction=0.7,
            exploration_final_eps=0.05,
            n_envs=1,
        ),
        "PPO": dict(
            policy="MlpPolicy",
            learning_rate=5e-4,
            n_steps=256,
            batch_size=64,
            n_epochs=4,
            gamma=GAMMA,
            gae_lambda=0.9,
            ent_coef=0.1,
            n_envs=1,
        ),
    },
    "tuned": {
        "DQN": dict(
            policy="MlpPolicy",
            learning_rate=5e-4,
            batch_size=64,
            buffer_size=50_000,
            learning_starts=1_000,
            gamma=GAMMA,
            train_freq=1,
            gradient_steps=1,
            target_update_interval=250,
            exploration_fraction=0.2,
            exploration_final_eps=0.02,
            policy_kwargs=dict(net_arch=[256, 256]),
            # DQN reste sur un seul environnement : avec train_freq=1, passer à 4
            # environnements diviserait par 4 le nombre de mises à jour de gradient
            # à budget de pas constant.
            n_envs=1,
        ),
        "PPO": dict(
            policy="MlpPolicy",
            learning_rate=3e-4,
            n_steps=256,          # x n_envs = 1024 pas par mise à jour
            batch_size=128,
            n_epochs=10,
            gamma=GAMMA,
            gae_lambda=0.95,
            ent_coef=0.01,
            clip_range=0.2,
            policy_kwargs=dict(net_arch=[256, 256]),
            n_envs=4,
        ),
    },
}
