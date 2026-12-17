from copy import deepcopy

BASE_CONFIG = {
    "action": {
        "type": "DiscreteMetaAction"
    },
    "other_vehicles_type": "highway_env.vehicle.behavior.IDMVehicle",
    "simulation_frequency": 15,
    "policy_frequency": 1,
    "duration": 40,
    "screen_width": 600,
    "screen_height": 120,
    "centering_position": [0.3, 0.5],
    "scaling": 5.5,
    "show_trajectories": False,
    "render_agent": True,
    "offscreen_rendering": True,
}

OBS_KINEMATICS = {
    "type": "Kinematics",
    "vehicles_count": 15,
    "features": ["presence", "x", "y", "vx", "vy"],
    "absolute": False,
    "normalize": True,
    "order": "sorted",
}

OBS_TTC = {
    "type": "TimeToCollision",
    "horizon": 10,
}

# --- Pondérations de la récompense -------------------------------------------
#
# `spec` = les valeurs par défaut de merge-v0, celles de l'énoncé.
#
# `speed` corrige un optimum dégénéré de `spec` : merge-v0 termine l'épisode
# quand l'ego dépasse la bretelle et ne tronque jamais sur le temps, alors que la
# récompense par pas vaut au minimum ~0,89 (normalisation lmap sur [-1.5, 0.3]).
# Ralentir allonge donc l'épisode et *augmente* la récompense cumulée : rouler à
# 20 m/s rapporte 16,4 contre 12,3 à 30 m/s. Les agents apprennent à freiner en
# permanence. Porter `high_speed_reward` de 0.2 à 2.0 élargit l'échelle de
# normalisation et rend la lenteur nettement perdante (8,2 contre 12,0).
# `speed` corrige la lenteur mais sur-corrige : la normalisation lmap s'étale sur
# [collision + merging, high_speed + right_lane], donc augmenter high_speed_reward
# seul *dilue* le coût relatif d'une collision. Un pas avec collision passe de
# 0,44 (énoncé) à 0,72 sur une échelle où un pas propre rapide vaut 1,0 — le coût
# d'une collision est divisé par deux, et les agents deviennent imprudents.
#
# `safe` monte les deux ensemble. Pour que traîner ne paie pas, il faut
# W > 0,5 x (0,6 - collision_reward) ; avec collision_reward = -5, W doit dépasser
# 2,8. W = 5 laisse de la marge et restaure une vraie pénalité (0,53 contre 1,0).
REWARD_SPEC = {}
REWARD_SPEED = {"high_speed_reward": 2.0}
REWARD_SAFE = {"high_speed_reward": 5.0, "collision_reward": -5.0}
# `strict` pousse la même logique plus loin : collision_reward = -10 impose
# W > 5,3 ; W = 8 garde la marge, et une collision coûte 0,54 de l'échelle,
# presque le coût relatif de l'énoncé (0,56), sans son optimum de lenteur.
REWARD_STRICT = {"high_speed_reward": 8.0, "collision_reward": -10.0}

REWARDS = {"spec": REWARD_SPEC, "speed": REWARD_SPEED, "safe": REWARD_SAFE,
           "strict": REWARD_STRICT}

VEHICLE_IDM = "highway_env.vehicle.behavior.IDMVehicle"
VEHICLE_AGGRESSIVE = "highway_env.vehicle.behavior.AggressiveVehicle"


def make_config(obs_type: str, vehicle_type: str, reward: str = "spec") -> dict:
    """Build a merge-env config for a given (obs_type, vehicle_type, reward) triple."""
    cfg = deepcopy(BASE_CONFIG)
    cfg["other_vehicles_type"] = vehicle_type
    cfg.update(REWARDS[reward])
    if obs_type == "Kinematics":
        cfg["observation"] = deepcopy(OBS_KINEMATICS)
    elif obs_type == "TimeToCollision":
        cfg["observation"] = deepcopy(OBS_TTC)
    else:
        raise ValueError(f"Unknown obs_type: {obs_type}")
    return cfg


# All (obs, vehicle) combos used in the study
CONFIGS = {
    "Kinematics_IDM": make_config("Kinematics", VEHICLE_IDM),
    "Kinematics_Aggressive": make_config("Kinematics", VEHICLE_AGGRESSIVE),
    "TTC_IDM": make_config("TimeToCollision", VEHICLE_IDM),
    "TTC_Aggressive": make_config("TimeToCollision", VEHICLE_AGGRESSIVE),
}
