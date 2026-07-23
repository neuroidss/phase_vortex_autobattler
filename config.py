import torch

WIDTH, HEIGHT = 1200, 800  
ARENA_WIDTH = 800
COMPUTE_RES = 128
TOURNAMENT_SEED = 202607
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# FEIGENBAUM BIFURCATION CONSTANT (Order out of Chaos)
FEIGENBAUM_DELTA = 4.6692016

# ---------------------------------------------------------
# SPECTRUM DEFINITIONS (1-100 Hz)
# ---------------------------------------------------------
B_DELTA = 0   # 1-4 Hz
B_THETA = 1   # 4-8 Hz   (Heal / Shield / Pain Emission)
B_ALPHA = 2   # 8-12 Hz  (Squad Cohesion / Mass)
B_SMR   = 3   # 12-18 Hz 
B_BETA  = 4   # 18-36 Hz 
B_LGAM  = 5   # 36-50 Hz 
B_MGAM  = 6   # 50-70 Hz 
B_HGAM  = 7   # 70-100 Hz (Aggression / Threat Emission)

L_DEEP = 0    # Deep Layer
L_SUP  = 1    # Superficial Layer

COMBAT_BALANCE_CONFIG = {
    "MATCH_DURATION_LIMIT": 90.0,
    "ATTACKER_TIMEOUT_PENALTY": True,
    "BASE_POWER_START": 1000,
    "BASE_POWER_PER_LEVEL": 150,
    "BASE_HEAL_RATE": 0.035,
    "DAMAGE_SCALE_BASE": 0.085,
    "PREDICTION_SIGMOID_SCALE": 0.12,
    "POWER_BUDGET_COEFF": 1.0,
}

WEAPON_CONFIGS = {
    "Sword": {
        "power_mult": 1.15, "dps_weight": 1.20, "hps_weight": 0.00,
        "cooldown": 0.7, "active_window": 0.35, "type": "melee",
        "engage_range": 220.0, "min_range": 40.0, "spawn_offset": 15.0,
        "base_effect_radius": 3, "base_wave_power": 35.0, "base_velocity": 1400.0,
    },
    "Bow": {
        "power_mult": 1.20, "dps_weight": 1.15, "hps_weight": 0.00,
        "cooldown": 1.1, "active_window": 0.0, "type": "ranged",
        "engage_range": 480.0, "min_range": 220.0, "spawn_offset": 30.0,
        "base_effect_radius": 1, "base_wave_power": 12.0, "base_velocity": 1800.0,
    },
    "Shuriken": {
        "power_mult": 1.25, "dps_weight": 1.25, "hps_weight": 0.00,
        "cooldown": 0.9, "active_window": 0.0, "type": "ranged",
        "engage_range": 200.0, "min_range": 120.0, "spawn_offset": 25.0,
        "base_effect_radius": 1, "base_wave_power": 8.0, "base_velocity": 1100.0,
        "backdodge_impulse": 55.0
    },
    "Magic": {
        "power_mult": 1.30, "dps_weight": 1.35, "hps_weight": 0.00,
        "cooldown": 1.4, "active_window": 0.8, "type": "channeled",
        "engage_range": 420.0, "min_range": 180.0, "spawn_offset": 30.0,
        "base_effect_radius": 2, "base_wave_power": 45.0, "base_velocity": 1400.0,
    },
    "Shield": {
        "power_mult": 0.95, "dps_weight": 0.20, "hps_weight": 0.00,
        "cooldown": 2.0, "active_window": 1.0, "type": "defensive",
        "engage_range": 180.0, "min_range": 0.0, "spawn_offset": 0.0,
        "base_effect_radius": 3, "base_wave_power": 25.0, "base_velocity": 0.0,
    },
    "Heal": {
        "power_mult": 1.10, "dps_weight": 0.00, "hps_weight": 0.80,
        "cooldown": 1.2, "active_window": 1.0, "type": "support",
        "engage_range": 350.0, "min_range": 50.0, "spawn_offset": 20.0,
        "base_effect_radius": 3, "base_wave_power": 20.0, "base_velocity": 500.0,
    }
}

# TENSOR-AFFINITY: Как класс реагирует на градиенты жидкости (Хемотаксис)
WEAPON_AFFINITIES = {
    # Угроза | Раненый враг | Раненый союзник | Ядро отряда (Когезия) | Поток жидкости
    "Sword":    {"enemy_gamma": 1.5,  "enemy_theta": 2.0,  "ally_theta": 0.0, "ally_alpha": 1.0, "fluid_flow": 0.5},
    "Bow":      {"enemy_gamma": -2.0, "enemy_theta": 1.5,  "ally_theta": 0.0, "ally_alpha": 3.0, "fluid_flow": 1.0},
    "Magic":    {"enemy_gamma": -2.5, "enemy_theta": 1.5,  "ally_theta": 0.0, "ally_alpha": 3.5, "fluid_flow": 1.5},
    "Shield":   {"enemy_gamma": 3.0,  "enemy_theta": 0.0,  "ally_theta": 1.5, "ally_alpha": 2.5, "fluid_flow": -0.5},
    "Heal":     {"enemy_gamma": -3.0, "enemy_theta": -1.0, "ally_theta": 4.0, "ally_alpha": 3.0, "fluid_flow": 1.0},
    "Shuriken": {"enemy_gamma": -0.5, "enemy_theta": 3.5,  "ally_theta": 0.0, "ally_alpha": 0.0, "fluid_flow": 2.0},
}

CREATURE_CONFIGS = {
    "Dendro": {"power_mult": 1.00, "speed_mult": 1.00, "hp_mult": 1.10},
    "Necro": {"power_mult": 1.05, "speed_mult": 0.95, "hp_mult": 0.95},
    "Demon": {"power_mult": 1.15, "speed_mult": 0.80, "hp_mult": 1.25},
    "Furry": {"power_mult": 1.00, "speed_mult": 1.40, "hp_mult": 0.85},
    "Human": {"power_mult": 1.00, "speed_mult": 1.00, "hp_mult": 1.00},
    "Angel": {"power_mult": 1.10, "speed_mult": 1.10, "hp_mult": 1.05}
}

PIN_X_BASE = [10.14, 7.43, 2.75, 2.72, -2.72, -2.75, -7.42, -10.14, -10.14, -7.43, -2.75, -2.72, 2.72, 2.75, 7.43, 10.14]
PIN_Y_BASE = [-2.72, -7.43, -4.77, -10.15, -10.14, -4.77, -7.42, -2.73, 2.72, 7.43, 4.76, 10.14, 10.15, 4.77, 7.42, 2.71]
