# config.py
import torch
import sys

# Screen & Arena Dimensions
WIDTH, HEIGHT = 1200, 800  
ARENA_WIDTH = 800
COMPUTE_RES = 128
TOURNAMENT_SEED = 202607
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

FEIGENBAUM_DELTA = 4.6692016
HEADLESS_MODE = "--headless" in sys.argv or "--benchmark" in sys.argv

# ---------------------------------------------------------
# CAMERA, VIEWPORT & AI ASSIST
# ---------------------------------------------------------
AUTO_ROTATE_CAMERA = True   # Auto-rotate screen to match player avatar's forward direction
CAMERA_TRACK_PLAYER = True  # Keep camera centered on player avatar
CAMERA_ZOOM = 1.0           # Camera zoom level
AI_ASSIST_DEFAULT = False   # If False, 100% pure manual control. AI will NOT move or attack for the player.

# ---------------------------------------------------------
# BCI SIMILARITY & ADAPTIVE LEARNING CONFIGURATION
# User-tunable thresholds for instant binding and pattern merging
# ---------------------------------------------------------
BCI_SIMILARITY_CONFIG = {
    "LOCK_THRESHOLD": 0.60,       # Similarity required to lock and move (0.0 to 1.0)
    "MERGE_THRESHOLD": 0.45,      # Similarity required to merge/reinforce an existing anchor
    "REBIND_THRESHOLD": 0.25,     # Below this, instantly overwrite anchor with new brain pattern
    "LEARNING_RATE": 0.15,        # Adaptation speed during pattern merging
    "INSTANT_BOOTSTRAP": True,    # Instantly lock and move on 1st encounter with a direction
}

# ---------------------------------------------------------
# KINEMATICS & CONNECTOME PHYSICS CONFIGURATION
# Exposing all physics tuning constants in one central dictionary
# ---------------------------------------------------------
KINEMATICS_PHYSICS_CONFIG = {
    # Movement & Velocity Speeds
    "BASE_SWIM_SPEED": 180.0,            # Base translation movement speed multiplier
    "DRY_MODE_SPEED": 220.0,             # Movement speed in Dry Kinematics Debug mode
    "FLUID_DRIFT_GAIN": 15.0,            # Fluid advection drift influence on softbody nodes
    "MAX_WAVE_SPEED": 160.0,             # Maximum wave velocity clamp for softbody nodes

    # Holographic Well & Cohesion
    "HOLOGRAPHIC_WELL_DEPTH": 25.0,      # Cohesion spring well depth keeping 16 nodes in shape
    "BJERKNES_FORCE_MAGNITUDE": 60.0,    # Standing wave Bjerknes force between connected edges

    # Steering & Rotation
    "TORQUE_GAIN": 25.0,                 # Tangential torque gain for 120-edge connectome phase steering
    "TRANSLATION_GAIN": 2.5,             # Translation gain for 120-edge connectome phase propulsion
    "EDGE_JET_THRUST": 65.0,             # Jet thrust emitted into fluid solver from active edges

    # BCI Feature Default Toggles
    "CONTROL_ORIENTATION_MODE": 1,       # 0: SCREEN-RELATIVE 2D (DIRECT), 1: HEADING-LOCKED
    "DRY_MODE": False,                   # If True, bypasses fluid drift for direct rigid kinematics
}

# ---------------------------------------------------------
# BCI & CONTROL DEFAULTS (Configurable in config.py)
# ---------------------------------------------------------
DEFAULT_CONTROL_ORIENTATION_MODE = KINEMATICS_PHYSICS_CONFIG["CONTROL_ORIENTATION_MODE"]
DEFAULT_DRY_MODE = KINEMATICS_PHYSICS_CONFIG["DRY_MODE"]

DEFAULT_BCI_FEATURES = {
    1: False,   # PROCRUSTES_SPIN (Auto-Template Rotation)
    2: False,   # THETA_VETO (Hard freeze on ERN)
    3: False,   # NULL_SPACE (Orthogonal sliding projection on error)
    4: False,   # VISCOSITY (Non-linear damping based on error magnitude)
    5: False,   # ENTROPY_GATE (Freeze on phase chaos)
    6: False,   # KURAMOTO_DESYNC (Physical phase collapse on error)
    7: False,   # DOPAMINERGIC VIGOR (RewP Speed+)
    8: False,   # BETA_REBOUND (PMBR Lock - Freeze on task complete)
    9: False,   # PAC_MANIFOLD (Sharp Theta-Gamma von Mises phase sorting)
    "p": False, # ADAPTIVE_KAPPA_PAC (Dynamic von Mises concentration driven by SMR focus)
    "k": False, # PREFERRED_PHASE_PAC (Auto-calibrated phase mu_0 alignment)
    "u": False, # KL_DIVERGENCE_PAC (Kullback-Leibler Modulation Index gain gating)
    "v": False, # PERIODIC_REPLAY_VALIDATION (Spatial Blockchain Protocol)
    "n": False, # REPLAY_SIGMA_LEVEL (False: 3 Theta Cycles, True: 1 Theta Cycle)
    "l": False, # LIVE-LEARNING (Adaptive Hebbian Auto-Calibration)
    "dry_mode": DEFAULT_DRY_MODE
}

# CLI INPUT MODE PARSING
CLI_INPUT_MODE = "auto"
for arg in sys.argv:
    if arg.startswith("--input="):
        CLI_INPUT_MODE = arg.split("=")[1].lower()
    elif arg in ["--eeg", "--gamepad", "--keyboard"]:
        CLI_INPUT_MODE = arg.replace("--", "")

# ---------------------------------------------------------
# SPECTRUM CONTINUUM DEFINITIONS (8 Frequency Bands)
# ---------------------------------------------------------
B_DELTA = 0   # 1-4 Hz
B_THETA = 1   # 4-8 Hz   (Heal Plumes)
B_ALPHA = 2   # 8-12 Hz  (Shield Barrier Domes)
B_SMR   = 3   # 12-18 Hz 
B_BETA  = 4   # 18-36 Hz (Kinetic Thrust)
B_LGAM  = 5   # 36-50 Hz (Shuriken Fan)
B_MGAM  = 6   # 50-70 Hz (Bow Arrows)
B_HGAM  = 7   # 70-100 Hz (Magic Solitons & Sword Cleaves)

L_DEEP = 0    # Deep Layer
L_SUP  = 1    # Superficial Layer

COMBAT_BALANCE_CONFIG = {
    "MATCH_DURATION_LIMIT": 90.0,
    "ATTACKER_TIMEOUT_PENALTY": True,
    "BASE_POWER_START": 1000,
    "BASE_POWER_PER_LEVEL": 150,
    "BASE_HEAL_RATE": 0.045,
    "DAMAGE_SCALE_BASE": 0.095,
    "PREDICTION_SIGMOID_SCALE": 0.12,
}

WEAPON_CONFIGS = {
    "Sword": {
        "power_mult": 1.25, "dps_weight": 1.30, "hps_weight": 0.00,
        "cooldown": 0.65, "active_window": 0.35, "type": "melee",
        "engage_range": 70.0, "min_range": 25.0, "spawn_offset": 15.0,
        "base_effect_radius": 3, "base_wave_power": 60.0, "base_velocity": 1600.0,
    },
    "Bow": {
        "power_mult": 1.25, "dps_weight": 1.20, "hps_weight": 0.00,
        "cooldown": 0.85, "active_window": 0.06, "type": "ranged",
        "engage_range": 520.0, "min_range": 180.0, "spawn_offset": 30.0,
        "base_effect_radius": 1, "base_wave_power": 45.0, "base_velocity": 16000.0,
    },
    "Shuriken": {
        "power_mult": 1.30, "dps_weight": 1.30, "hps_weight": 0.00,
        "cooldown": 0.55, "active_window": 0.06, "type": "ranged",
        "engage_range": 120.0, "min_range": 55.0, "spawn_offset": 25.0,
        "base_effect_radius": 1, "base_wave_power": 25.0, "base_velocity": 2930.0,
        "backdodge_impulse": 240.0 
    },
    "Magic": {
        "power_mult": 1.35, "dps_weight": 1.40, "hps_weight": 0.00,
        "cooldown": 1.30, "active_window": 0.9, "type": "channeled",
        "engage_range": 420.0, "min_range": 180.0, "spawn_offset": 30.0,
        "base_effect_radius": 2, "base_wave_power": 55.0, "base_velocity": 2000.0,
    },
    "Shield": {
        "power_mult": 1.05, "dps_weight": 0.30, "hps_weight": 0.00,
        "cooldown": 1.8, "active_window": 1.0, "type": "defensive",
        "engage_range": 90.0, "min_range": 30.0, "spawn_offset": 0.0,
        "base_effect_radius": 4, "base_wave_power": 50.0, "base_velocity": 0.0,
    },
    "Heal": {
        "power_mult": 1.15, "dps_weight": 0.00, "hps_weight": 0.85,
        "cooldown": 1.1, "active_window": 1.0, "type": "support",
        "engage_range": 180.0, "min_range": 60.0, "spawn_offset": 20.0,
        "base_effect_radius": 3, "base_wave_power": 35.0, "base_velocity": 700.0,
    }
}

WEAPON_AFFINITIES = {
    "Sword":    {"enemy_gamma": 1.5,  "enemy_theta": 2.0,  "ally_theta": 0.0, "ally_alpha": 1.0},
    "Bow":      {"enemy_gamma": -2.0, "enemy_theta": 1.5,  "ally_theta": 0.0, "ally_alpha": 3.0},
    "Magic":    {"enemy_gamma": -2.5, "enemy_theta": 1.5,  "ally_theta": 0.0, "ally_alpha": 3.5},
    "Shield":   {"enemy_gamma": 3.0,  "enemy_theta": 0.0,  "ally_theta": 1.5, "ally_alpha": 2.5},
    "Heal":     {"enemy_gamma": -3.0, "enemy_theta": -1.0, "ally_theta": 4.0, "ally_alpha": 3.0},
    "Shuriken": {"enemy_gamma": -0.5, "enemy_theta": 3.5,  "ally_theta": 0.0, "ally_alpha": 0.0},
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
