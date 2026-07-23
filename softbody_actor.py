import torch
import math
import numpy as np
from config import DEVICE, PIN_X_BASE, PIN_Y_BASE, WEAPON_CONFIGS, CREATURE_CONFIGS, COMBAT_BALANCE_CONFIG, WEAPON_AFFINITIES, FEIGENBAUM_DELTA

class SoftbodyActor:
    """
    Substrate-Native Softbody. 
    Drives completely by continuous Field Gradients & Kuramoto Phase Transitions.
    """
    def __init__(self, spawn_pos, team, color, name, style, weapon, creature, level, quality):
        self.team = team
        self.color = color
        self.name = name
        self.style = style  
        self.weapon = weapon  
        self.creature = creature  
        self.level = level
        self.quality = quality
        
        self.integrity = 1.0
        self.ult_charge = 0.0
        self.is_dead = False
        self.current_action = "[SPAWNING]" 
        self.angle = 0.0
        
        self.pos = torch.tensor(spawn_pos, dtype=torch.float32, device=DEVICE)
        self.pin_x = torch.tensor(PIN_X_BASE, device=DEVICE) * 1.5
        self.pin_y = torch.tensor(PIN_Y_BASE, device=DEVICE) * 1.5
        self.pin_pos = self.pos.unsqueeze(0) + torch.stack([self.pin_x, self.pin_y], dim=1)
        
        edge_indices = torch.triu_indices(16, 16, offset=1, device=DEVICE)
        self.edge_i = edge_indices[0]
        self.edge_j = edge_indices[1]
        
        self.rest_len = torch.norm(self.pin_pos[self.edge_i] - self.pin_pos[self.edge_j], dim=1)
        self.edge_intact = torch.ones(120, dtype=torch.bool, device=DEVICE)
        
        # --- ФИЗИКО-СУБСТРАТНЫЕ ПАРАМЕТРЫ ИИ ---
        self.affinity = WEAPON_AFFINITIES.get(self.weapon, WEAPON_AFFINITIES["Sword"])
        self.node_phases = (torch.rand(16, dtype=torch.float32, device=DEVICE) * 2.0 - 1.0) * math.pi
        self.intent_dir = torch.tensor([0.0, 0.0], device=DEVICE)
        self.channel_duration = 0.0
        self.power = self.calculate_power()

        # --- DUMMY ПЕРЕМЕННЫЕ ДЛЯ ТЕЛЕМЕТРИИ В MAIN.PY ---
        self.prediction_error = 0.0
        self.learned_velocity = float(WEAPON_CONFIGS.get(weapon, {}).get("base_velocity", 1200.0))
        self.learned_radius = int(WEAPON_CONFIGS.get(weapon, {}).get("base_effect_radius", 2))
        self.last_tuned_vel = self.learned_velocity
        self.last_tuned_radius = self.learned_radius
        self.last_tuned_power = self.power
        self.flank_angle_offset = 0.0
        self.cooldown = 0.0 
        self.recent_damage_dealt = 0.0
        self.target_pos_cache = np.array([0.0, 0.0])
        self.evade_vector = np.array([0.0, 0.0])

    def calculate_power(self):
        base = COMBAT_BALANCE_CONFIG["BASE_POWER_START"] + self.level * COMBAT_BALANCE_CONFIG["BASE_POWER_PER_LEVEL"]
        qual_mult = 0.5 + (self.quality / 100.0)
        w_cfg = WEAPON_CONFIGS.get(self.weapon, {"power_mult": 1.0, "dps_weight": 1.0, "hps_weight": 0.0})
        c_cfg = CREATURE_CONFIGS.get(self.creature, {"power_mult": 1.0, "hp_mult": 1.0, "speed_mult": 1.0})
        effective_output = w_cfg.get("dps_weight", 0.0) + w_cfg.get("hps_weight", 0.0)
        weapon_impact = w_cfg["power_mult"] * (0.7 + 0.3 * effective_output)
        creature_impact = c_cfg["power_mult"] * (0.5 * c_cfg["hp_mult"] + 0.5 * c_cfg["speed_mult"])
        return int(base * qual_mult * weapon_impact * creature_impact)

    def calculate_covariance(self):
        com = self.pin_pos.mean(dim=0)
        dx_local = self.pin_pos[:, 0] - com[0]
        dy_local = self.pin_pos[:, 1] - com[1]
        cross_cov = torch.sum(self.pin_y * dx_local - self.pin_x * dy_local)
        dot_cov = torch.sum(self.pin_x * dx_local + self.pin_y * dy_local) + 1e-5
        raw_angle = torch.atan2(cross_cov, dot_cov).item()
        angle_diff = (raw_angle - self.angle + math.pi) % (2 * math.pi) - math.pi
        self.angle += angle_diff * 0.40
        return com

    def update_120_springs(self, ideal_pos):
        d_vec = self.pin_pos[self.edge_i] - self.pin_pos[self.edge_j]
        d_curr = torch.norm(d_vec, dim=1) + 1e-5
        direction = d_vec / d_curr.unsqueeze(1)
        strain = d_curr / (self.rest_len + 1e-5)
        break_thr = 3.0 + self.integrity * 2.5
        self.edge_intact = self.edge_intact & ~(strain > break_thr)
        self.edge_intact = self.edge_intact | (strain < 1.05)
        force_mag = 300.0 * (self.integrity + 0.3) * (d_curr - self.rest_len) * self.edge_intact.float()
        force = direction * force_mag.unsqueeze(1)
        total_force = torch.zeros_like(self.pin_pos)
        total_force.index_add_(0, self.edge_i, -force)
        total_force.index_add_(0, self.edge_j, force)
        return torch.clamp(total_force, -400.0, 400.0)

    def apply_cohesion_constraint(self, ideal_pos):
        max_drift = 16.0 * (1.1 - self.integrity * 0.3)
        diff = self.pin_pos - ideal_pos
        dist = torch.norm(diff, dim=1, keepdim=True) + 1e-5
        over_limit = dist > max_drift
        if over_limit.any():
            correction = (diff / dist) * max_drift
            self.pin_pos = torch.where(over_limit, ideal_pos + correction, self.pin_pos)
