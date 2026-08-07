# boss_arena.py
import torch
import torch.nn.functional as F
import math
import numpy as np

from config import *
from fluid_solver import SafeComplexLaminarFluidSolver
from softbody_actor import SoftbodyActor
from ai_tactics import process_connectome_kinematics
from tactics_bci import bci_controller, BCI_FEATURES

PIN_X = torch.tensor(PIN_X_BASE, device=DEVICE) * 1.5
PIN_Y = torch.tensor(PIN_Y_BASE, device=DEVICE) * 1.5
IDEAL_SHAPE = torch.stack([PIN_X, PIN_Y], dim=1) # [16, 2]

class BossFightArena:
    """
    Substrate Arena Engine with Dynamic Stage Scaling & Squad Battle Support.
    Executes 100% on GPU at locked 60+ FPS using multi-layer complex wave physics.
    """
    def __init__(self, master_seed=TOURNAMENT_SEED, current_stage=1, ally_squad_configs=None, alch_resources=0.0):
        self.current_stage = current_stage
        self.alch_resources = alch_resources
        
        self.solver = SafeComplexLaminarFluidSolver(COMPUTE_RES, DEVICE)
        self.u = torch.zeros((1, 1, COMPUTE_RES, COMPUTE_RES), device=DEVICE)
        self.v = torch.zeros((1, 1, COMPUTE_RES, COMPUTE_RES), device=DEVICE)
        self.psi = torch.zeros((1, 2, 2, 8, 2, COMPUTE_RES, COMPUTE_RES), device=DEVICE)
        
        diff_rates = torch.zeros((1, 2, 2, 8, 2, 1, 1), device=DEVICE)
        diff_rates[:, :, :, :5, :] = 0.04
        diff_rates[:, :, :, 5:, :] = 0.008
        self.diff_rates = diff_rates

        y, x = self.solver.grid_y, self.solver.grid_x
        self.static_walls = ((torch.abs(x) > 0.94) | (torch.abs(y) > 0.94)).float().view(1, 1, COMPUTE_RES, COMPUTE_RES)
        self.wall_color = torch.tensor([50, 15, 60], dtype=torch.uint8, device=DEVICE).view(3, 1)

        wall_blur = self.static_walls.clone()
        for _ in range(4):
            wall_blur = F.avg_pool2d(wall_blur, kernel_size=5, stride=1, padding=2)
        self.wall_dist_field = wall_blur[0, 0]

        pad_w = F.pad(self.wall_dist_field.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode='replicate')
        self.wall_grad_x = 0.5 * (pad_w[0, 0, 1:-1, 2:] - pad_w[0, 0, 1:-1, :-2])
        self.wall_grad_y = 0.5 * (pad_w[0, 0, 2:, 1:-1] - pad_w[0, 0, :-2, 1:-1])

        self.actors = []
        self.damage_numbers = []
        self.combat_log = []
        self.combat_time = 0.0
        self.winner = None
        self.transition_timer = 2.2 

        self._generate_matchup(master_seed, ally_squad_configs)
        self.N = len(self.actors)

        if self.N > 0:
            self.actors[0].is_player = True

        self.IDEAL_SHAPE_CACHE = IDEAL_SHAPE

        self.node_pos = torch.zeros((self.N, 16, 2), device=DEVICE)
        for i, a in enumerate(self.actors):
            self.node_pos[i] = a.pos.unsqueeze(0) + IDEAL_SHAPE

        edge_indices = torch.triu_indices(16, 16, offset=1, device=DEVICE)
        self.edge_i = edge_indices[0]
        self.edge_j = edge_indices[1]
        self.edge_i_cpu = self.edge_i.cpu().numpy()
        self.edge_j_cpu = self.edge_j.cpu().numpy()

        self.rest_len = torch.norm(IDEAL_SHAPE[self.edge_i] - IDEAL_SHAPE[self.edge_j], dim=1).unsqueeze(0).repeat(self.N, 1)
        self.edge_intact = torch.ones((self.N, 120), dtype=torch.bool, device=DEVICE)

        self.team = torch.tensor([a.team for a in self.actors], device=DEVICE)
        self.hp = torch.ones(self.N, device=DEVICE)
        self.is_dead = torch.zeros(self.N, dtype=torch.bool, device=DEVICE)
        self.power = torch.tensor([a.power for a in self.actors], device=DEVICE, dtype=torch.float32)
        
        self.node_phases = (torch.rand((self.N, 16), device=DEVICE) * 2.0 - 1.0) * math.pi
        self.channel_timer = torch.zeros(self.N, device=DEVICE)
        self.prediction_error = torch.zeros(self.N, device=DEVICE)
        self.recent_damage_dealt = torch.zeros(self.N, device=DEVICE)
        
        self.target_pos_cache = torch.zeros((self.N, 2), device=DEVICE)

        w_keys = ["Sword", "Bow", "Magic", "Shield", "Heal", "Shuriken"]
        self.w_type = torch.tensor([w_keys.index(a.weapon) for a in self.actors], device=DEVICE)
        self.eng_range = torch.tensor([WEAPON_CONFIGS[a.weapon]["engage_range"] for a in self.actors], device=DEVICE)
        self.min_range = torch.tensor([WEAPON_CONFIGS[a.weapon]["min_range"] for a in self.actors], device=DEVICE)
        self.base_cooldown = torch.tensor([WEAPON_CONFIGS[a.weapon]["cooldown"] for a in self.actors], device=DEVICE)
        self.active_window = torch.tensor([WEAPON_CONFIGS[a.weapon]["active_window"] for a in self.actors], device=DEVICE)

        self.learned_velocity = torch.tensor([WEAPON_CONFIGS[a.weapon]["base_velocity"] for a in self.actors], device=DEVICE)
        self.learned_radius = torch.tensor([WEAPON_CONFIGS[a.weapon]["base_effect_radius"] for a in self.actors], device=DEVICE, dtype=torch.long)
        self.flank_angle_offset = torch.zeros(self.N, device=DEVICE)
        self.action_states = ["IDLE"] * self.N

        self.ghost_magnitude = 0.0
        self.is_veto_active = False

    def log_event(self, msg):
        if not self.combat_log or self.combat_log[-1] != msg:
            self.combat_log.append(msg)
            if len(self.combat_log) > 8: self.combat_log.pop(0)

    def _generate_matchup(self, seed, ally_squad_configs=None):
        if ally_squad_configs:
            spawn_y_positions = [400, 450, 150, 320, 500, 580, 300, 200]
            for i, cfg in enumerate(ally_squad_configs[:8]):
                pos = [150 if i < 2 else (220 if i < 6 else 100), spawn_y_positions[i]]
                col_g = int(180 + (len(cfg["name"]) * FEIGENBAUM_DELTA * 17) % 75)
                col_b = int(180 + (len(cfg["name"]) * FEIGENBAUM_DELTA * 31) % 75)
                act = SoftbodyActor(pos, 0, (0, col_g, col_b), cfg["name"], cfg["style"], cfg["weapon"], cfg["creature"], cfg.get("level", 1), cfg.get("quality", 90))
                self.actors.append(act)
        else:
            allies_configs = [
                {"style": "Mage", "weapon": "Magic", "creature": "Angel", "pos": [150, 400], "name": "FreeEEG16 Avatar", "level": 1},
                {"style": "Tank", "weapon": "Shield", "creature": "Dendro", "pos": [150, 450], "name": "Yggdrasil Oak", "level": 1},
                {"style": "Fighter", "weapon": "Sword", "creature": "Furry", "pos": [220, 150], "name": "Fenrir Strike", "level": 1},
                {"style": "Fighter", "weapon": "Sword", "creature": "Human", "pos": [220, 320], "name": "King Arthur", "level": 1},
                {"style": "Fighter", "weapon": "Bow", "creature": "Human", "pos": [220, 500], "name": "Robin Arrow", "level": 1},
                {"style": "Fighter", "weapon": "Shuriken", "creature": "Necro", "pos": [200, 580], "name": "Shadow Kunai", "level": 1},
                {"style": "Mage", "weapon": "Magic", "creature": "Demon", "pos": [100, 300], "name": "Lilith Abyss", "level": 1},
                {"style": "Healer", "weapon": "Heal", "creature": "Angel", "pos": [80, 200], "name": "Raphael Cure", "level": 1}
            ]
            for cfg in allies_configs:
                col_g = int(180 + (len(cfg["name"]) * FEIGENBAUM_DELTA * 17) % 75)
                col_b = int(180 + (len(cfg["name"]) * FEIGENBAUM_DELTA * 31) % 75)
                self.actors.append(SoftbodyActor(cfg["pos"], 0, (0, col_g, col_b), cfg["name"], cfg["style"], cfg["weapon"], cfg["creature"], cfg["level"], 90))

        weapons = ["Sword", "Bow", "Magic", "Heal", "Shield", "Shuriken"]
        creatures = ["Dendro", "Necro", "Demon", "Furry", "Human", "Angel"]
        enemy_styles = ["Fighter", "Fighter", "Mage", "Healer", "Tank", "Fighter", "Mage", "Tank"]
        
        enemy_lv = max(1, self.current_stage * 2 + 1)
        names = ["Hundun Guard", "Lich Thrall", "Astaroth Spawn", "Behemoth Pup", "Plague Drone", "Hanzo Disciple", "Azazel Spark", "Baphomet Disc"]
        
        for i in range(8):
            det_offset_x = int(((i * FEIGENBAUM_DELTA * 100) % 160) - 40)
            e_pos = [600 + det_offset_x, 100 + i * 85]
            w_idx = int((seed + i * 7) % len(weapons))
            c_idx = int((seed + i * 13) % len(creatures))
            
            if i == 0 and (self.current_stage % 5 == 0):
                act = SoftbodyActor(e_pos, 1, (220, 30, 0), f"BOSS St.{self.current_stage}", "Tank", "Shield", creatures[c_idx], enemy_lv + 5, 100)
                act.power *= 2.5; act.pin_x *= 2.2; act.pin_y *= 2.2
                act.pin_pos = act.pos.unsqueeze(0) + torch.stack([act.pin_x, act.pin_y], dim=1)
                act.rest_len = torch.norm(act.pin_pos[act.edge_i] - act.pin_pos[act.edge_j], dim=1)
            else:
                act = SoftbodyActor(e_pos, 1, (180, 80, 40), f"{names[i]} St.{self.current_stage}", enemy_styles[i], weapons[w_idx], creatures[c_idx], enemy_lv, 85)
            self.actors.append(act)

    def step(self, dt, eeg_c0_spectrum=None, eeg_freqs=None, ai_assist=False):
        self.combat_time += dt
        if self.winner is not None:
            self.transition_timer -= dt
            return

        self.channel_timer = torch.clamp(self.channel_timer - dt, min=0.0)

        com_flat = torch.nan_to_num(self.node_pos.mean(dim=1), nan=400.0)
        com_gx = ((com_flat[:, 0] / ARENA_WIDTH) * COMPUTE_RES).long().clamp(1, COMPUTE_RES-2)
        com_gy = ((com_flat[:, 1] / HEIGHT) * COMPUTE_RES).long().clamp(1, COMPUTE_RES-2)
        flat_com_idx = com_gy * COMPUTE_RES + com_gx

        valid_mask = ~self.is_dead
        valid_float = valid_mask.float()

        self.hp = torch.clamp(self.hp, 0.0, 1.0)
        distress = (1.0 - self.hp) * 2.5 * dt * valid_float
        gamma_emit = (self.power / 1000.0) * 0.05 * dt * valid_float
        alpha_emit = 0.5 * dt * valid_float

        for t_id in [0, 1]:
            team_m = (self.team == t_id).float()
            theta_inj = distress * team_m
            hgam_inj = gamma_emit * team_m
            alpha_inj = alpha_emit * team_m
            
            self.psi[0, L_DEEP, 0, B_THETA, t_id].view(-1).scatter_add_(0, flat_com_idx, theta_inj)
            self.psi[0, L_SUP, 0, B_HGAM, t_id].view(-1).scatter_add_(0, flat_com_idx, hgam_inj)
            self.psi[0, L_DEEP, 0, B_ALPHA, t_id].view(-1).scatter_add_(0, flat_com_idx, alpha_inj)

        # THETA-GAMMA PHASE-AMPLITUDE COUPLING (PAC)
        Re = self.psi[:, :, 0, :, :, :, :]
        Im = self.psi[:, :, 1, :, :, :, :]
        
        Amp_sq = Re**2 + Im**2 + 1e-8
        
        Re_theta = self.psi[:, L_DEEP, 0, B_THETA, :, :, :]
        Im_theta = self.psi[:, L_DEEP, 1, B_THETA, :, :, :]
        Phase_theta = torch.atan2(Im_theta, Re_theta + 1e-8)

        pac_gate = torch.clamp(torch.cos(Phase_theta) + 0.35, min=0.0, max=1.35)

        g_kerr = 2.45
        Gam_Re = self.psi[:, L_SUP, 0, 5:8, :, :, :]
        Gam_Im = self.psi[:, L_SUP, 1, 5:8, :, :, :]
        Gam_Amp_sq = torch.clamp(Amp_sq[:, L_SUP, 5:8, :, :, :], max=15.0)

        self.psi[:, L_SUP, 0, 5:8, :, :, :] += -Gam_Im * Gam_Amp_sq * g_kerr * pac_gate.unsqueeze(1) * dt
        self.psi[:, L_SUP, 1, 5:8, :, :, :] +=  Gam_Re * Gam_Amp_sq * g_kerr * pac_gate.unsqueeze(1) * dt

        Amp = torch.sqrt(Re**2 + Im**2 + 1e-8).squeeze(0)

        delta_cleansing = Amp[L_DEEP, B_DELTA].sum(dim=0) * 0.30
        deep_inhibition = torch.clamp((Amp[L_DEEP, B_ALPHA].sum(dim=0) + Amp[L_DEEP, B_BETA].sum(dim=0)) * 0.30, 0.0, 0.90)
        
        self.psi[0, L_SUP, :, B_LGAM:B_HGAM+1, :] *= (1.0 - (deep_inhibition + delta_cleansing) * dt * 3.0)
        
        beta_re_sum = Re[0, L_DEEP, B_BETA].sum(dim=0)
        beta_im_sum = Im[0, L_DEEP, B_BETA].sum(dim=0)
        Jx, Jy = self.solver.phase_to_momentum(beta_re_sum, beta_im_sum)
        self.u += Jx * 120.0 * dt
        self.v += Jy * 120.0 * dt

        # DIFFUSION & ADVECTION
        psi_flat = self.psi.view(1, 64, COMPUTE_RES, COMPUTE_RES)
        lap = self.solver.compute_laplacian(psi_flat).view(1, 2, 2, 8, 2, COMPUTE_RES, COMPUTE_RES)
        self.psi += lap * self.diff_rates * dt

        self.psi *= torch.clamp(torch.tensor(1.0 - 2.5 * dt, device=DEVICE), 0.0, 1.0)
        self.psi = torch.nan_to_num(self.psi, nan=0.0)
        self.psi = torch.clamp(self.psi, -20.0, 20.0)

        self.u *= torch.clamp(torch.tensor(1.0 - 2.0 * dt, device=DEVICE), 0.0, 1.0)
        self.u = torch.clamp(torch.nan_to_num(self.u, nan=0.0), -140.0, 140.0) 
        self.v *= torch.clamp(torch.tensor(1.0 - 2.0 * dt, device=DEVICE), 0.0, 1.0)
        self.v = torch.clamp(torch.nan_to_num(self.v, nan=0.0), -140.0, 140.0)
        
        self.u, self.v, singularity_mask = self.solver.apply_3d_vortex_stretching(self.u, self.v, dt)

        dynamic_inhibition = (deep_inhibition * 0.40).view(1, 1, COMPUTE_RES, COMPUTE_RES) if BCI_FEATURES.get(4, False) else 0.0
        dynamic_walls = torch.clamp(self.static_walls + dynamic_inhibition, 0.0, 1.0)
        self.u, self.v = self.solver.project(self.u, self.v, dynamic_walls)
        
        psi_advected = self.solver.advect(self.psi.view(1, 64, COMPUTE_RES, COMPUTE_RES), self.u, self.v, dt)
        self.psi = psi_advected.view(1, 2, 2, 8, 2, COMPUTE_RES, COMPUTE_RES)

        self.u = self.solver.advect(self.u, self.u, self.v, dt)
        self.v = self.solver.advect(self.v, self.u, self.v, dt)

        edge_sync = process_connectome_kinematics(self, dt, eeg_c0_spectrum, eeg_freqs, ai_assist)

        com_flat = torch.nan_to_num(self.node_pos.mean(dim=1), nan=400.0)
        node_uv_4d = torch.clamp((self.node_pos / torch.tensor([ARENA_WIDTH, HEIGHT], device=DEVICE)) * 2.0 - 1.0, -1.0, 1.0).view(1, 1, self.N * 16, 2)

        node_u = torch.nan_to_num(F.grid_sample(self.u, node_uv_4d, align_corners=True).squeeze().view(self.N, 16), nan=0.0)
        node_v = torch.nan_to_num(F.grid_sample(self.v, node_uv_4d, align_corners=True).squeeze().view(self.N, 16), nan=0.0)
        fluid_drift = torch.stack([node_u, node_v], dim=2) * KINEMATICS_PHYSICS_CONFIG.get("FLUID_DRIFT_GAIN", 15.0)

        # Build ideal shape template rotated by actor's facing angle
        actor_angles = torch.tensor([a.angle for a in self.actors], device=DEVICE)
        cos_a = torch.cos(actor_angles).unsqueeze(1)
        sin_a = torch.sin(actor_angles).unsqueeze(1)

        rot_x = IDEAL_SHAPE[:, 0].unsqueeze(0) * cos_a - IDEAL_SHAPE[:, 1].unsqueeze(0) * sin_a
        rot_y = IDEAL_SHAPE[:, 0].unsqueeze(0) * sin_a + IDEAL_SHAPE[:, 1].unsqueeze(0) * cos_a
        ideal_pos_all = com_flat.unsqueeze(1) + torch.stack([rot_x, rot_y], dim=2)

        node_coherence = torch.zeros((self.N, 16), device=DEVICE)
        edge_i_exp_1d = self.edge_i.unsqueeze(0).expand(self.N, -1)
        edge_j_exp_1d = self.edge_j.unsqueeze(0).expand(self.N, -1)
        
        node_coherence.scatter_add_(1, edge_i_exp_1d, edge_sync)
        node_coherence.scatter_add_(1, edge_j_exp_1d, edge_sync)
        node_coherence /= 15.0 
        
        well_depth = KINEMATICS_PHYSICS_CONFIG.get("HOLOGRAPHIC_WELL_DEPTH", 25.0)
        holographic_well_depth = well_depth * torch.clamp(node_coherence + 0.35, 0.0, 1.0)
        f_holographic_well = (ideal_pos_all - self.node_pos) * holographic_well_depth.unsqueeze(2)

        pos_i = self.node_pos[:, self.edge_i, :]
        pos_j = self.node_pos[:, self.edge_j, :]
        d_vec = pos_i - pos_j
        d_curr = torch.norm(d_vec, dim=2) + 1e-5
        direction = d_vec / d_curr.unsqueeze(2)
        
        wave_standing_phase = torch.sin(math.pi * torch.clamp(d_curr / (self.rest_len + 1e-5), 0.1, 2.5))
        bjerknes_mag = KINEMATICS_PHYSICS_CONFIG.get("BJERKNES_FORCE_MAGNITUDE", 60.0)
        bjerknes_force_mag = bjerknes_mag * edge_sync * self.edge_intact.float()
        bjerknes_forces = direction * bjerknes_force_mag.unsqueeze(2)
        
        total_wave_force = torch.zeros((self.N, 16, 2), device=DEVICE)
        edge_i_exp = self.edge_i.unsqueeze(0).unsqueeze(2).expand(self.N, -1, 2)
        edge_j_exp = self.edge_j.unsqueeze(0).unsqueeze(2).expand(self.N, -1, 2)
        
        total_wave_force.scatter_add_(1, edge_i_exp, -bjerknes_forces)
        total_wave_force.scatter_add_(1, edge_j_exp, bjerknes_forces)

        wave_velocity = f_holographic_well + total_wave_force * 0.25 + fluid_drift
        wave_velocity = torch.nan_to_num(wave_velocity, nan=0.0)
        
        vel_mag = torch.norm(wave_velocity, dim=2, keepdim=True) + 1e-5
        max_wave_speed = KINEMATICS_PHYSICS_CONFIG.get("MAX_WAVE_SPEED", 160.0)
        clamped_wave_vel = torch.where(vel_mag > max_wave_speed, wave_velocity * (max_wave_speed / vel_mag), wave_velocity)
        
        self.node_pos += clamped_wave_vel * dt
        self.node_pos = torch.nan_to_num(self.node_pos, nan=400.0)

        # Smooth normal wall ejection while preserving tangential sliding velocity
        node_gx = ((self.node_pos[..., 0] / ARENA_WIDTH) * COMPUTE_RES).long().clamp(0, COMPUTE_RES - 1)
        node_gy = ((self.node_pos[..., 1] / HEIGHT) * COMPUTE_RES).long().clamp(0, COMPUTE_RES - 1)
        inside_wall = self.static_walls[0, 0, node_gy, node_gx] > 0.2

        if inside_wall.any():
            gx_sample = self.wall_grad_x[node_gy, node_gx]
            gy_sample = self.wall_grad_y[node_gy, node_gx]
            grad_mag = torch.sqrt(gx_sample**2 + gy_sample**2 + 1e-5)
            
            push_x = -gx_sample / grad_mag
            push_y = -gy_sample / grad_mag
            push_dir = torch.stack([push_x, push_y], dim=-1)
            
            pushed_pos = self.node_pos + push_dir * 4.0
            self.node_pos = torch.where(inside_wall.unsqueeze(-1), pushed_pos, self.node_pos)

        self.node_pos[..., 0].clamp_(40.0, ARENA_WIDTH - 40.0)
        self.node_pos[..., 1].clamp_(40.0, HEIGHT - 40.0)

        com_flat_np = self.node_pos.mean(dim=1).cpu().numpy()
        is_dead_np = self.is_dead.cpu().numpy()

        for i in range(self.N):
            act = self.actors[i]
            act.pos = com_flat_np[i]
            act.is_dead = bool(is_dead_np[i])
            act.current_action = self.action_states[i]

        if not any(self.team[~self.is_dead] == 0): 
            self.winner = "Team 1 (Horde)"
        elif not any(self.team[~self.is_dead] == 1): 
            self.winner = "Team 0 (Alliance)"
        elif self.combat_time >= COMBAT_BALANCE_CONFIG["MATCH_DURATION_LIMIT"]: 
            self.winner = "Team 1 (Defeat - Timeout)"
