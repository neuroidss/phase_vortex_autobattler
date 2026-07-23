import torch
import torch.nn.functional as F
import math
import numpy as np

from config import *
from fluid_solver import SafeComplexLaminarFluidSolver
from softbody_actor import SoftbodyActor
from ai_tactics import process_substrate_ai, compute_adaptive_attack_params

class BossFightArena:
    def __init__(self, master_seed=TOURNAMENT_SEED, current_stage=1, ally_level=20, alch_resources=0.0):
        self.current_stage = current_stage
        self.ally_level = ally_level
        self.alch_resources = alch_resources
        
        self.solver = SafeComplexLaminarFluidSolver(COMPUTE_RES, DEVICE)
        self.u = torch.zeros((1, 1, COMPUTE_RES, COMPUTE_RES), device=DEVICE)
        self.v = torch.zeros((1, 1, COMPUTE_RES, COMPUTE_RES), device=DEVICE)
        self.psi = torch.zeros((1, 2, 2, 8, 2, COMPUTE_RES, COMPUTE_RES), device=DEVICE)
        
        y, x = self.solver.grid_y, self.solver.grid_x
        self.static_walls = ((torch.abs(x) > 0.94) | (torch.abs(y) > 0.94)).float().view(1, 1, COMPUTE_RES, COMPUTE_RES)
        self.wall_color = torch.tensor([50, 15, 60], dtype=torch.uint8, device=DEVICE).view(3, 1)
        
        self.actors = []
        self.damage_numbers = []
        self.combat_log = []
        self.combat_time = 0.0
        self.winner = None
        self.transition_timer = 2.2 

        self._generate_matchup(master_seed)

    def log_event(self, msg):
        if not self.combat_log or self.combat_log[-1] != msg:
            self.combat_log.append(msg)
            if len(self.combat_log) > 8: self.combat_log.pop(0)

    def _generate_matchup(self, seed):
        allies_configs = [
            {"style": "Tank", "weapon": "Shield", "creature": "Angel", "pos": [150, 200], "name": "Gabriel Aegis"},
            {"style": "Tank", "weapon": "Shield", "creature": "Dendro", "pos": [150, 450], "name": "Yggdrasil Oak"},
            {"style": "Fighter", "weapon": "Sword", "creature": "Furry", "pos": [220, 150], "name": "Fenrir Strike"},
            {"style": "Fighter", "weapon": "Sword", "creature": "Human", "pos": [220, 320], "name": "King Arthur"},
            {"style": "Fighter", "weapon": "Bow", "creature": "Human", "pos": [220, 500], "name": "Robin Arrow"},
            {"style": "Fighter", "weapon": "Shuriken", "creature": "Necro", "pos": [200, 580], "name": "Shadow Kunai"},
            {"style": "Mage", "weapon": "Magic", "creature": "Demon", "pos": [100, 300], "name": "Lilith Abyss"},
            {"style": "Healer", "weapon": "Heal", "creature": "Angel", "pos": [80, 400], "name": "Raphael Cure"}
        ]
        for cfg in allies_configs:
            col_g = int(180 + (len(cfg["name"]) * FEIGENBAUM_DELTA * 17) % 75)
            col_b = int(180 + (len(cfg["name"]) * FEIGENBAUM_DELTA * 31) % 75)
            self.actors.append(SoftbodyActor(cfg["pos"], 0, (0, col_g, col_b), cfg["name"], cfg["style"], cfg["weapon"], cfg["creature"], self.ally_level, 95))

        weapons = ["Sword", "Bow", "Magic", "Heal", "Shield", "Shuriken"]
        creatures = ["Dendro", "Necro", "Demon", "Furry", "Human", "Angel"]
        enemy_styles = ["Fighter", "Fighter", "Mage", "Healer", "Tank", "Fighter", "Mage", "Tank"]
        enemy_lv = int(5 * (1.08) ** self.current_stage) + self.current_stage * 2
        names = ["Hundun Guard", "Lich Thrall", "Astaroth Spawn", "Behemoth Pup", "Plague Drone", "Hanzo Disciple", "Azazel Spark", "Baphomet Disc"]
        
        for i in range(8):
            det_offset_x = int(((i * FEIGENBAUM_DELTA * 100) % 160) - 40)
            e_pos = [600 + det_offset_x, 100 + i * 85]
            w_idx = int((seed + i * 7) % len(weapons))
            c_idx = int((seed + i * 13) % len(creatures))
            
            if i == 0 and (self.current_stage % 5 == 0):
                act = SoftbodyActor(e_pos, 1, (220, 30, 0), "BOSS", "Tank", "Shield", creatures[c_idx], enemy_lv+10, 100)
                act.power *= 3; act.pin_x *= 2.5; act.pin_y *= 2.5
                act.pin_pos = act.pos.unsqueeze(0) + torch.stack([act.pin_x, act.pin_y], dim=1)
                act.rest_len = torch.norm(act.pin_pos[act.edge_i] - act.pin_pos[act.edge_j], dim=1)
            else:
                act = SoftbodyActor(e_pos, 1, (180, 80, 40), names[i], enemy_styles[i], weapons[w_idx], creatures[c_idx], enemy_lv, 85)
            self.actors.append(act)

    def _weapon_cast(self, source, target_pos, dt, weapon_type):
        params = compute_adaptive_attack_params(source, target_pos)
        s_pos = source.pos.cpu().numpy()
        dir_x, dir_y = params["dir"]
        
        source.target_pos_cache = np.array([s_pos[0] + dir_x * params["dist"], s_pos[1] + dir_y * params["dist"]])

        offset = params["spawn_offset"]
        inj_x, inj_y = s_pos[0] + dir_x * offset, s_pos[1] + dir_y * offset
        gx, gy = int((inj_x / ARENA_WIDTH) * COMPUTE_RES), int((inj_y / HEIGHT) * COMPUTE_RES)
        r = params["radius"]
        pwr = params["power"]
        vel = params["velocity"]
        
        if not (r <= gx < COMPUTE_RES - r and r <= gy < COMPUTE_RES - r):
            return False

        if weapon_type == "Sword":
            enemy_team = 1 if source.team == 0 else 0
            self.psi[0, L_SUP, :, B_LGAM:B_HGAM+1, enemy_team, gy-r:gy+r+1, gx-r:gx+r+1] = 0.0
            self.psi[0, L_DEEP, 0, B_BETA, source.team, gy-r:gy+r+1, gx-r:gx+r+1] += pwr * 0.6 * dt
            self.psi[0, L_SUP, 0, B_HGAM, source.team, gy-r:gy+r+1, gx-r:gx+r+1] += dir_x * pwr * dt
            self.psi[0, L_SUP, 1, B_HGAM, source.team, gy-r:gy+r+1, gx-r:gx+r+1] += dir_y * pwr * dt
            self.u[0, 0, gy-r:gy+r+1, gx-r:gx+r+1] += dir_x * vel * dt
            self.v[0, 0, gy-r:gy+r+1, gx-r:gx+r+1] += dir_y * vel * dt

        elif weapon_type == "Bow":
            self.psi[0, L_SUP, 0, B_MGAM, source.team, gy-r:gy+r+1, gx-r:gx+r+1] += dir_x * pwr
            self.psi[0, L_SUP, 1, B_MGAM, source.team, gy-r:gy+r+1, gx-r:gx+r+1] += dir_y * pwr
            self.u[0, 0, gy-r:gy+r+1, gx-r:gx+r+1] += dir_x * vel
            self.v[0, 0, gy-r:gy+r+1, gx-r:gx+r+1] += dir_y * vel

        elif weapon_type == "Magic":
            self.psi[0, L_SUP, 0, B_HGAM, source.team, gy-r:gy+r+1, gx-r:gx+r+1] += dir_x * pwr * dt
            self.psi[0, L_SUP, 1, B_HGAM, source.team, gy-r:gy+r+1, gx-r:gx+r+1] += dir_y * pwr * dt
            self.u[0, 0, gy-r:gy+r+1, gx-r:gx+r+1] += dir_x * vel * dt
            self.v[0, 0, gy-r:gy+r+1, gx-r:gx+r+1] += dir_y * vel * dt

        elif weapon_type == "Shield":
            self.psi[0, L_DEEP, 0, B_ALPHA, source.team, gy-r:gy+r+1, gx-r:gx+r+1] += pwr * dt

        elif weapon_type == "Heal":
            self.psi[0, L_SUP, 0, B_THETA, source.team, gy-r:gy+r+1, gx-r:gx+r+1] += pwr * dt

        elif weapon_type == "Shuriken":
            w_cfg = WEAPON_CONFIGS["Shuriken"]
            source.pin_pos[:, 0] -= dir_x * w_cfg["backdodge_impulse"]
            source.pin_pos[:, 1] -= dir_y * w_cfg["backdodge_impulse"]
            for a in [-0.42, 0.0, 0.42]:
                rx, ry = dir_x * math.cos(a) - dir_y * math.sin(a), dir_x * math.sin(a) + dir_y * math.cos(a)
                ix, iy = s_pos[0] + rx * offset, s_pos[1] + ry * offset
                ggx, ggy = int((ix / ARENA_WIDTH) * COMPUTE_RES), int((iy / HEIGHT) * COMPUTE_RES)
                if r <= ggx < COMPUTE_RES - r and r <= ggy < COMPUTE_RES - r:
                    self.psi[0, L_SUP, 0, B_LGAM, source.team, ggy-r:ggy+r+1, ggx-r:ggx+r+1] += float(rx * pwr)
                    self.psi[0, L_SUP, 1, B_LGAM, source.team, ggy-r:ggy+r+1, ggx-r:ggx+r+1] += float(ry * pwr)
                    self.u[0, 0, ggy-r:ggy+r+1, ggx-r:ggx+r+1] += float(rx * vel)
                    self.v[0, 0, ggy-r:ggy+r+1, ggx-r:ggx+r+1] += float(ry * vel)
        return True

    def step(self, dt):
        self.combat_time += dt
        if self.winner is not None:
            self.transition_timer -= dt
            return

        # 1. EMISSION: FAST VECTORIZED
        for act in self.actors:
            if act.is_dead: continue
            gy_n = int(act.pos[1].item() / HEIGHT * COMPUTE_RES)
            gx_n = int(act.pos[0].item() / ARENA_WIDTH * COMPUTE_RES)
            r = 1
            y0, y1 = max(0, gy_n-r), min(COMPUTE_RES, gy_n+r+1)
            x0, x1 = max(0, gx_n-r), min(COMPUTE_RES, gx_n+r+1)
            
            if act.integrity < 0.95:
                self.psi[0, L_DEEP, 0, B_THETA, act.team, y0:y1, x0:x1] += (1.0 - act.integrity) * 5.0 * dt
            self.psi[0, L_SUP, 0, B_HGAM, act.team, y0:y1, x0:x1] += (act.power / 1000.0) * 3.0 * dt
            self.psi[0, L_DEEP, 0, B_ALPHA, act.team, y0:y1, x0:x1] += 2.0 * dt

        # Physics resolution
        Re, Im = self.psi[0, :, 0], self.psi[0, :, 1]
        Amp = torch.sqrt(Re**2 + Im**2 + 1e-8)

        delta_cleansing = Amp[L_DEEP, B_DELTA].sum(dim=0) * 0.25
        deep_inhibition = torch.clamp((Amp[L_DEEP, B_ALPHA].sum(dim=0) + Amp[L_DEEP, B_BETA].sum(dim=0)) * 0.25, 0.0, 0.90)
        
        for t in range(2):
            self.psi[0, L_SUP, 0, B_LGAM:B_HGAM+1, t] *= (1.0 - (deep_inhibition + delta_cleansing) * dt * 3.0)
            self.psi[0, L_SUP, 1, B_LGAM:B_HGAM+1, t] *= (1.0 - (deep_inhibition + delta_cleansing) * dt * 3.0)
        
        beta_re_sum, beta_im_sum = Re[L_DEEP, B_BETA].sum(dim=0), Im[L_DEEP, B_BETA].sum(dim=0)
        Jx, Jy = self.solver.phase_to_momentum(beta_re_sum, beta_im_sum)
        self.u += Jx * 120.0 * dt
        self.v += Jy * 120.0 * dt
        
        for band in [B_LGAM, B_MGAM, B_HGAM]:
            for t in range(2):
                gamma_amp_sq = torch.tanh(Re[L_SUP, band, t]**2 + Im[L_SUP, band, t]**2)
                self.psi[0, L_SUP, 0, band, t] += -Im[L_SUP, band, t] * gamma_amp_sq * 0.10 * dt
                self.psi[0, L_SUP, 1, band, t] +=  Re[L_SUP, band, t] * gamma_amp_sq * 0.10 * dt

        for l in range(2):
            for b in range(8):
                for t in range(2):
                    self.psi[0, l, 0, b, t] += self.solver.compute_laplacian(self.psi[0, l, 0, b, t]) * (0.04 if b < 5 else 0.01) * dt
                    self.psi[0, l, 1, b, t] += self.solver.compute_laplacian(self.psi[0, l, 1, b, t]) * (0.04 if b < 5 else 0.01) * dt

        self.psi *= torch.clamp(torch.tensor(1.0 - 2.5 * dt, device=DEVICE), 0.0, 1.0)
        self.u *= torch.clamp(torch.tensor(1.0 - 5.5 * dt, device=DEVICE), 0.0, 1.0)
        self.v *= torch.clamp(torch.tensor(1.0 - 5.5 * dt, device=DEVICE), 0.0, 1.0)
        
        self.u, self.v = self.solver.project(self.u, self.v, self.static_walls)
        
        for l in range(2):
            for p in range(2):
                for t in range(2):
                    self.psi[:, l, p, :, t] = self.solver.advect(self.psi[:, l, p, :, t], self.u, self.v, dt)
        self.u = self.solver.advect(self.u, self.u, self.v, dt)
        self.v = self.solver.advect(self.v, self.u, self.v, dt)

        # Apply Damage & Self-Harm immunity
        Amp_updated = torch.sqrt(self.psi[0, :, 0]**2 + self.psi[0, :, 1]**2 + 1e-8)
        for act in self.actors:
            if act.is_dead: continue
            gx_n = ((act.pin_pos[:, 0] / ARENA_WIDTH) * COMPUTE_RES).long().clamp(0, COMPUTE_RES-1)
            gy_n = ((act.pin_pos[:, 1] / HEIGHT) * COMPUTE_RES).long().clamp(0, COMPUTE_RES-1)
            self.psi[0, L_SUP, :, B_LGAM:B_HGAM+1, act.team, gy_n, gx_n] = 0.0

        for act in self.actors:
            if act.is_dead: continue
            node_uv = torch.clamp((act.pin_pos / torch.tensor([ARENA_WIDTH, HEIGHT], device=DEVICE)) * 2.0 - 1.0, -1.0, 1.0).view(1, 1, 16, 2)
            enemy_t = 1 if act.team == 0 else 0
            
            s_dmg = sum(F.grid_sample(Amp_updated[L_SUP, b, enemy_t].unsqueeze(0).unsqueeze(0), node_uv, align_corners=True).squeeze().mean().item() for b in [B_LGAM, B_MGAM, B_HGAM])
            if s_dmg > 0.2:
                dmg_rate = s_dmg * COMBAT_BALANCE_CONFIG["DAMAGE_SCALE_BASE"] * 100.0
                act.integrity = max(0.0, act.integrity - dmg_rate * dt)
                
                for attacker in self.actors:
                    if attacker.team == enemy_t and not attacker.is_dead:
                        attacker.recent_damage_dealt += dmg_rate * dt * 0.25

                if (int(act.integrity * 1000 + self.combat_time * 100) % 7 == 0):
                    self.damage_numbers.append({"pos": [act.pos[0].item(), act.pos[1].item()], "text": f"-{int(dmg_rate*10)}", "life": 1.0, "color": (255, 100, 100) if act.team==0 else (0, 255, 255)})
            
            s_heal = F.grid_sample(Amp_updated[L_SUP, B_THETA, act.team].unsqueeze(0).unsqueeze(0), node_uv, align_corners=True).squeeze().mean().item()
            if s_heal > 0.2 and act.integrity < 1.0: act.integrity = min(1.0, act.integrity + s_heal * COMBAT_BALANCE_CONFIG["BASE_HEAL_RATE"] * dt)
            if act.integrity <= 0.005: act.is_dead = True

        # BATCHED FAST COLLISION RESOLUTION (O(1) in C++)
        active_actors = [a for a in self.actors if not a.is_dead]
        if len(active_actors) > 1:
            pos_t = torch.stack([a.pos for a in active_actors])
            dists = torch.cdist(pos_t, pos_t)
            overlap = F.relu(52.0 - dists)
            overlap.fill_diagonal_(0)
            dirs = (pos_t.unsqueeze(1) - pos_t.unsqueeze(0)) / (dists.unsqueeze(2) + 1e-5)
            push = (dirs * overlap.unsqueeze(2)).sum(dim=1) * 25.0 * dt
            for i, a in enumerate(active_actors):
                a.pin_pos += push[i]

        # SUBSTRATE-NATIVE TENSOR COMPUTING
        actions_to_cast = process_substrate_ai(self.actors, self.psi, self.u, self.v, dt, ARENA_WIDTH, HEIGHT, COMPUTE_RES, DEVICE)

        for act in actions_to_cast:
            virtual_target = act.pos + act.intent_dir * 150.0
            self._weapon_cast(act, virtual_target, dt, act.weapon)

        for act in self.actors:
            if act.is_dead: continue
            act.pos.copy_(act.calculate_covariance())
            
            cos_a, sin_a = math.cos(act.angle), math.sin(act.angle)
            ideal_pos = act.pos.unsqueeze(0) + torch.stack([act.pin_x * cos_a - act.pin_y * sin_a, act.pin_x * sin_a + act.pin_y * cos_a], dim=1)
            
            act.pin_pos += (act.update_120_springs(ideal_pos) * 0.45 + torch.stack([s_u[0] if (s_u:=F.grid_sample(self.u, torch.clamp((act.pin_pos/torch.tensor([ARENA_WIDTH, HEIGHT], device=DEVICE))*2.0-1.0, -1.0, 1.0).view(1,1,16,2), align_corners=True).squeeze()).dim()==2 else s_u, s_v[0] if (s_v:=F.grid_sample(self.v, torch.clamp((act.pin_pos/torch.tensor([ARENA_WIDTH, HEIGHT], device=DEVICE))*2.0-1.0, -1.0, 1.0).view(1,1,16,2), align_corners=True).squeeze()).dim()==2 else s_v], dim=1) * 12.0 * 0.10) * dt
            act.apply_cohesion_constraint(ideal_pos)
            act.pin_pos[:, 0] = torch.clamp(act.pin_pos[:, 0], 40.0, ARENA_WIDTH - 40.0); act.pin_pos[:, 1] = torch.clamp(act.pin_pos[:, 1], 40.0, HEIGHT - 40.0)

        if not any(a.team == 0 and not a.is_dead for a in self.actors): self.winner = "Team 1 (Horde)"
        elif not any(a.team == 1 and not a.is_dead for a in self.actors): self.winner = "Team 0 (Alliance)"
        self.damage_numbers = [ft for ft in self.damage_numbers if (ft.update({'life': ft['life'] - dt, 'pos': [ft['pos'][0], ft['pos'][1] - 35.0*dt]}) or ft['life'] > 0)]
