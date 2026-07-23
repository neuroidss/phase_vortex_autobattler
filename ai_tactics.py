import math
import numpy as np
import torch
import torch.nn.functional as F
from config import (
    WEAPON_CONFIGS, CREATURE_CONFIGS, COMBAT_BALANCE_CONFIG, FEIGENBAUM_DELTA,
    L_SUP, L_DEEP, B_HGAM, B_THETA, B_ALPHA
)

def process_substrate_ai(actors, psi, u, v, dt, arena_w, arena_h, res, device):
    """
    Fully Vectorized Substrate-Native AI.
    Calculates field diffusion, gradients, and targets in single GPU passes.
    Zero Python loops for grid math.
    """
    Re, Im = psi[0, :, 0], psi[0, :, 1]
    Amp = torch.sqrt(Re**2 + Im**2 + 1e-8)

    # 1. FAST GLOBAL BLUR (Tensor Chemotaxis)
    # Быстрое размытие полей для "запаха" на всей арене без циклов
    def diffuse(field):
        f = field.view(2, 1, res, res)
        for _ in range(3): # 3 итерации размытия 9x9
            f = F.avg_pool2d(f, kernel_size=9, stride=1, padding=4)
        return f.view(2, res, res)

    Gam_blur = diffuse(Amp[L_SUP, B_HGAM])
    The_blur = diffuse(Amp[L_DEEP, B_THETA])
    Alp_blur = diffuse(Amp[L_DEEP, B_ALPHA])

    # 2. GRADIENTS
    def get_grad(f):
        gy, gx = torch.gradient(f, dim=(1, 2))
        mag = torch.sqrt(gx**2 + gy**2) + 1e-5
        return gx/mag, gy/mag # Нормализованный вектор градиента

    gx_Gam, gy_Gam = get_grad(Gam_blur)
    gx_The, gy_The = get_grad(The_blur)
    gx_Alp, gy_Alp = get_grad(Alp_blur)

    active = [a for a in actors if not a.is_dead]
    if not active: return []
    
    # Сборка позиций в один GPU-тензор
    pos_t = torch.stack([a.pos for a in active])
    uv = (pos_t / torch.tensor([arena_w, arena_h], device=device)) * 2.0 - 1.0
    uv_grid = uv.view(1, -1, 1, 2) # [1, N, 1, 2]
    
    # 3. BATCHED SAMPLING (Один вызов C++ для всех слаймов!)
    u_s = F.grid_sample(u, uv_grid, align_corners=True).view(-1)
    v_s = F.grid_sample(v, uv_grid, align_corners=True).view(-1)
    
    gx_Gam_0 = F.grid_sample(gx_Gam[0].view(1,1,res,res), uv_grid, align_corners=True).view(-1)
    gy_Gam_0 = F.grid_sample(gy_Gam[0].view(1,1,res,res), uv_grid, align_corners=True).view(-1)
    gx_The_0 = F.grid_sample(gx_The[0].view(1,1,res,res), uv_grid, align_corners=True).view(-1)
    gy_The_0 = F.grid_sample(gy_The[0].view(1,1,res,res), uv_grid, align_corners=True).view(-1)
    gx_Alp_0 = F.grid_sample(gx_Alp[0].view(1,1,res,res), uv_grid, align_corners=True).view(-1)
    gy_Alp_0 = F.grid_sample(gy_Alp[0].view(1,1,res,res), uv_grid, align_corners=True).view(-1)
    
    gx_Gam_1 = F.grid_sample(gx_Gam[1].view(1,1,res,res), uv_grid, align_corners=True).view(-1)
    gy_Gam_1 = F.grid_sample(gy_Gam[1].view(1,1,res,res), uv_grid, align_corners=True).view(-1)
    gx_The_1 = F.grid_sample(gx_The[1].view(1,1,res,res), uv_grid, align_corners=True).view(-1)
    gy_The_1 = F.grid_sample(gy_The[1].view(1,1,res,res), uv_grid, align_corners=True).view(-1)
    gx_Alp_1 = F.grid_sample(gx_Alp[1].view(1,1,res,res), uv_grid, align_corners=True).view(-1)
    gy_Alp_1 = F.grid_sample(gy_Alp[1].view(1,1,res,res), uv_grid, align_corners=True).view(-1)

    # 4. МАТРИЦА РАССТОЯНИЙ (Batch Tactical Distance)
    dists = torch.cdist(pos_t, pos_t)
    t0_mask = torch.tensor([a.team == 0 for a in active], device=device)
    t1_mask = ~t0_mask

    actions_to_cast = []

    for i, act in enumerate(active):
        if act.channel_duration > 0:
            act.channel_duration -= dt
            actions_to_cast.append(act)
            act.current_action = "[CHANNELING]"
            act.pin_pos[:, 0] += act.intent_dir[0] * 5.0 * dt
            act.pin_pos[:, 1] += act.intent_dir[1] * 5.0 * dt
            continue

        my_t = act.team

        # Считываем градиенты полей из пре-вычисленного батча
        if my_t == 0:
            ggx_en, ggy_en = gx_Gam_1[i].item(), gy_Gam_1[i].item()
            gtx_en, gty_en = gx_The_1[i].item(), gy_The_1[i].item()
            gtx_al, gty_al = gx_The_0[i].item(), gy_The_0[i].item()
            gax_al, gay_al = gx_Alp_0[i].item(), gy_Alp_0[i].item()
        else:
            ggx_en, ggy_en = gx_Gam_0[i].item(), gy_Gam_0[i].item()
            gtx_en, gty_en = gx_The_0[i].item(), gy_The_0[i].item()
            gtx_al, gty_al = gx_The_1[i].item(), gy_The_1[i].item()
            gax_al, gay_al = gx_Alp_1[i].item(), gy_Alp_1[i].item()

        cu, cv = u_s[i].item(), v_s[i].item()

        # Affinity (Векторное притяжение)
        aff = act.affinity
        dir_x = (aff.get('enemy_gamma', 0.0) * ggx_en + 
                 aff.get('enemy_theta', 0.0) * gtx_en +
                 aff.get('ally_theta', 0.0)  * gtx_al + 
                 aff.get('ally_alpha', 0.0)  * gax_al + 
                 aff.get('fluid_flow', 0.0)  * cu)
        dir_y = (aff.get('enemy_gamma', 0.0) * ggy_en + 
                 aff.get('enemy_theta', 0.0) * gty_en +
                 aff.get('ally_theta', 0.0)  * gty_al + 
                 aff.get('ally_alpha', 0.0)  * gay_al + 
                 aff.get('fluid_flow', 0.0)  * cv)

        # Tactical Spacing & Target Lock
        en_mask = t1_mask if my_t == 0 else t0_mask
        target_dist = 1000.0
        in_range = False
        
        if en_mask.any():
            en_dists = dists[i][en_mask]
            min_dist_idx = torch.argmin(en_dists)
            target_dist = en_dists[min_dist_idx].item()
            
            # Находим саму цель для отрисовки видоискателя
            en_indices = torch.where(en_mask)[0]
            target_actor = active[en_indices[min_dist_idx]]
            act.target_pos_cache = target_actor.pos.cpu().numpy()

            w_cfg = WEAPON_CONFIGS.get(act.weapon, {})
            engage_dist = w_cfg.get("engage_range", 100.0)
            min_range = w_cfg.get("min_range", 50.0)
            
            if target_dist > engage_dist:
                act.current_action = "[SEEK]"
            elif target_dist < min_range:
                act.current_action = "[KITE]"
                tx = target_actor.pos[0].item() - act.pos[0].item()
                ty = target_actor.pos[1].item() - act.pos[1].item()
                t_mag = math.hypot(tx, ty) + 1e-5
                dir_x += -(tx / t_mag) * 3.0 # Резкий стрейф назад
                dir_y += -(ty / t_mag) * 3.0
            else:
                act.current_action = "[AIMING]"
                in_range = True

        # Cubic Bounds (Магнитные края арены)
        ux = (act.pos[0].item() / arena_w) * 2.0 - 1.0
        uy = (act.pos[1].item() / arena_h) * 2.0 - 1.0
        dir_x += -(ux ** 3) * 3.0
        dir_y += -(uy ** 3) * 3.0

        # Anti-clump (Расталкивание союзников)
        al_mask = t0_mask if my_t == 0 else t1_mask
        al_mask_copy = al_mask.clone()
        al_mask_copy[i] = False 
        if al_mask_copy.any():
            al_dists = dists[i][al_mask_copy]
            close_mask = al_dists < 65.0
            if close_mask.any():
                al_indices = torch.where(al_mask_copy)[0][close_mask]
                for idx in al_indices:
                    ally = active[idx]
                    adx = act.pos[0].item() - ally.pos[0].item()
                    ady = act.pos[1].item() - ally.pos[1].item()
                    adist = dists[i][idx].item() + 1e-5
                    dir_x += (adx / adist) * (65.0 - adist) / 65.0 * 2.0
                    dir_y += (ady / adist) * (65.0 - adist) / 65.0 * 2.0

        # Моментум и нормализация
        mag = math.hypot(dir_x, dir_y) + 1e-5
        dir_x, dir_y = dir_x / mag, dir_y / mag
        old_dir = act.intent_dir
        dir_x = dir_x * 0.3 + old_dir[0].item() * 0.7
        dir_y = dir_y * 0.3 + old_dir[1].item() * 0.7
        mag = math.hypot(dir_x, dir_y) + 1e-5
        act.intent_dir = torch.tensor([dir_x / mag, dir_y / mag], device=device)

        c_cfg = CREATURE_CONFIGS.get(act.creature, {"speed_mult": 1.0})
        move_speed = 85.0 * c_cfg["speed_mult"]
        act.pin_pos[:, 0] += act.intent_dir[0] * move_speed * dt
        act.pin_pos[:, 1] += act.intent_dir[1] * move_speed * dt

        # --- KURAMOTO PHASE OSCILLATOR (Trigger) ---
        act.cooldown += dt 
        phases = act.node_phases
        
        # d(theta_i)/dt = omega_i + K * sum(sin(theta_j - theta_i))
        coupling = torch.sin(phases.unsqueeze(0) - phases.unsqueeze(1)).mean(dim=1)
        
        en_t_idx = 1 if act.team == 0 else 0
        loc_exc = Amp[L_SUP, B_HGAM, en_t_idx, int((act.pos[1].item()/arena_h)*res), int((act.pos[0].item()/arena_w)*res)].item()
        
        base_omega = 5.0 # Всегда вращаются!
        sync_K = (loc_exc * 25.0) + (act.cooldown * 5.0 if in_range else 0.0)
        
        act.node_phases += (base_omega * dt) + (sync_K * coupling * dt)

        cos_p, sin_p = torch.cos(phases).mean(), torch.sin(phases).mean()
        coherence = math.hypot(cos_p.item(), sin_p.item())
        act.prediction_error = 1.0 - coherence 

        # Атака происходит только если когерентность 100% И враг в зоне поражения
        if coherence > 0.95 and in_range:
            w_cfg = WEAPON_CONFIGS.get(act.weapon, {})
            if w_cfg.get("type") in ["channeled", "defensive", "support", "melee"]:
                act.channel_duration = w_cfg.get("active_window", 0.35)
            
            # Лочим вектор жестко в цель перед кастом
            act.intent_dir = torch.tensor([(act.target_pos_cache[0]-act.pos[0].item())/target_dist, 
                                           (act.target_pos_cache[1]-act.pos[1].item())/target_dist], device=device)
            actions_to_cast.append(act)
            
            act.node_phases = (torch.rand(16, device=device) * 2.0 - 1.0) * math.pi
            act.current_action = "[PHASE BURST]"
            act.cooldown = 0.0
        elif coherence > 0.95:
            # Собрали заряд, но враг ушел. Сброс без выстрела.
            act.node_phases = (torch.rand(16, device=device) * 2.0 - 1.0) * math.pi
            act.cooldown = 0.0
            act.current_action = "[ABORTED]"
        else:
            if act.current_action not in ["[SEEK]", "[KITE]"]:
                act.current_action = f"[SYNC {int(coherence*100)}%]"

    return actions_to_cast

def compute_adaptive_attack_params(actor, target_pos):
    w_cfg = WEAPON_CONFIGS.get(actor.weapon, {})
    dir_x, dir_y = actor.intent_dir[0].item(), actor.intent_dir[1].item()
    
    unit_budget = (actor.level / 20.0) * (0.5 + actor.quality / 100.0)
    tuned_vel = actor.learned_velocity * unit_budget
    tuned_radius = actor.learned_radius
    
    base_pwr = w_cfg.get("base_wave_power", 20.0)
    area_factor = (2 * tuned_radius + 1) ** 2
    tuned_power = base_pwr * (25.0 / area_factor) * unit_budget
    tuned_power = max(2.0, min(80.0, tuned_power))
    
    actor.last_tuned_vel = tuned_vel
    actor.last_tuned_radius = tuned_radius
    actor.last_tuned_power = tuned_power

    return {
        "dir": (dir_x, dir_y),
        "dist": 150.0,
        "velocity": tuned_vel,
        "radius": tuned_radius,
        "power": tuned_power,
        "spawn_offset": w_cfg.get("spawn_offset", 20.0)
    }

def predict_squad_matchup(team0_actors, team1_actors):
    def calc_squad_stats(actors):
        edps, ehps, ehp = 0.0, 0.0, 0.0
        for a in actors:
            if getattr(a, 'is_dead', False): continue
            w_cfg = WEAPON_CONFIGS.get(a.weapon, {"dps_weight": 1.0, "hps_weight": 0.0})
            c_cfg = CREATURE_CONFIGS.get(a.creature, {"hp_mult": 1.0, "power_mult": 1.0})
            lvl_scale = (1.0 + a.level * 0.1) * (0.5 + a.quality / 100.0)
            unit_dps = w_cfg["dps_weight"] * COMBAT_BALANCE_CONFIG["DAMAGE_SCALE_BASE"] * 100.0 * c_cfg["power_mult"] * lvl_scale
            unit_hps = w_cfg["hps_weight"] * COMBAT_BALANCE_CONFIG["BASE_HEAL_RATE"] * 100.0 * c_cfg["power_mult"] * lvl_scale
            unit_hp = getattr(a, 'integrity', 1.0) * 100.0 * c_cfg["hp_mult"]
            edps += unit_dps
            ehps += unit_hps
            ehp += unit_hp
        return edps, ehps, ehp

    edps0, ehps0, ehp0 = calc_squad_stats(team0_actors)
    edps1, ehps1, ehp1 = calc_squad_stats(team1_actors)
    net_dps0_to_1 = max(0.1, edps0 - ehps1 * 0.5)
    net_dps1_to_0 = max(0.1, edps1 - ehps0 * 0.5)
    ttk0_to_1 = ehp1 / net_dps0_to_1  
    ttk1_to_0 = ehp0 / net_dps1_to_0  
    match_limit = COMBAT_BALANCE_CONFIG["MATCH_DURATION_LIMIT"]

    if ttk0_to_1 > match_limit:
        win_prob_0 = max(0.0, 1.0 - (ttk0_to_1 - match_limit) / 30.0) * 0.15
    else:
        ttk_diff = ttk1_to_0 - ttk0_to_1
        scale = COMBAT_BALANCE_CONFIG["PREDICTION_SIGMOID_SCALE"]
        win_prob_0 = 1.0 / (1.0 + math.exp(-scale * ttk_diff))

    return {
        "team0_edps": edps0, "team0_ehps": ehps0, "team0_ehp": ehp0, "ttk_0_to_1": ttk0_to_1,
        "team1_edps": edps1, "team1_ehps": ehps1, "team1_ehp": ehp1, "ttk_1_to_0": ttk1_to_0,
        "win_probability_0": win_prob_0 * 100.0
    }
