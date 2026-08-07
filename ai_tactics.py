# ai_tactics.py
import math
import torch
import torch.nn.functional as F
from config import (
    WEAPON_CONFIGS, COMBAT_BALANCE_CONFIG, CREATURE_CONFIGS,
    L_SUP, L_DEEP, B_HGAM, B_THETA, B_BETA, B_ALPHA, ARENA_WIDTH, HEIGHT, COMPUTE_RES, DEVICE,
    KINEMATICS_PHYSICS_CONFIG
)

from tactics_math import WEAPON_SIG, DX_STENCIL, DY_STENCIL, FLAT_STENCIL_OFFSETS, STENCIL_GAUSS_WEIGHTS, get_global_gradients
from tactics_bci import apply_manual_override, inject_bci_jets, bci_controller, BCI_FEATURES

def process_connectome_kinematics(arena, dt, eeg_c0_spectrum=None, eeg_freqs=None, ai_assist=False):
    N = arena.N
    valid_mask = ~arena.is_dead
    
    player_mask = torch.zeros(N, dtype=torch.bool, device=DEVICE)
    if N > 0:
        player_mask[0] = getattr(arena.actors[0], 'is_player', False)

    active_w_type = arena.w_type.clone()
    gx_g0, gy_g0, gx_g1, gy_g1, gx_t0, gy_t0, gx_t1, gy_t1 = get_global_gradients(arena.psi)

    com_flat = torch.nan_to_num(arena.node_pos.mean(dim=1), nan=400.0)
    dist_mat = torch.cdist(com_flat, com_flat)
    valid_pairs = valid_mask.unsqueeze(1) & valid_mask.unsqueeze(0)
    
    is_enemy_pair = (arena.team.unsqueeze(1) != arena.team.unsqueeze(0)) & valid_pairs
    is_ally_pair  = (arena.team.unsqueeze(1) == arena.team.unsqueeze(0)) & valid_pairs
    is_ally_pair.fill_diagonal_(False)

    search_enemy_dists = dist_mat.masked_fill(~is_enemy_pair, float('inf'))
    search_ally_dists  = dist_mat.masked_fill(~is_ally_pair, float('inf'))
    min_enemy_dists, enemy_target_idx = search_enemy_dists.min(dim=1)
    
    ally_hp_weight = arena.hp.unsqueeze(0).expand(N, -1) * 300.0
    search_ally_scores = search_ally_dists + ally_hp_weight
    min_ally_scores, ally_target_idx = search_ally_scores.min(dim=1)

    is_healer = (active_w_type == 4)
    target_idx = torch.where(is_healer, ally_target_idx, enemy_target_idx)
    target_com = com_flat[target_idx].clone()

    arena.target_pos_cache = target_com
    dir_to_target = F.normalize(target_com - com_flat + 1e-5, dim=1)
    min_dists = torch.norm(target_com - com_flat, dim=1)

    too_far = min_dists > arena.eng_range
    too_close = min_dists < arena.min_range
    is_melee = (active_w_type == 0) | (active_w_type == 3)
    is_skirmish = (active_w_type == 5)
    is_actively_streaming_mask = (arena.channel_timer > 0.0)

    far_weight = torch.tensor(2.5, device=DEVICE)
    close_weight = torch.where(is_melee, torch.tensor(0.5, device=DEVICE), torch.tensor(-3.0, device=DEVICE))
    sweet_weight = torch.where(is_melee, torch.tensor(1.5, device=DEVICE), torch.where(is_skirmish, torch.tensor(-0.8, device=DEVICE), torch.tensor(0.0, device=DEVICE))) 

    advance_weight = torch.where(too_far.unsqueeze(1), far_weight, torch.where(too_close.unsqueeze(1), close_weight.unsqueeze(1), sweet_weight.unsqueeze(1)))
    advance_weight = torch.where(is_actively_streaming_mask.unsqueeze(1) & (~is_melee).unsqueeze(1), torch.tensor(-0.3, device=DEVICE), advance_weight)

    pos_i = arena.node_pos[:, arena.edge_i, :] 
    pos_j = arena.node_pos[:, arena.edge_j, :] 
    mid_pos = (pos_i + pos_j) / 2.0            
    edge_vec = pos_j - pos_i
    edge_len = torch.norm(edge_vec, dim=2) + 1e-5
    normal_x = -edge_vec[:, :, 1] / edge_len
    normal_y =  edge_vec[:, :, 0] / edge_len
    
    mid_pos_flat = mid_pos.reshape(N * 120, 2)
    edge_uv = (mid_pos_flat / torch.tensor([ARENA_WIDTH, HEIGHT], device=DEVICE)) * 2.0 - 1.0
    edge_uv_4d = edge_uv.reshape(1, 1, N * 120, 2).clamp(-1.0, 1.0)
    is_t0 = (arena.team == 0).reshape(N, 1).expand(N, 120).reshape(N * 120)
    
    samp_gx = torch.where(is_t0, F.grid_sample(gx_g1, edge_uv_4d, align_corners=True).reshape(N*120), F.grid_sample(gx_g0, edge_uv_4d, align_corners=True).reshape(N*120)).reshape(N, 120)
    samp_gy = torch.where(is_t0, F.grid_sample(gy_g1, edge_uv_4d, align_corners=True).reshape(N*120), F.grid_sample(gy_g0, edge_uv_4d, align_corners=True).reshape(N*120)).reshape(N, 120)

    vis_dir_x = dir_to_target[:, 0:1].expand(N, 120)
    vis_dir_y = dir_to_target[:, 1:2].expand(N, 120)
    
    if player_mask.any() and not ai_assist:
        advance_weight[0] = 0.0

    edge_steer_x = vis_dir_x * advance_weight
    edge_steer_y = vis_dir_y * advance_weight
    
    non_healer_mask = (~is_healer).unsqueeze(1).float()
    if player_mask.any() and not ai_assist:
        non_healer_mask[0] = 0.0

    edge_steer_x -= samp_gx * 2.5 * non_healer_mask
    edge_steer_y -= samp_gy * 2.5 * non_healer_mask
    
    norm_x = (com_flat[:, 0:1] / ARENA_WIDTH) * 2.0 - 1.0
    norm_y = (com_flat[:, 1:2] / HEIGHT) * 2.0 - 1.0
    
    bot_wall_mask = torch.ones(N, 1, device=DEVICE)
    if player_mask.any() and not ai_assist:
        bot_wall_mask[0] = 0.0

    edge_steer_x += -(norm_x ** 3).expand(N, 120) * 5.0 * bot_wall_mask
    edge_steer_y += -(norm_y ** 3).expand(N, 120) * 5.0 * bot_wall_mask

    too_close_ally = search_ally_dists < 55.0
    if too_close_ally.any():
        overlap = F.relu(55.0 - search_ally_dists) * is_ally_pair.float()
        dirs_ally = (com_flat.unsqueeze(1) - com_flat.unsqueeze(0)) / (dist_mat.unsqueeze(2) + 1e-5)
        ally_push = (dirs_ally * overlap.unsqueeze(2)).sum(dim=1) * 1.8
        edge_steer_x += ally_push[:, 0:1].expand(N, 120)
        edge_steer_y += ally_push[:, 1:2].expand(N, 120)

    edge_drive_mag = torch.sqrt(edge_steer_x**2 + edge_steer_y**2) + 1e-5
    emit_dx = torch.nan_to_num(edge_steer_x / edge_drive_mag, nan=0.0).clone()
    emit_dy = torch.nan_to_num(edge_steer_y / edge_drive_mag, nan=0.0).clone()

    phase_i = arena.node_phases[:, arena.edge_i]
    phase_j = arena.node_phases[:, arena.edge_j]
    phase_diff = phase_j - phase_i
    
    edge_i_exp = arena.edge_i.unsqueeze(0).expand(N, 120)
    edge_j_exp = arena.edge_j.unsqueeze(0).expand(N, 120)

    coupling_pull = torch.zeros((N, 16), device=DEVICE)
    coupling_pull.scatter_add_(1, edge_i_exp, torch.sin(phase_diff) * edge_drive_mag)
    coupling_pull.scatter_add_(1, edge_j_exp, torch.sin(-phase_diff) * edge_drive_mag)

    manual_attack = False
    player_angle = 0.0
    omega_player = torch.tensor(0.0, device=DEVICE)
    if player_mask.any() and eeg_c0_spectrum is not None and eeg_freqs is not None:
        manual_attack, emit_dx, emit_dy, omega_player, player_angle, coupling_pull = apply_manual_override(
            arena, dt, eeg_c0_spectrum, eeg_freqs, ai_assist, emit_dx, emit_dy, phase_diff, coupling_pull
        )

    # Accumulate player avatar facing angle
    if player_mask.any() and not ai_assist and abs(omega_player.item()) > 0.001:
        arena.actors[0].angle += omega_player.item() * dt

    p_rot_angle = arena.actors[0].angle if player_mask.any() else 0.0

    # === FEATURE [F] DRY KINEMATICS OVERRIDE ===
    if BCI_FEATURES.get("dry_mode", False):
        arena.u.fill_(0.0)
        arena.v.fill_(0.0)

        if player_mask.any() and not ai_assist:
            c_speed = CREATURE_CONFIGS.get(arena.actors[0].creature, {}).get("speed_mult", 1.0) * KINEMATICS_PHYSICS_CONFIG.get("DRY_MODE_SPEED", 220.0)
            
            com = arena.node_pos[0].mean(dim=0, keepdim=True)
            
            # Direct Angular Rotation around Center of Mass
            cos_a = math.cos(p_rot_angle)
            sin_a = math.sin(p_rot_angle)
            rot_x = arena.IDEAL_SHAPE_CACHE[:, 0] * cos_a - arena.IDEAL_SHAPE_CACHE[:, 1] * sin_a
            rot_y = arena.IDEAL_SHAPE_CACHE[:, 0] * sin_a + arena.IDEAL_SHAPE_CACHE[:, 1] * cos_a
            rot_nodes = torch.stack([rot_x, rot_y], dim=-1)

            # Intended Linear Translation
            shift_x = emit_dx[0, 0] * c_speed * dt
            shift_y = emit_dy[0, 0] * c_speed * dt

            # 2-Axis Rigid Grid Wall Sliding Collision Check
            test_com_x = com + torch.stack([shift_x, torch.tensor(0.0, device=DEVICE)], dim=-1)
            test_pos_x = test_com_x + rot_nodes
            gx_x = ((test_pos_x[..., 0] / ARENA_WIDTH) * COMPUTE_RES).long().clamp(0, COMPUTE_RES - 1)
            gy_x = ((test_pos_x[..., 1] / HEIGHT) * COMPUTE_RES).long().clamp(0, COMPUTE_RES - 1)
            if (arena.static_walls[0, 0, gy_x, gx_x] > 0.3).any():
                shift_x = torch.tensor(0.0, device=DEVICE)

            test_com_y = com + torch.stack([torch.tensor(0.0, device=DEVICE), shift_y], dim=-1)
            test_pos_y = test_com_y + rot_nodes
            gx_y = ((test_pos_y[..., 0] / ARENA_WIDTH) * COMPUTE_RES).long().clamp(0, COMPUTE_RES - 1)
            gy_y = ((test_pos_y[..., 1] / HEIGHT) * COMPUTE_RES).long().clamp(0, COMPUTE_RES - 1)
            if (arena.static_walls[0, 0, gy_y, gx_y] > 0.3).any():
                shift_y = torch.tensor(0.0, device=DEVICE)

            new_com = com + torch.stack([shift_x, shift_y], dim=-1)
            arena.node_pos[0] = new_com + rot_nodes
    else:
        # Wet Mode: Rotate player softbody node template around center of mass
        if player_mask.any() and not ai_assist:
            com = arena.node_pos[0].mean(dim=0, keepdim=True)
            cos_a = math.cos(p_rot_angle)
            sin_a = math.sin(p_rot_angle)
            rot_x = arena.IDEAL_SHAPE_CACHE[:, 0] * cos_a - arena.IDEAL_SHAPE_CACHE[:, 1] * sin_a
            rot_y = arena.IDEAL_SHAPE_CACHE[:, 0] * sin_a + arena.IDEAL_SHAPE_CACHE[:, 1] * cos_a
            arena.node_pos[0] = com + torch.stack([rot_x, rot_y], dim=-1)

    local_pos_p = arena.node_pos[0] - com_flat[0].unsqueeze(0)
    cross_cov_p = torch.sum(arena.IDEAL_SHAPE_CACHE[:, 0] * local_pos_p[:, 1] - arena.IDEAL_SHAPE_CACHE[:, 1] * local_pos_p[:, 0])
    dot_cov_p   = torch.sum(arena.IDEAL_SHAPE_CACHE[:, 0] * local_pos_p[:, 0] + arena.IDEAL_SHAPE_CACHE[:, 1] * local_pos_p[:, 1]) + 1e-5
    auto_spin_angle = torch.atan2(cross_cov_p, dot_cov_p).item()

    if BCI_FEATURES[1]:
        c_a, s_a = math.cos(auto_spin_angle), math.sin(auto_spin_angle)
        rot_x = arena.IDEAL_SHAPE_CACHE[:, 0] * c_a - arena.IDEAL_SHAPE_CACHE[:, 1] * s_a
        rot_y = arena.IDEAL_SHAPE_CACHE[:, 0] * s_a + arena.IDEAL_SHAPE_CACHE[:, 1] * c_a
        assigned_ideal_shape = torch.stack([rot_x, rot_y], dim=1)
        
        diff_vec_120 = assigned_ideal_shape[arena.edge_i] - assigned_ideal_shape[arena.edge_j]
    else:
        diff_vec_120 = arena.IDEAL_SHAPE_CACHE[arena.edge_i] - arena.IDEAL_SHAPE_CACHE[arena.edge_j]

    if player_mask.any() and hasattr(bci_controller, 'edge_ciPLV_120'):
        c_120 = bci_controller.edge_ciPLV_120.clamp(-1.0, 1.0)
        base_len_120 = torch.norm(diff_vec_120, dim=-1) 
        arena.rest_len[0] = base_len_120 * (1.0 - 0.35 * c_120)

    idx_next = (torch.arange(16, device=DEVICE) + 1) % 16
    idx_prev = (torch.arange(16, device=DEVICE) - 1) % 16
    internal_ring_sync = torch.sin(arena.node_phases[:, idx_next] - arena.node_phases) + \
                         torch.sin(arena.node_phases[:, idx_prev] - arena.node_phases)
    coupling_pull += 15.0 * internal_ring_sync

    arena.node_phases += (20.0 * coupling_pull * dt) + (10.0 * dt)
    arena.node_phases = (arena.node_phases + math.pi) % (2 * math.pi) - math.pi

    edge_sync = torch.cos(arena.node_phases[:, arena.edge_j] - arena.node_phases[:, arena.edge_i])

    # === 120-EDGE UN-COLLAPSED LOCAL KINEMATIC DISPLACEMENT (FLUID MODE) ===
    node_impulse_gain = KINEMATICS_PHYSICS_CONFIG.get("NODE_IMPULSE_GAIN", 0.0)
    if valid_mask.any() and node_impulse_gain > 0.0 and not BCI_FEATURES.get("dry_mode", False):
        c_speeds = torch.tensor([
            CREATURE_CONFIGS.get(a.creature, {}).get("speed_mult", 1.0) * KINEMATICS_PHYSICS_CONFIG.get("BASE_SWIM_SPEED", 180.0) 
            for a in arena.actors
        ], device=DEVICE).unsqueeze(1)
        
        sword_mask = (active_w_type == 0).unsqueeze(1)
        speed_boost = torch.where(sword_mask, torch.tensor(1.35, device=DEVICE), torch.tensor(1.0, device=DEVICE))
        
        node_move_x = torch.zeros((N, 16), device=DEVICE)
        node_move_y = torch.zeros((N, 16), device=DEVICE)
        
        edge_impulse_x = emit_dx * c_speeds * speed_boost * dt * node_impulse_gain
        edge_impulse_y = emit_dy * c_speeds * speed_boost * dt * node_impulse_gain
        
        node_move_x.scatter_add_(1, edge_i_exp, edge_impulse_x)
        node_move_x.scatter_add_(1, edge_j_exp, edge_impulse_x)
        node_move_y.scatter_add_(1, edge_i_exp, edge_impulse_y)
        node_move_y.scatter_add_(1, edge_j_exp, edge_impulse_y)
        
        node_move_x /= 30.0
        node_move_y /= 30.0
        
        arena.node_pos += torch.stack([node_move_x, node_move_y], dim=-1)

    edge_pulse = (torch.sin(phase_i + phase_j) + 1.0) / 2.0 
    active_edge_thrust = edge_sync * edge_pulse * valid_mask.unsqueeze(1).float()
    
    if player_mask.any() and not ai_assist and (emit_dx[0] == 0.0).all():
        active_edge_thrust[0] = 0.0

    edge_jet_x = emit_dx * active_edge_thrust * KINEMATICS_PHYSICS_CONFIG.get("EDGE_JET_THRUST", 65.0) * dt
    edge_jet_y = emit_dy * active_edge_thrust * KINEMATICS_PHYSICS_CONFIG.get("EDGE_JET_THRUST", 65.0) * dt
    
    node_thrust_x = torch.zeros((N, 16), device=DEVICE)
    node_thrust_y = torch.zeros((N, 16), device=DEVICE)
    node_thrust_x.scatter_add_(1, edge_i_exp, edge_jet_x)
    node_thrust_y.scatter_add_(1, edge_i_exp, edge_jet_y)

    node_gx_a = ((arena.node_pos[..., 0] / ARENA_WIDTH) * COMPUTE_RES).long().clamp(1, COMPUTE_RES-2)
    node_gy_a = ((arena.node_pos[..., 1] / HEIGHT) * COMPUTE_RES).long().clamp(1, COMPUTE_RES-2)
    flat_node_idx_a = node_gy_a * COMPUTE_RES + node_gx_a

    arena.u.view(-1).scatter_add_(0, flat_node_idx_a.view(-1), node_thrust_x.reshape(-1))
    arena.v.view(-1).scatter_add_(0, flat_node_idx_a.view(-1), node_thrust_y.reshape(-1))

    # === WAVE STAMINA & BETA REBOUND ===
    Amp = torch.sqrt(arena.psi[0, :, 0]**2 + arena.psi[0, :, 1]**2 + 1e-8)
    beta_field = Amp[L_DEEP, B_BETA].sum(dim=0).view(-1)
    gamma_field = Amp[L_SUP, B_HGAM].sum(dim=0).view(-1)
    
    actor_beta = beta_field[flat_node_idx_a].mean(dim=1)
    actor_gamma = gamma_field[flat_node_idx_a].mean(dim=1)
    
    can_start_cast = (actor_gamma + 0.3 > actor_beta * 0.5) & (arena.channel_timer <= 0.0) & valid_mask
    in_engage_range = ~too_far
    
    start_cast_mask = in_engage_range & can_start_cast
    arena.channel_timer = torch.where(start_cast_mask, arena.active_window, arena.channel_timer)

    is_starting_cast_exp = start_cast_mask.unsqueeze(1).expand(N, 16)
    if is_starting_cast_exp.any():
        active_nodes_flat = flat_node_idx_a[is_starting_cast_exp]
        active_teams = arena.team.unsqueeze(1).expand(N, 16)[is_starting_cast_exp]
        
        mask_t0 = (active_teams == 0)
        if mask_t0.any():
            arena.psi[0, L_DEEP, 0, B_BETA, 0].view(-1).scatter_add_(0, active_nodes_flat[mask_t0], torch.full((mask_t0.sum().item(),), 10.0, device=DEVICE))
        
        mask_t1 = (active_teams == 1)
        if mask_t1.any():
            arena.psi[0, L_DEEP, 0, B_BETA, 1].view(-1).scatter_add_(0, active_nodes_flat[mask_t1], torch.full((mask_t1.sum().item(),), 10.0, device=DEVICE))

    is_pulse_frame = start_cast_mask.unsqueeze(1) & valid_mask.unsqueeze(1)
    is_actively_streaming = (arena.channel_timer > 0.0).unsqueeze(1) & valid_mask.unsqueeze(1)
    
    emit_dir_x = dir_to_target[:, 0:1].expand(N, 120).clone()
    emit_dir_y = dir_to_target[:, 1:2].expand(N, 120).clone()
    
    if player_mask.any() and not ai_assist:
        emit_dir_x[0] = emit_dx[0]
        emit_dir_y[0] = emit_dy[0]

    tightness = torch.tensor([0.30, 0.93, 0.75, 0.40, 0.40, 0.85], device=DEVICE)[active_w_type].unsqueeze(1)
    front_alignment = (normal_x * emit_dir_x + normal_y * emit_dir_y)
    
    is_channeled_type = (active_w_type == 2) | (active_w_type == 3) | (active_w_type == 4)
    active_emission_mask = torch.where(is_channeled_type.unsqueeze(1), is_actively_streaming, is_pulse_frame)
    
    nozzle_mask = (front_alignment > tightness) & active_emission_mask

    no_nozzle = (nozzle_mask.sum(dim=1) == 0) & active_emission_mask.squeeze(1)
    if no_nozzle.any():
        max_align_idx = front_alignment.argmax(dim=1)
        for i in torch.where(no_nozzle)[0]:
            nozzle_mask[i, max_align_idx[i]] = True

    nozzle_counts = nozzle_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    power_concentration = torch.clamp(120.0 / nozzle_counts, max=12.0) * nozzle_mask.float()

    sigs = WEAPON_SIG[active_w_type]
    actual_velocity = arena.learned_velocity.unsqueeze(1)
    
    pulse_velocity_mult = torch.where(is_channeled_type.unsqueeze(1), torch.tensor(1.0, device=DEVICE), torch.tensor(12.0, device=DEVICE))
    stream_speed = actual_velocity * power_concentration * dt * 0.85 * pulse_velocity_mult
    w_dodge = sigs[:, 5].unsqueeze(1) * nozzle_mask.float() 

    is_shuriken = (active_w_type == 5)
    fan_angles = [-0.38, 0.0, 0.38]
    
    for f_idx, fan_angle in enumerate(fan_angles):
        cos_f, sin_f = math.cos(fan_angle), math.sin(fan_angle)
        
        fan_dir_x = torch.where(is_shuriken.unsqueeze(1), emit_dir_x * cos_f - emit_dir_y * sin_f, emit_dir_x)
        fan_dir_y = torch.where(is_shuriken.unsqueeze(1), emit_dir_x * sin_f + emit_dir_y * cos_f, emit_dir_y)
        
        fan_speed = torch.where(is_shuriken.unsqueeze(1), stream_speed * 0.60, stream_speed)
        
        weap_jet_x = fan_dir_x * fan_speed
        weap_jet_y = fan_dir_y * fan_speed

        stream_mid_pos = mid_pos.clone()
        stream_mid_pos[..., 0] += fan_dir_x * 45.0
        stream_mid_pos[..., 1] += fan_dir_y * 45.0

        mid_gx = ((stream_mid_pos[..., 0] / ARENA_WIDTH) * COMPUTE_RES).long().clamp(2, COMPUTE_RES-3)
        mid_gy = ((stream_mid_pos[..., 1] / HEIGHT) * COMPUTE_RES).long().clamp(2, COMPUTE_RES-3)
        
        all_stencil_indices = ((mid_gy * COMPUTE_RES + mid_gx).unsqueeze(2) + FLAT_STENCIL_OFFSETS.view(1, 1, 25)).reshape(-1).clamp(0, COMPUTE_RES * COMPUTE_RES - 1)
        w_s_tensor = STENCIL_GAUSS_WEIGHTS.view(1, 1, 25).expand(N, 120, 25)

        phase_slope = 0.85 * (fan_dir_x.unsqueeze(2) * DX_STENCIL.view(1, 1, 25) + fan_dir_y.unsqueeze(2) * DY_STENCIL.view(1, 1, 25))
        local_phase = torch.atan2(fan_dir_y, fan_dir_x).unsqueeze(2) + phase_slope

        arena.u.view(-1).scatter_add_(0, all_stencil_indices, (weap_jet_x.unsqueeze(2) * w_s_tensor).reshape(-1))
        arena.v.view(-1).scatter_add_(0, all_stencil_indices, (weap_jet_y.unsqueeze(2) * w_s_tensor).reshape(-1))

        pwr_flat = (arena.power / 120.0).unsqueeze(1).expand(N, 120)
        pulse_pwr_mult = torch.where(is_channeled_type.unsqueeze(1).unsqueeze(2), torch.tensor(8.0, device=DEVICE), torch.tensor(32.0, device=DEVICE))
        
        for t_id in [0, 1]:
            team_mask = (arena.team == t_id).unsqueeze(1).unsqueeze(2).expand(N, 120, 25).float()
            
            gam_amp = (torch.sqrt(weap_jet_x**2 + weap_jet_y**2).unsqueeze(2) * sigs[:, 2].unsqueeze(1).unsqueeze(2) * power_concentration.unsqueeze(2) * team_mask * pwr_flat.unsqueeze(2)) * pulse_pwr_mult * w_s_tensor
            arena.psi[0, L_SUP, 0, B_HGAM, t_id].view(-1).scatter_add_(0, all_stencil_indices, (gam_amp * torch.cos(local_phase)).reshape(-1))
            arena.psi[0, L_SUP, 1, B_HGAM, t_id].view(-1).scatter_add_(0, all_stencil_indices, (gam_amp * torch.sin(local_phase)).reshape(-1))

            theta_amp = (torch.sqrt(weap_jet_x**2 + weap_jet_y**2).unsqueeze(2) * sigs[:, 6].unsqueeze(1).unsqueeze(2) * power_concentration.unsqueeze(2) * team_mask * pwr_flat.unsqueeze(2)) * pulse_pwr_mult * w_s_tensor
            arena.psi[0, L_SUP, 0, B_THETA, t_id].view(-1).scatter_add_(0, all_stencil_indices, (theta_amp * torch.cos(local_phase)).reshape(-1))
            arena.psi[0, L_SUP, 1, B_THETA, t_id].view(-1).scatter_add_(0, all_stencil_indices, (theta_amp * torch.sin(local_phase)).reshape(-1))

            alp_p = (sigs[:, 3].unsqueeze(1).unsqueeze(2) * power_concentration.unsqueeze(2) * team_mask * pwr_flat.unsqueeze(2) * dt * w_s_tensor).reshape(-1)
            arena.psi[0, L_DEEP, 0, B_ALPHA, t_id].view(-1).scatter_add_(0, all_stencil_indices, alp_p)

        if not is_shuriken.any():
            break

    body_gx = ((mid_pos[..., 0] / ARENA_WIDTH) * COMPUTE_RES).long().clamp(2, COMPUTE_RES-3)
    body_gy = ((mid_pos[..., 1] / HEIGHT) * COMPUTE_RES).long().clamp(2, COMPUTE_RES-3)
    all_body_stencil = ((body_gy * COMPUTE_RES + body_gx).unsqueeze(2) + FLAT_STENCIL_OFFSETS.view(1, 1, 25)).reshape(-1).clamp(0, COMPUTE_RES * COMPUTE_RES - 1)

    recoil_jet_x = emit_dir_x * w_dodge * dt * 4.0
    recoil_jet_y = emit_dir_y * w_dodge * dt * 4.0
    arena.u.view(-1).scatter_add_(0, all_body_stencil, (recoil_jet_x.unsqueeze(2) * w_s_tensor).reshape(-1))
    arena.v.view(-1).scatter_add_(0, all_body_stencil, (recoil_jet_y.unsqueeze(2) * w_s_tensor).reshape(-1))

    if player_mask.any() and eeg_c0_spectrum is not None and eeg_freqs is not None:
        inject_bci_jets(arena, dt, eeg_c0_spectrum, eeg_freqs, all_stencil_indices, all_body_stencil, STENCIL_GAUSS_WEIGHTS, normal_x, normal_y)

    for i in range(N):
        if arena.is_dead[i]: arena.action_states[i] = "[DEAD]"
        elif is_actively_streaming[i].any().item(): arena.action_states[i] = "[CASTING]"
        elif edge_sync[i].mean() > 0.6: arena.action_states[i] = "[SYNCING]"
        elif edge_drive_mag[i].mean() > 0.4: arena.action_states[i] = "[SWIMMING]"
        else: arena.action_states[i] = "[IDLE]"

    return edge_sync
