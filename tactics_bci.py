# tactics_bci.py
import math
import torch
import torch.nn.functional as F
from config import PIN_X_BASE, PIN_Y_BASE, DEVICE, ARENA_WIDTH, HEIGHT, COMPUTE_RES, L_SUP, L_DEEP, B_HGAM, B_ALPHA, B_THETA
from tactics_math import FLAT_STENCIL_OFFSETS, STENCIL_GAUSS_WEIGHTS

IS_INNER_MASK = torch.tensor([
    False, False, True,  False, 
    False, True,  False, False, 
    False, False, True,  False, 
    False, True,  False, False
], dtype=torch.bool, device=DEVICE)

N_CH = 16
edge_i_base = torch.triu_indices(N_CH, N_CH, offset=1)[0].to(DEVICE)
edge_j_base = torch.triu_indices(N_CH, N_CH, offset=1)[1].to(DEVICE)

is_cross_pair = (IS_INNER_MASK[edge_i_base] != IS_INNER_MASK[edge_j_base])
is_outer_pair = (~IS_INNER_MASK[edge_i_base]) & (~IS_INNER_MASK[edge_j_base])

class BCIPhaseTopologyController:
    """
    Pure Phase-Topology BCI Controller for PyTorch GPU Wave Engine.
    100% Phase-based (Zero Amplitude dependence).
    Enforces Gated Execution Veto (Freeze on error or wall threat).
    """
    def __init__(self):
        self.base_theta_div = 0.001
        self.base_gamma_rot = 0.001
        self.state_label = "[NEURO-IDLE]"
        self.is_veto_active = False
        self.ghost_angle = 0.0
        self.ghost_magnitude = 0.0

    def evaluate_phase_topology(self, eeg_c0_spectrum, freqs, edge_i, edge_j):
        if eeg_c0_spectrum is None or freqs is None:
            return 0.0, 0.0, 0.0, 0.0, 0.0, False

        f_bins = freqs.shape[0]
        
        mask_beta  = (freqs >= 18.0) & (freqs <= 36.0)
        mask_theta = (freqs >= 4.0)  & (freqs <= 8.0)
        mask_gamma = (freqs >= 60.0) & (freqs <= 90.0)

        spec_edges = eeg_c0_spectrum[edge_i, edge_j, :]

        # 1. MOVEMENT INTENT VECTOR (18-36 Hz)
        beta_ciPLV = spec_edges[:, mask_beta].mean(dim=-1) if mask_beta.any() else torch.zeros(120, device=DEVICE)
        
        cx = torch.tensor(PIN_X_BASE, dtype=torch.float32, device=DEVICE)
        cy = torch.tensor(PIN_Y_BASE, dtype=torch.float32, device=DEVICE)
        
        dX_edges = cx[edge_i] - cx[edge_j]
        dY_edges = cy[edge_i] - cy[edge_j]
        dTQ_edges = (cx[edge_i] * cy[edge_j] - cy[edge_i] * cx[edge_j]) / 100.0

        raw_vx = torch.sum(beta_ciPLV * dX_edges).item() * (28.0 / 120.0 / 15.0)
        raw_vy = -torch.sum(beta_ciPLV * dY_edges).item() * (28.0 / 120.0 / 15.0)
        raw_tq = torch.sum(beta_ciPLV * dTQ_edges).item() * (28.0 / 120.0 / 2.0)

        self.ghost_angle = math.atan2(raw_vy, raw_vx)
        self.ghost_magnitude = math.hypot(raw_vx, raw_vy)

        # 2. THETA RADIAL DIVERGENCE (4-8 Hz)
        theta_ciPLV_cross = spec_edges[is_cross_pair][:, mask_theta].mean(dim=-1) if mask_theta.any() else torch.zeros(1, device=DEVICE)
        theta_div = torch.abs(theta_ciPLV_cross.mean()).item() if theta_ciPLV_cross.numel() > 0 else 0.0

        # 3. HIGH-GAMMA ROTOR (60-90 Hz)
        gamma_ciPLV_outer = spec_edges[is_outer_pair][:, mask_gamma].mean(dim=-1) if mask_gamma.any() else torch.zeros(1, device=DEVICE)
        outer_dTQ = dTQ_edges[is_outer_pair]
        gamma_rot = torch.abs(torch.sum(gamma_ciPLV_outer * outer_dTQ) / (is_outer_pair.sum() + 1e-5)).item()

        # 4. ADAPTIVE BASELINES
        self.base_theta_div = 0.98 * self.base_theta_div + 0.02 * theta_div
        self.base_gamma_rot = 0.99 * self.base_gamma_rot + 0.01 * gamma_rot

        # 5. GATED EXECUTION / BRAIN VETO LOGIC
        is_veto = theta_div > (self.base_theta_div * 1.8)
        is_update = gamma_rot > (self.base_gamma_rot * 1.8)

        self.is_veto_active = is_veto

        if is_veto:
            self.state_label = "[! BRAIN VETO !]"
            move_gain = 0.0  # ZERO UNWANTED DRIFT: Freeze motion in maze!
        elif is_update:
            self.state_label = "[* INTENT UPDATE *]"
            move_gain = 2.0  # Unlock / Sharp turn!
        else:
            self.state_label = "[NEURO-STEERING]"
            move_gain = 1.0

        return raw_vx * move_gain, raw_vy * move_gain, raw_tq * move_gain, theta_div, gamma_rot, is_veto


bci_controller = BCIPhaseTopologyController()


def apply_manual_override(arena, dt, eeg_c0_spectrum, eeg_freqs, ai_assist, emit_dx, emit_dy, phase_diff, coupling_pull):
    manual_attack = False

    vx_bci, vy_bci, tq_bci, theta_div, gamma_rot, is_veto = bci_controller.evaluate_phase_topology(
        eeg_c0_spectrum, eeg_freqs, arena.edge_i, arena.edge_j
    )

    arena.ghost_angle = bci_controller.ghost_angle
    arena.ghost_magnitude = bci_controller.ghost_magnitude
    arena.is_veto_active = is_veto

    # МНОГОТОЧЕЧНАЯ ПРОВЕРКА ЛУЧА НА СТЕНЫ (10px..40px)
    p_com = arena.node_pos[0].mean(dim=0)
    hits_wall = False
    for step_dist in [10.0, 20.0, 30.0, 40.0]:
        check_x = p_com[0].item() + math.cos(bci_controller.ghost_angle) * step_dist
        check_y = p_com[1].item() + math.sin(bci_controller.ghost_angle) * step_dist
        gx = int((check_x / ARENA_WIDTH) * COMPUTE_RES)
        gy = int((check_y / HEIGHT) * COMPUTE_RES)
        if 0 <= gx < COMPUTE_RES and 0 <= gy < COMPUTE_RES:
            if arena.static_walls[0, 0, gy, gx].item() > 0.2:
                hits_wall = True
                break

    if is_veto or hits_wall or bci_controller.ghost_magnitude < 0.05:
        emit_dx[0] = 0.0
        emit_dy[0] = 0.0
        coupling_pull[0] *= 0.0
        return False, emit_dx, emit_dy, 0.0, coupling_pull

    net_mag = math.hypot(vx_bci, vy_bci) + 1e-5
    if net_mag > 0.001:
        emit_dx[0] = vx_bci / net_mag
        emit_dy[0] = vy_bci / net_mag

    f_bins = eeg_c0_spectrum.shape[2]
    spec_edges_raw = eeg_c0_spectrum[arena.edge_i, arena.edge_j, :]
    edge_phase_torque = (spec_edges_raw * torch.sin(phase_diff[0]).unsqueeze(1)).sum(dim=-1) / math.sqrt(f_bins)
    
    eeg_pull_node = torch.zeros(16, device=DEVICE)
    eeg_pull_node.scatter_add_(0, arena.edge_i, edge_phase_torque)
    eeg_pull_node.scatter_add_(0, arena.edge_j, -edge_phase_torque)
    coupling_pull[0] += eeg_pull_node * 30.0

    local_pos = arena.node_pos[0] - p_com
    cross_cov = torch.sum(arena.IDEAL_SHAPE_CACHE[:, 1] * local_pos[:, 0] - arena.IDEAL_SHAPE_CACHE[:, 0] * local_pos[:, 1])
    dot_cov = torch.sum(arena.IDEAL_SHAPE_CACHE[:, 0] * local_pos[:, 0] + arena.IDEAL_SHAPE_CACHE[:, 1] * local_pos[:, 1]) + 1e-5
    player_angle = torch.atan2(cross_cov, dot_cov).item()

    manual_attack = (gamma_rot > bci_controller.base_gamma_rot * 1.5)

    return manual_attack, emit_dx, emit_dy, player_angle, coupling_pull


def inject_bci_jets(arena, dt, eeg_c0_spectrum, eeg_freqs, all_stencil_indices, all_body_stencil, STENCIL_GAUSS_WEIGHTS, normal_x, normal_y):
    if bci_controller.is_veto_active:
        return
        
    N = arena.N
    f_bins = eeg_c0_spectrum.shape[2]
    spec_edges_raw = eeg_c0_spectrum[arena.edge_i, arena.edge_j, :] 
    f_vals = eeg_freqs 
    
    band_idx = torch.zeros_like(f_vals, dtype=torch.long)
    band_idx = torch.where(f_vals >= 4.0,  torch.tensor(1, device=DEVICE), band_idx)
    band_idx = torch.where(f_vals >= 8.0,  torch.tensor(2, device=DEVICE), band_idx)
    band_idx = torch.where(f_vals >= 12.0, torch.tensor(3, device=DEVICE), band_idx)
    band_idx = torch.where(f_vals >= 18.0, torch.tensor(4, device=DEVICE), band_idx)
    band_idx = torch.where(f_vals >= 36.0, torch.tensor(5, device=DEVICE), band_idx)
    band_idx = torch.where(f_vals >= 50.0, torch.tensor(6, device=DEVICE), band_idx)
    band_idx = torch.where(f_vals >= 70.0, torch.tensor(7, device=DEVICE), band_idx)

    p_norm_x = normal_x[0] 
    p_norm_y = normal_y[0] 
    p_angles = torch.atan2(p_norm_y, p_norm_x) 

    p_stencil_idx = all_stencil_indices.view(N, 120, 25)[0] 

    spec_stencil_expanded = (spec_edges_raw.unsqueeze(1) * STENCIL_GAUSS_WEIGHTS.view(1, 25, 1)) / math.sqrt(f_bins) 
    flat_spec_stencil     = spec_stencil_expanded.reshape(120 * 25, f_bins) 
    
    flat_p_stencil_cells  = p_stencil_idx.reshape(-1) 
    flat_angles_cells     = p_angles.unsqueeze(1).expand(120, 25).reshape(-1) 

    for b_i in range(8):
        bin_mask = (band_idx == b_i)
        if not bin_mask.any(): continue
        
        l_i = 1 if b_i >= 5 else 0 
        vals_in_band = flat_spec_stencil[:, bin_mask].sum(dim=-1) 
        
        re_part = vals_in_band * torch.cos(flat_angles_cells) * 0.5 * dt
        im_part = vals_in_band * torch.sin(flat_angles_cells) * 0.5 * dt
        
        arena.psi[0, l_i, 0, b_i, 0].view(-1).scatter_add_(0, flat_p_stencil_cells, re_part)
        arena.psi[0, l_i, 1, b_i, 0].view(-1).scatter_add_(0, flat_p_stencil_cells, im_part)
