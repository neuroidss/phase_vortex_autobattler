# tactics_bci.py
import math
import torch
import torch.nn.functional as F
from config import PIN_X_BASE, PIN_Y_BASE, DEVICE, ARENA_WIDTH, HEIGHT, COMPUTE_RES, L_SUP, L_DEEP, B_HGAM, B_ALPHA, B_THETA, B_BETA, B_DELTA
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

CONTROL_ORIENTATION_MODE = 0

def toggle_control_orientation_mode():
    """ Toggles camera orientation between Screen-Relative 2D and Heading-Locked Mode """
    global CONTROL_ORIENTATION_MODE
    CONTROL_ORIENTATION_MODE = 1 - CONTROL_ORIENTATION_MODE
    lbl = "SCREEN-RELATIVE 2D (Static Labyrinth)" if CONTROL_ORIENTATION_MODE == 0 else "HEADING-LOCKED (Camera Follows Slime)"
    print(f"[CONTROL MODE] Switched to: {lbl}")
    return CONTROL_ORIENTATION_MODE

BCI_MODE_NAMES = {
    0: "LVL 0: RAW DIRECT DRIVE (No Correction)",
    1: "LVL 1: AUTO-ASSIGNED VORTEX TEMPLATE (Spin-Decoupled Drive)",
    2: "LVL 2: THETA ERN RADIAL FREEZE (Binary Error Veto)",
    3: "LVL 3: NULL-SPACE ORTHOGONAL PROJECTION (Subspace Gating)",
    4: "LVL 4: PHASE VISCOSITY DAMPING (Non-Linear Hydro Syrup)",
    5: "LVL 5: SHANNON PHASE ENTROPY GATING (Info Uncertainty)",
    6: "LVL 6: KURAMOTO DESYNCHRONIZATION (Softbody Phase Collapse)",
    7: "LVL 7: REWP ADAPTIVE K_AUTO FLOW (Dynamic Gain Flow)",
    8: "LVL 8: 120-DoF UN-COLLAPSED CONNECTOME (Independent Edges)",
    9: "LVL 9: THETA-GAMMA PAC PHASE-SORTED MANIFOLD DRIVE"
}

CURRENT_BCI_MODE = 9 

def set_bci_mode(mode_idx):
    global CURRENT_BCI_MODE
    CURRENT_BCI_MODE = max(0, min(9, mode_idx))
    print(f"[BCI-MODE] Switched to Mode {CURRENT_BCI_MODE}: {BCI_MODE_NAMES[CURRENT_BCI_MODE]}")

def cycle_bci_mode():
    global CURRENT_BCI_MODE
    set_bci_mode((CURRENT_BCI_MODE + 1) % 10)


class BCIPhaseTopologyController:
    """
    Advanced Phase-Topology Controller supporting Lisman-Idiart Theta-Gamma Phase Sorting
    and Auto-Assigned Procrustes Template Realignment for spin-decoupled navigation.
    """
    def __init__(self):
        self.base_theta_div = 0.001
        self.base_gamma_rot = 0.001
        self.base_alpha_res = 0.001
        self.base_smr_power = 0.001
        self.state_label = "[THETA-GAMMA PAC PHASE-SORTED MANIFOLD]"
        self.is_veto_active = False
        self.ghost_angle = -math.pi / 2.0
        self.ghost_magnitude = 1.0
        self.k_auto = 0.0
        
        self.last_dir_x = 0.0
        self.last_dir_y = -1.0
        
        self.inner_color = (255, 200, 0)
        self.outer_color = (180, 180, 180)
        
        self.pac_ratio = 0.0
        self.smr_ratio = 0.0
        self.phase_entropy = 0.0
        self.fluid_viscosity = 1.0
        self.template_auto_angle = 0.0
        
        self.edge_ciPLV_120 = torch.zeros(120, device=DEVICE)
        self.node_forces_16_x = torch.zeros(16, device=DEVICE)
        self.node_forces_16_y = torch.zeros(16, device=DEVICE)

    def evaluate_phase_topology(self, eeg_c0_spectrum, freqs, edge_i, edge_j):
        if eeg_c0_spectrum is None or freqs is None:
            return torch.zeros(120, device=DEVICE), torch.zeros(120, device=DEVICE), 0.0, 0.0, False

        mask_delta = (freqs >= 1.0)  & (freqs <= 4.0)
        mask_theta = (freqs >= 4.0)  & (freqs <= 8.0)
        mask_alpha = (freqs >= 8.0)  & (freqs <= 12.0)
        mask_smr   = (freqs >= 12.0) & (freqs <= 18.0)
        mask_beta  = (freqs >= 18.0) & (freqs <= 36.0)
        mask_hgam  = (freqs >= 60.0) & (freqs <= 90.0)

        spec_edges = eeg_c0_spectrum[edge_i, edge_j, :]

        cx = torch.tensor(PIN_X_BASE, dtype=torch.float32, device=DEVICE)
        cy = torch.tensor(PIN_Y_BASE, dtype=torch.float32, device=DEVICE)
        dX_edges = cx[edge_i] - cx[edge_j]
        dY_edges = cy[edge_i] - cy[edge_j]
        dTQ_edges = (cx[edge_i] * cy[edge_j] - cy[edge_i] * cx[edge_j]) / 100.0

        # === 1. THETA-GAMMA PAC PHASE-ANGLE SORTING ===
        theta_re = spec_edges[:, mask_theta].mean(dim=-1) if mask_theta.any() else torch.zeros(120, device=DEVICE)
        theta_im = spec_edges[:, mask_alpha].mean(dim=-1) if mask_alpha.any() else torch.zeros(120, device=DEVICE)
        theta_phase = torch.atan2(theta_im, theta_re + 1e-8)

        future_gate = torch.clamp(torch.cos(theta_phase), min=0.0)
        past_gate   = torch.clamp(-torch.cos(theta_phase), min=0.0)

        beta_ciPLV_120 = spec_edges[:, mask_beta].mean(dim=-1) if mask_beta.any() else torch.zeros(120, device=DEVICE)
        
        future_ciplv = beta_ciPLV_120 * (1.0 + 0.5 * future_gate)
        past_ciplv   = beta_ciPLV_120 * (0.5 * past_gate)
        
        effective_ciplv_120 = future_ciplv - past_ciplv
        self.edge_ciPLV_120 = effective_ciplv_120

        scale_firmware = 28.0 / 120.0
        edge_vx_120 = effective_ciplv_120 * dX_edges * scale_firmware
        edge_vy_120 = -effective_ciplv_120 * dY_edges * scale_firmware

        self.node_forces_16_x = torch.zeros(16, device=DEVICE)
        self.node_forces_16_y = torch.zeros(16, device=DEVICE)
        self.node_forces_16_x.scatter_add_(0, edge_i, edge_vx_120)
        self.node_forces_16_x.scatter_add_(0, edge_j, -edge_vx_120)
        self.node_forces_16_y.scatter_add_(0, edge_i, edge_vy_120)
        self.node_forces_16_y.scatter_add_(0, edge_j, -edge_vy_120)

        tvx = torch.sum(edge_vx_120).item()
        tvy = torch.sum(edge_vy_120).item()
        self.ghost_magnitude = math.hypot(tvx, tvy)

        abs_iplv = torch.abs(effective_ciplv_120) + 1e-8
        prob_edges = abs_iplv / torch.sum(abs_iplv)
        raw_entropy = -torch.sum(prob_edges * torch.log(prob_edges)).item()
        max_entropy = math.log(120.0)
        self.phase_entropy = max(0.0, min(1.0, raw_entropy / max_entropy))

        theta_ciPLV_cross = spec_edges[is_cross_pair][:, mask_theta].mean(dim=-1) if mask_theta.any() else torch.zeros(1, device=DEVICE)
        theta_div = torch.abs(theta_ciPLV_cross.mean()).item() if theta_ciPLV_cross.numel() > 0 else 0.0

        alpha_ciPLV_cross = spec_edges[is_cross_pair][:, mask_alpha].mean(dim=-1) if mask_alpha.any() else torch.zeros(1, device=DEVICE)
        alpha_res = torch.abs(alpha_ciPLV_cross.mean()).item() if alpha_ciPLV_cross.numel() > 0 else 0.0

        smr_ciPLV = spec_edges[:, mask_smr].mean(dim=-1) if mask_smr.any() else torch.zeros(1, device=DEVICE)
        smr_power = torch.abs(smr_ciPLV.mean()).item() if smr_ciPLV.numel() > 0 else 0.0

        gamma_ciPLV_outer = spec_edges[is_outer_pair][:, mask_hgam].mean(dim=-1) if mask_hgam.any() else torch.zeros(1, device=DEVICE)
        outer_dTQ = dTQ_edges[is_outer_pair]
        gamma_rot = torch.abs(torch.sum(gamma_ciPLV_outer * outer_dTQ) / (is_outer_pair.sum() + 1e-5)).item()

        self.base_theta_div = 0.98 * self.base_theta_div + 0.02 * theta_div
        self.base_gamma_rot = 0.99 * self.base_gamma_rot + 0.01 * gamma_rot
        self.base_alpha_res = 0.98 * self.base_alpha_res + 0.02 * alpha_res
        self.base_smr_power = 0.98 * self.base_smr_power + 0.02 * smr_power

        self.pac_ratio = (gamma_rot / (theta_div + 1e-5))
        self.smr_ratio = (smr_power / (self.base_smr_power + 1e-5))

        error_ratio = max(0.0, (theta_div / (self.base_theta_div + 1e-5)) - 1.0)
        self.fluid_viscosity = 1.0 + 4.0 * error_ratio

        is_veto = theta_div > (self.base_theta_div * 1.8)
        self.is_veto_active = is_veto
        has_confirmation = alpha_res > (self.base_alpha_res * 1.5)

        if is_veto:
            self.k_auto = min(0.95, self.k_auto + 0.05)
            self.inner_color = (255, 30, 50)   
            self.outer_color = (80, 40, 40)    
        elif has_confirmation:
            self.k_auto = max(0.0, self.k_auto - 0.02)
            self.inner_color = (0, 255, 255)   
            self.outer_color = (50, 255, 100)  
        elif smr_power > (self.base_smr_power * 1.4):
            self.inner_color = (255, 215, 0)   
            self.outer_color = (150, 200, 255) 
        else:
            self.inner_color = (200, 160, 0)   
            self.outer_color = (160, 160, 160) 

        return edge_vx_120, edge_vy_120, theta_div, gamma_rot, is_veto


bci_controller = BCIPhaseTopologyController()


def apply_manual_override(arena, dt, eeg_c0_spectrum, eeg_freqs, ai_assist, emit_dx, emit_dy, phase_diff, coupling_pull):
    manual_attack = False

    edge_vx_120, edge_vy_120, theta_div, gamma_rot, is_veto = bci_controller.evaluate_phase_topology(
        eeg_c0_spectrum, eeg_freqs, arena.edge_i, arena.edge_j
    )

    p_angle = arena.actors[0].angle if hasattr(arena, 'actors') and len(arena.actors) > 0 else 0.0

    world_x = -edge_vx_120 * 2.5
    world_y = edge_vy_120 * 2.5

    should_freeze = False

    if CURRENT_BCI_MODE == 0:
        should_freeze = False
        arena.is_veto_active = False
        bci_controller.state_label = "[LVL 0: RAW DIRECT DRIVE]"

    elif CURRENT_BCI_MODE == 1:
        should_freeze = False   
        arena.is_veto_active = False
        bci_controller.state_label = "[LVL 1: AUTO-ASSIGNED VORTEX TEMPLATE]"

    elif CURRENT_BCI_MODE == 2:
        should_freeze = is_veto
        arena.is_veto_active = is_veto
        bci_controller.state_label = "[LVL 2: THETA ERN FREEZE]" if is_veto else "[LVL 2: ADVANCING]"

    elif CURRENT_BCI_MODE == 3:
        arena.is_veto_active = is_veto
        if is_veto:
            err_nx = math.cos(bci_controller.ghost_angle)
            err_ny = math.sin(bci_controller.ghost_angle)
            dot_prod = world_x * err_nx + world_y * err_ny
            world_x -= dot_prod * err_nx
            world_y -= dot_prod * err_ny
            bci_controller.state_label = "[LVL 3: NULL-SPACE ORTHOGONAL PROJECTION]"
        else:
            bci_controller.state_label = "[LVL 3: NULL-SPACE FLOW]"

    elif CURRENT_BCI_MODE == 4:
        arena.is_veto_active = is_veto
        visc = bci_controller.fluid_viscosity
        world_x /= visc
        world_y /= visc
        bci_controller.state_label = f"[LVL 4: PHASE VISCOSITY (x{visc:.1f})]"

    elif CURRENT_BCI_MODE == 5:
        entropy = bci_controller.phase_entropy
        is_uncertain = entropy > 0.82
        should_freeze = is_uncertain
        arena.is_veto_active = is_uncertain
        bci_controller.state_label = f"[LVL 5: PHASE ENTROPY GATING (H={entropy:.2f})]"

    elif CURRENT_BCI_MODE == 6:
        arena.is_veto_active = is_veto
        if is_veto:
            arena.node_phases[0] += (torch.rand(16, device=DEVICE) - 0.5) * math.pi
            bci_controller.state_label = "[LVL 6: KURAMOTO DESYNCHRONIZATION]"
        else:
            bci_controller.state_label = "[LVL 6: KURAMOTO COHERENCE]"

    elif CURRENT_BCI_MODE == 7:
        arena.is_veto_active = is_veto
        k_auto = bci_controller.k_auto
        if is_veto:
            world_x = (1.0 - k_auto) * world_x - k_auto * world_x
            world_y = (1.0 - k_auto) * world_y - k_auto * world_y
            bci_controller.state_label = f"[LVL 7: REWP FLOW (K_auto={k_auto:.2f})]"
        else:
            bci_controller.state_label = f"[LVL 7: FLOW DRIVE (K_auto={k_auto:.2f})]"

    elif CURRENT_BCI_MODE == 8:
        should_freeze = is_veto
        arena.is_veto_active = should_freeze
        bci_controller.state_label = "[LVL 8: 120-DoF UN-COLLAPSED CONNECTOME]"

    elif CURRENT_BCI_MODE == 9:
        arena.is_veto_active = is_veto
        bci_controller.state_label = "[LVL 9: THETA-GAMMA PAC PHASE-SORTED MANIFOLD]"

    edge_mags = torch.hypot(world_x, world_y) + 1e-8
    global_mag = torch.sum(edge_mags).item()
    
    if global_mag > 1e-5:
        edge_dir_x = world_x / edge_mags
        edge_dir_y = world_y / edge_mags
        mean_dir_x = torch.mean(edge_dir_x).item()
        mean_dir_y = torch.mean(edge_dir_y).item()
        bci_controller.last_dir_x = mean_dir_x
        bci_controller.last_dir_y = mean_dir_y
        arena.ghost_angle = math.atan2(mean_dir_y, mean_dir_x)
    else:
        edge_dir_x = torch.zeros(120, device=DEVICE)
        edge_dir_y = torch.zeros(120, device=DEVICE)
        arena.ghost_angle = math.atan2(bci_controller.last_dir_y, bci_controller.last_dir_x)

    if should_freeze:
        emit_dx[0] = 0.0
        emit_dy[0] = 0.0
        coupling_pull[0] *= 0.0
        return False, emit_dx, emit_dy, p_angle, coupling_pull

    emit_dx[0] = edge_dir_x
    emit_dy[0] = edge_dir_y

    f_bins = eeg_c0_spectrum.shape[2]
    spec_edges_raw = eeg_c0_spectrum[arena.edge_i, arena.edge_j, :]
    edge_phase_torque = (spec_edges_raw * torch.sin(phase_diff[0]).unsqueeze(1)).sum(dim=-1) / math.sqrt(f_bins)
    
    eeg_pull_node = torch.zeros(16, device=DEVICE)
    eeg_pull_node.scatter_add_(0, arena.edge_i, edge_phase_torque)
    eeg_pull_node.scatter_add_(0, arena.edge_j, -edge_phase_torque)
    coupling_pull[0] += eeg_pull_node * 30.0

    manual_attack = (gamma_rot > bci_controller.base_gamma_rot * 1.5)

    return manual_attack, emit_dx, emit_dy, p_angle, coupling_pull


def inject_bci_jets(arena, dt, eeg_c0_spectrum, eeg_freqs, all_stencil_indices, all_body_stencil, STENCIL_GAUSS_WEIGHTS, normal_x, normal_y):
    if CURRENT_BCI_MODE in [2, 8] and bci_controller.is_veto_active:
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
