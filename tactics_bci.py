# tactics_bci.py
import math
import torch
import torch.nn.functional as F
from config import (
    PIN_X_BASE, PIN_Y_BASE, DEVICE, ARENA_WIDTH, HEIGHT, COMPUTE_RES,
    L_SUP, L_DEEP, B_HGAM, B_ALPHA, B_THETA, B_BETA, B_DELTA,
    CREATURE_CONFIGS, DEFAULT_CONTROL_ORIENTATION_MODE, DEFAULT_DRY_MODE, DEFAULT_BCI_FEATURES,
    KINEMATICS_PHYSICS_CONFIG
)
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

# Pre-compute full 3x3 Gram spatial un-mixing matrix for 120 normalized EEG pairwise coherences
cx_setup = torch.tensor(PIN_X_BASE, dtype=torch.float32, device=DEVICE)
cy_setup = torch.tensor(PIN_Y_BASE, dtype=torch.float32, device=DEVICE)

raw_dX = cx_setup[edge_i_base] - cx_setup[edge_j_base]
raw_dY = cy_setup[edge_i_base] - cy_setup[edge_j_base]
raw_dTQ = (cx_setup[edge_i_base] * cy_setup[edge_j_base] - cy_setup[edge_i_base] * cx_setup[edge_j_base]) / 100.0

dX_edges_setup = raw_dX / (torch.max(torch.abs(raw_dX)) + 1e-8)
dY_edges_setup = raw_dY / (torch.max(torch.abs(raw_dY)) + 1e-8)
dTQ_edges_setup = raw_dTQ / (torch.max(torch.abs(raw_dTQ)) + 1e-8)

M_gram = torch.zeros((3, 3), dtype=torch.float32, device=DEVICE)
M_gram[0, 0] = torch.sum(dX_edges_setup * dX_edges_setup)
M_gram[0, 1] = torch.sum(dX_edges_setup * dY_edges_setup)
M_gram[0, 2] = torch.sum(dX_edges_setup * dTQ_edges_setup)

M_gram[1, 0] = M_gram[0, 1]
M_gram[1, 1] = torch.sum(dY_edges_setup * dY_edges_setup)
M_gram[1, 2] = torch.sum(dY_edges_setup * dTQ_edges_setup)

M_gram[2, 0] = M_gram[0, 2]
M_gram[2, 1] = M_gram[1, 2]
M_gram[2, 2] = torch.sum(dTQ_edges_setup * dTQ_edges_setup)

M_INV_3X3 = torch.linalg.inv(M_gram)

CONTROL_ORIENTATION_MODE = DEFAULT_CONTROL_ORIENTATION_MODE

def toggle_control_orientation_mode():
    """ Toggles camera orientation between Screen-Relative 2D and Heading-Locked Mode """
    global CONTROL_ORIENTATION_MODE
    CONTROL_ORIENTATION_MODE = 1 - CONTROL_ORIENTATION_MODE
    lbl = "SCREEN-RELATIVE 2D" if CONTROL_ORIENTATION_MODE == 0 else "HEADING-LOCKED"
    print(f"\n[CONTROL MODE] Switched to: {lbl}\n")
    return CONTROL_ORIENTATION_MODE

# === COMPOSABLE BCI FEATURES (EXPLICIT DICTIONARY INITIALIZATION) ===
BCI_FEATURES = {
    1: False,
    2: False,
    3: False,
    4: False,
    5: False,
    6: False,
    7: False,
    8: False,
    9: False,
    "p": False,
    "k": False,
    "u": False,
    "dry_mode": DEFAULT_DRY_MODE
}

# Synchronize initial defaults from config
for k, v in DEFAULT_BCI_FEATURES.items():
    BCI_FEATURES[k] = v

FEATURE_NAMES = {
    1: "[1] PROCRUSTES SPIN DECOUPLING",
    2: "[2] THETA ERN VETO FREEZE",
    3: "[3] NULL-SPACE ORTHOGONAL GLIDE",
    4: "[4] NON-LINEAR VISCOSITY DAMPING",
    5: "[5] SHANNON ENTROPY GATING",
    6: "[6] KURAMOTO PHASE DESYNC",
    7: "[7] DOPAMINERGIC VIGOR (RewP Speed+)",
    8: "[8] BETA REBOUND (PMBR Lock - Freeze on task complete)",
    9: "[9] SHARP PAC MANIFOLD (Von Mises)",
    "p": "[P] ADAPTIVE KAPPA PAC (SMR Concentration)",
    "k": "[K] PREFERRED PHASE PAC (Mu_0 Alignment)",
    "u": "[U] KL-DIVERGENCE PAC GAIN (Kullback-Leibler MI)",
    "dry_mode": "[F] DRY KINEMATICS (Rigid Stick / Zero Fluid)"
}

def clear_all_features():
    for k in BCI_FEATURES:
        BCI_FEATURES[k] = False
    print("\n[BCI] ALL LAYERS DISABLED. RAW BETA DIRECT DRIVE ACTIVE.\n")

def toggle_feature(feat_idx):
    key = str(feat_idx).lower() if isinstance(feat_idx, str) else feat_idx
    if key not in BCI_FEATURES:
        BCI_FEATURES[key] = False
        
    BCI_FEATURES[key] = not BCI_FEATURES[key]
    state_str = "ON" if BCI_FEATURES[key] else "OFF"
    name = FEATURE_NAMES.get(key, str(key))
    print(f"\n[BCI TOGGLE] {name} -> {state_str}\n")


class BCIPhaseTopologyController:
    """ Real-time 120-coherence GPU BCI Phase Topology Controller """
    def __init__(self):
        self.base_theta_div = 0.001
        self.base_gamma_rot = 0.001
        self.base_alpha_res = 0.001
        self.base_smr_power = 0.001
        self.base_beta_global = 0.001
        
        self.state_label = "[RAW BETA DIRECT DRIVE]"
        self.is_veto_active = False
        self.is_pmbr_active = False
        self.has_confirmation = False
        
        self.ghost_angle = -math.pi / 2.0
        self.ghost_magnitude = 1.0
        self.k_auto = 0.0
        
        self.last_dir_x = 0.0
        self.last_dir_y = -1.0
        self.last_tq = 0.0
        
        self.inner_color = (200, 160, 0)
        self.outer_color = (160, 160, 160)
        
        self.pac_ratio = 0.0
        self.smr_ratio = 0.0
        self.phase_entropy = 0.0
        self.fluid_viscosity = 1.0
        
        self.edge_ciPLV_120 = torch.zeros(120, device=DEVICE)

    def evaluate_phase_topology(self, eeg_c0_spectrum, freqs, edge_i, edge_j):
        if eeg_c0_spectrum is None or freqs is None:
            return torch.zeros(120, device=DEVICE), torch.zeros(120, device=DEVICE), 0.0, 0.0, 0.0, False

        mask_theta = (freqs >= 4.0)  & (freqs <= 8.0)
        mask_alpha = (freqs >= 8.0)  & (freqs <= 12.0)
        mask_smr   = (freqs >= 12.0) & (freqs <= 18.0)
        mask_beta  = (freqs >= 18.0) & (freqs <= 36.0)
        mask_hgam  = (freqs >= 60.0) & (freqs <= 90.0)

        spec_edges = eeg_c0_spectrum[edge_i, edge_j, :]

        cx = cx_setup
        cy = cy_setup
        dX_edges = dX_edges_setup
        dY_edges = dY_edges_setup
        dTQ_edges = dTQ_edges_setup

        beta_ciPLV_120 = spec_edges[:, mask_beta].mean(dim=-1) if mask_beta.any() else torch.zeros(120, device=DEVICE)

        # Baseline updates for power ratios
        smr_ciPLV = spec_edges[:, mask_smr].mean(dim=-1) if mask_smr.any() else torch.zeros(1, device=DEVICE)
        smr_power = torch.abs(smr_ciPLV.mean()).item() if smr_ciPLV.numel() > 0 else 0.0
        self.base_smr_power = 0.98 * self.base_smr_power + 0.02 * smr_power

        # Check if any PAC layer (9, P, K, U) is enabled
        has_pac_active = BCI_FEATURES[9] or BCI_FEATURES.get("p", False) or BCI_FEATURES.get("k", False) or BCI_FEATURES.get("u", False)

        if has_pac_active and mask_theta.any() and mask_alpha.any():
            theta_re = spec_edges[:, mask_theta].mean(dim=-1)
            theta_im = spec_edges[:, mask_alpha].mean(dim=-1)
            theta_phase = torch.atan2(theta_im, theta_re + 1e-8)

            # Layer [K]: Preferred Phase Auto-Calibration (mu_0)
            if BCI_FEATURES.get("k", False):
                mu_0 = torch.atan2(torch.sin(theta_phase).sum(), torch.cos(theta_phase).sum())
            else:
                mu_0 = 0.0

            phase_diff_mu = theta_phase - mu_0

            # Layer [P]: Adaptive von Mises Concentration (kappa) Driven by SMR Focus Ratio
            if BCI_FEATURES.get("p", False):
                smr_ratio_val = (smr_power / (self.base_smr_power + 1e-5))
                sharpness = 2.0 + 8.0 * max(0.0, min(1.0, smr_ratio_val - 0.5))
            else:
                sharpness = 4.0

            future_gate = torch.clamp((torch.cos(phase_diff_mu) + 1.0) / 2.0, min=0.0) ** sharpness
            past_gate   = torch.clamp((-torch.cos(phase_diff_mu) + 1.0) / 2.0, min=0.0) ** sharpness

            future_ciplv = beta_ciPLV_120 * future_gate
            past_ciplv   = beta_ciPLV_120 * past_gate
            effective_ciplv_120 = future_ciplv - past_ciplv

            # Layer [U]: Kullback-Leibler Divergence Modulation Index (KL-MI) PAC Gain
            if BCI_FEATURES.get("u", False):
                abs_eff = torch.abs(effective_ciplv_120) + 1e-8
                prob_dist = abs_eff / abs_eff.sum()
                kl_div = torch.sum(prob_dist * torch.log(prob_dist * 120.0))
                kl_gain = torch.clamp(kl_div / 2.0, min=0.1, max=2.5)
                effective_ciplv_120 *= kl_gain
        else:
            effective_ciplv_120 = beta_ciPLV_120

        self.edge_ciPLV_120 = effective_ciplv_120

        scale_firmware = 28.0 / 120.0
        
        edge_vx_120 = effective_ciplv_120 * dX_edges * scale_firmware
        edge_vy_120 = effective_ciplv_120 * dY_edges * scale_firmware
        
        edge_tq_120 = effective_ciplv_120 * dTQ_edges * scale_firmware
        total_tq = torch.sum(edge_tq_120)
        self.last_tq = total_tq.item()

        theta_ciPLV_cross = spec_edges[is_cross_pair][:, mask_theta].mean(dim=-1) if mask_theta.any() else torch.zeros(1, device=DEVICE)
        theta_div = torch.abs(theta_ciPLV_cross.mean()).item() if theta_ciPLV_cross.numel() > 0 else 0.0

        alpha_ciPLV_cross = spec_edges[is_cross_pair][:, mask_alpha].mean(dim=-1) if mask_alpha.any() else torch.zeros(1, device=DEVICE)
        alpha_res = torch.abs(alpha_ciPLV_cross.mean()).item() if alpha_ciPLV_cross.numel() > 0 else 0.0

        gamma_ciPLV_outer = spec_edges[is_outer_pair][:, mask_hgam].mean(dim=-1) if mask_hgam.any() else torch.zeros(1, device=DEVICE)
        outer_dTQ = dTQ_edges[is_outer_pair]
        gamma_rot = torch.abs(torch.sum(gamma_ciPLV_outer * outer_dTQ) / (is_outer_pair.sum() + 1e-5)).item()

        beta_global = torch.abs(spec_edges[:, mask_beta].mean(dim=-1)).mean().item() if mask_beta.any() else 0.0

        self.base_theta_div = 0.98 * self.base_theta_div + 0.02 * theta_div
        self.base_gamma_rot = 0.99 * self.base_gamma_rot + 0.01 * gamma_rot
        self.base_alpha_res = 0.98 * self.base_alpha_res + 0.02 * alpha_res
        self.base_beta_global = 0.98 * self.base_beta_global + 0.02 * beta_global

        abs_iplv = torch.abs(effective_ciplv_120) + 1e-8
        prob_edges = abs_iplv / torch.sum(abs_iplv)
        raw_entropy = -torch.sum(prob_edges * torch.log(prob_edges)).item()
        self.phase_entropy = max(0.0, min(1.0, raw_entropy / math.log(120.0)))

        self.pac_ratio = (gamma_rot / (theta_div + 1e-5))
        self.smr_ratio = (smr_power / (self.base_smr_power + 1e-5))
        
        error_ratio = max(0.0, (theta_div / (self.base_theta_div + 1e-5)) - 1.0)
        self.fluid_viscosity = 1.0 + 4.0 * error_ratio if BCI_FEATURES[4] else 1.0

        self.is_veto_active = theta_div > (self.base_theta_div * 1.8)
        self.has_confirmation = alpha_res > (self.base_alpha_res * 1.5)
        self.is_pmbr_active = beta_global > (self.base_beta_global * 1.6)

        # UI Color and Status Label switches STRICTLY ONLY when feature toggles are enabled!
        if self.is_veto_active and self.has_confirmation and (BCI_FEATURES[2] or BCI_FEATURES[7]):
            self.state_label = "[CONFIRMED ERROR (ERN + RewP)]"
            self.inner_color = (255, 0, 255) # Magenta
            self.outer_color = (120, 0, 120)
        elif self.is_veto_active and BCI_FEATURES[2]:
            self.state_label = "[THETA ERN VETO]"
            self.inner_color = (255, 30, 50) # Red
            self.outer_color = (80, 40, 40)
        elif self.is_pmbr_active and BCI_FEATURES[8]:
            self.state_label = "[PMBR TASK LOCK]"
            self.inner_color = (100, 100, 255) # Ice Blue
            self.outer_color = (50, 50, 100)
        elif self.has_confirmation and BCI_FEATURES[7]:
            self.state_label = "[ALPHA REWP CONFIRM]"
            self.inner_color = (0, 255, 255) # Cyan
            self.outer_color = (50, 255, 100)
        elif smr_power > (self.base_smr_power * 1.4) and BCI_FEATURES[7]:
            self.state_label = "[SMR IDLE FOCUS]"
            self.inner_color = (255, 215, 0) # Gold
            self.outer_color = (150, 200, 255)
        elif BCI_FEATURES.get("p", False) or BCI_FEATURES.get("k", False) or BCI_FEATURES.get("u", False):
            pac_modes = []
            if BCI_FEATURES[9]: pac_modes.append("VON-MISES")
            if BCI_FEATURES.get("p", False): pac_modes.append("KAPPA-SMR")
            if BCI_FEATURES.get("k", False): pac_modes.append("MU0-ALIGN")
            if BCI_FEATURES.get("u", False): pac_modes.append("KL-GAIN")
            self.state_label = f"[{'+'.join(pac_modes)} PAC]"
            self.inner_color = (0, 255, 180) # Bright Teal
            self.outer_color = (0, 150, 100)
        else:
            if BCI_FEATURES.get("dry_mode", False):
                self.state_label = "[DRY DIRECT KINEMATICS]"
            elif not any(BCI_FEATURES.values()):
                self.state_label = "[RAW BETA DIRECT DRIVE]"
            else:
                self.state_label = "[NEURO-STEERING]"
            self.inner_color = (200, 160, 0)
            self.outer_color = (160, 160, 160)

        return edge_vx_120, edge_vy_120, total_tq.item(), theta_div, gamma_rot, self.is_veto_active


bci_controller = BCIPhaseTopologyController()


def apply_manual_override(arena, dt, eeg_c0_spectrum, eeg_freqs, ai_assist, emit_dx, emit_dy, phase_diff, coupling_pull):
    edge_vx_120, edge_vy_120, raw_tq, theta_div, gamma_rot, is_veto = bci_controller.evaluate_phase_topology(
        eeg_c0_spectrum, eeg_freqs, arena.edge_i, arena.edge_j
    )

    p_angle = arena.actors[0].angle if hasattr(arena, 'actors') and len(arena.actors) > 0 else 0.0

    effective_ciplv_120 = bci_controller.edge_ciPLV_120

    # Raw 3D spatial projection vector from 120 normalized EEG cross-coherences
    raw_proj = torch.stack([
        torch.sum(effective_ciplv_120 * dX_edges_setup),
        torch.sum(effective_ciplv_120 * dY_edges_setup),
        torch.sum(effective_ciplv_120 * dTQ_edges_setup)
    ])

    # Multiply by 3x3 Inverse Gram Matrix M^-1 for 100% pure decoupled intents
    clean_intents = torch.matmul(M_INV_3X3, raw_proj)

    clean_vx = clean_intents[0] # Pure horizontal translation (+1 = RIGHT, -1 = LEFT)
    clean_vy = clean_intents[1] # Pure vertical translation (+1 = DOWN, -1 = UP)
    clean_tq = clean_intents[2] # Pure turning torque (+1 = TURN RIGHT, -1 = TURN LEFT)

    # Invert turning direction and set fast turning speed multiplier
    omega_player = -clean_tq * 12.0

    trans_gain = KINEMATICS_PHYSICS_CONFIG.get("TRANSLATION_GAIN", 2.5)

    if CONTROL_ORIENTATION_MODE == 1:
        # Mode 1 (Heading-Locked): Kept 100% intact and untouched
        rel_angle = p_angle - math.pi / 2.0
        rot_x = clean_vx * math.cos(rel_angle) - clean_vy * math.sin(rel_angle)
        rot_y = clean_vx * math.sin(rel_angle) + clean_vy * math.cos(rel_angle)
        world_x = rot_x * trans_gain
        world_y = rot_y * trans_gain
    else:
        # Mode 0 (Screen-Relative 2D): Inverted signs for horizontal and vertical axes
        world_x = -clean_vx * trans_gain
        world_y = -clean_vy * trans_gain

    # RAW UNFILTERED INTENT VECTOR & GHOST ANGLE (for ERN / Neurofeedback visualization)
    raw_intent_mag = torch.hypot(world_x, world_y).item()
    if raw_intent_mag > 0.001:
        bci_controller.ghost_angle = math.atan2(world_y.item(), world_x.item())
        bci_controller.ghost_magnitude = raw_intent_mag
    else:
        bci_controller.ghost_magnitude = 0.0

    should_freeze = False

    if BCI_FEATURES[7] and bci_controller.has_confirmation:
        vigor = torch.clamp(torch.tensor(bci_controller.smr_ratio), 1.0, 2.5).item()
        world_x *= vigor
        world_y *= vigor

    if BCI_FEATURES[4] and not BCI_FEATURES.get("dry_mode", False):
        world_x /= bci_controller.fluid_viscosity
        world_y /= bci_controller.fluid_viscosity

    # Mode 3: Null-Space Orthogonal Projection on Error
    if BCI_FEATURES[3] and is_veto:
        err_nx = math.cos(bci_controller.ghost_angle)
        err_ny = math.sin(bci_controller.ghost_angle)
        dot_prod = world_x * err_nx + world_y * err_ny
        world_x -= dot_prod * err_nx
        world_y -= dot_prod * err_ny

    if BCI_FEATURES[2] and is_veto: should_freeze = True
    if BCI_FEATURES[5] and bci_controller.phase_entropy > 0.82: should_freeze = True
    if BCI_FEATURES[8] and bci_controller.is_pmbr_active:
        world_x *= 0.1
        world_y *= 0.1
        should_freeze = True

    if BCI_FEATURES[6] and is_veto:
        arena.node_phases[0] += (torch.rand(16, device=DEVICE) - 0.5) * math.pi

    if should_freeze:
        emit_dx[0] = 0.0
        emit_dy[0] = 0.0
        coupling_pull[0] *= 0.0
        return False, emit_dx, emit_dy, omega_player, p_angle, coupling_pull

    global_mag = torch.hypot(world_x, world_y)

    if global_mag > 0.001:
        dir_x = world_x / global_mag
        dir_y = world_y / global_mag
        emit_dx[0] = dir_x.expand(120)
        emit_dy[0] = dir_y.expand(120)
        bci_controller.last_dir_x = dir_x.item()
        bci_controller.last_dir_y = dir_y.item()
    else:
        emit_dx[0] = 0.0
        emit_dy[0] = 0.0

    f_bins = eeg_c0_spectrum.shape[2]
    spec_edges_raw = eeg_c0_spectrum[arena.edge_i, arena.edge_j, :]
    edge_phase_torque = (spec_edges_raw * torch.sin(phase_diff[0]).unsqueeze(1)).sum(dim=-1) / math.sqrt(f_bins)
    
    eeg_pull_node = torch.zeros(16, device=DEVICE)
    eeg_pull_node.scatter_add_(0, arena.edge_i, edge_phase_torque)
    eeg_pull_node.scatter_add_(0, arena.edge_j, -edge_phase_torque)
    coupling_pull[0] += eeg_pull_node * 30.0

    manual_attack = (gamma_rot > bci_controller.base_gamma_rot * 1.5)

    return manual_attack, emit_dx, emit_dy, omega_player, p_angle, coupling_pull


def inject_bci_jets(arena, dt, eeg_c0_spectrum, eeg_freqs, all_stencil_indices, all_body_stencil, STENCIL_GAUSS_WEIGHTS, normal_x, normal_y):
    if (BCI_FEATURES[2] and bci_controller.is_veto_active) or (BCI_FEATURES[8] and bci_controller.is_pmbr_active):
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
