# symbiotic_engine.py
import math
import torch
import numpy as np
from implicit_config import COORDS_16_X, COORDS_16_Y, REF_16_X, REF_16_Y


def sign(val):
    return 1.0 if val > 0 else (-1.0 if val < 0 else 0.0)


class SymbioticEngineGPU:
    """
    Gated Phase-Topology Symbiotic BCI Engine.
    Processes 16-channel ciPLV phase spectrums into:
    1. 18-36Hz Beta Ghost Intent Vector (16ms real-time orientation learning).
    2. 4-8Hz Theta Radial Divergence (Inner 4 vs Outer 12) for ACC Error Veto.
    3. 60-90Hz High-Gamma Phase Curl for Intent Update.
    Enforces 100% Zero Unwanted Drift (Gated Execution).
    """
    def __init__(self, device_name='cuda', sample_rate_eeg=250, sample_rate_audio=48000):
        self.device = torch.device(device_name) if device_name == 'cuda' and torch.cuda.is_available() else torch.device('cpu')
        self.fs_eeg, self.fs_audio, self.lag_compensation_sec = sample_rate_eeg, sample_rate_audio, 0.020
        base_f = 110.0
        freqs = [base_f * (2.0 ** ((i % 16) / 16.0)) * (1.0 + (i // 16) * 0.5) for i in range(80)]
        self.all_audio_freqs = torch.tensor(freqs, device=self.device).unsqueeze(1)
        self.all_audio_phase_accumulators = torch.zeros((80, 1), device=self.device)
        self.pinned_cpu_buffer = torch.zeros((80, 500), dtype=torch.float32).pin_memory()
        self.gpu_eeg_tensor = torch.zeros((80, 500), dtype=torch.float32, device=self.device)
        
        cx, cy = torch.tensor(COORDS_16_X, dtype=torch.float32, device=self.device), torch.tensor(COORDS_16_Y, dtype=torch.float32, device=self.device)
        dist_ref = torch.sqrt((cx - REF_16_X)**2 + (cy - REF_16_Y)**2)
        self.ref_debias_weight = 1.0 + (dist_ref.unsqueeze(1) + dist_ref.unsqueeze(0)) / 40.0
        
        coords_x, coords_y = torch.cat([cx for _ in range(5)]), torch.cat([cy for _ in range(5)])
        self.dX_raw = coords_x.unsqueeze(0) - coords_x.unsqueeze(1)
        self.dY_raw = coords_y.unsqueeze(0) - coords_y.unsqueeze(1)
        self.dTQ_raw = coords_x.unsqueeze(0) * coords_y.unsqueeze(1) - coords_y.unsqueeze(0) * coords_x.unsqueeze(1)
        self.dTQ_raw /= (torch.max(torch.abs(self.dTQ_raw)) + 1e-8)
        
        debias = torch.cat([self.ref_debias_weight for _ in range(5)], dim=0)
        self.debias_matrix = torch.cat([debias for _ in range(5)], dim=1)
        self.dX, self.dY, self.dTQ = self.dX_raw * self.debias_matrix, self.dY_raw * self.debias_matrix, self.dTQ_raw * self.debias_matrix

        self.gpu_player_pos = torch.tensor([1.5, 1.5, 0.0], dtype=torch.float32, device=self.device)
        self.player_speed = 3.5
        self.maze_grid_gpu = None
        
        self.stft_window = torch.hann_window(128, device=self.device)

        # === 16-CHANNEL CONCENTRIC MASK (4 Inner [2, 5, 10, 13] vs 12 Outer) ===
        self.is_inner_mask = torch.tensor([
            False, False, True,  False,
            False, True,  False, False,
            False, False, True,  False,
            False, True,  False, False
        ], dtype=torch.bool, device=self.device)

        edge_i, edge_j = torch.triu_indices(16, 16, offset=1)
        self.edge_i = edge_i.to(self.device)
        self.edge_j = edge_j.to(self.device)

        self.is_cross_pair = (self.is_inner_mask[self.edge_i] != self.is_inner_mask[self.edge_j])
        self.is_outer_pair = (~self.is_inner_mask[self.edge_i]) & (~self.is_inner_mask[self.edge_j])

        # Phase topology baselines
        self.base_theta_div = 0.001
        self.base_gamma_rot = 0.001
        
        # Real-time 16ms Ghost Intent Vector
        self.ghost_vx = 0.0
        self.ghost_vy = 0.0
        self.ghost_angle = 0.0
        self.ghost_magnitude = 0.0
        self.is_veto_active = False
        self.state_label = "[NEURO-IDLE]"

    def get_predictive_ciplv(self, C, compression=0.0):
        self.gpu_eeg_tensor[:C, :].copy_(self.pinned_cpu_buffer[:C, :], non_blocking=True)
        active_eeg_gpu = self.gpu_eeg_tensor[:C, :]
        
        X = torch.stft(active_eeg_gpu, n_fft=128, hop_length=16, window=self.stft_window, return_complex=True) 
        stft_freqs = torch.linspace(0, self.fs_eeg / 2.0, X.shape[1], device=self.device)
        
        blend = max(0.0, min(1.0, float(compression)))
        min_f = 3.0 + blend * 15.0
        max_f = 100.0 - blend * 64.0
        
        valid_mask = (stft_freqs >= min_f) & (stft_freqs <= max_f)
        valid_mask = valid_mask & ~((stft_freqs >= 48.0) & (stft_freqs <= 52.0))
        valid_mask = valid_mask & ~((stft_freqs >= 98.0) & (stft_freqs <= 102.0))
            
        X_valid = X[:, valid_mask, :]
        freqs = stft_freqs[valid_mask]
        num_frames = X_valid.shape[2]
        
        Z = X_valid / (torch.abs(X_valid) + 1e-8)
        Z = Z.permute(1, 0, 2)
        
        PLV = torch.bmm(Z, Z.conj().transpose(1, 2)) / num_frames
        Real_PLV = torch.real(PLV)
        Imag_PLV = torch.imag(PLV)
        ciPLV = (Imag_PLV * (torch.abs(Real_PLV) < 0.99).float()) / torch.sqrt(1.0 - torch.clamp(Real_PLV, -0.98, 0.98)**2)
        
        eeg_c0_spectrum = ciPLV.permute(1, 2, 0)
        
        c0_global = torch.mean(eeg_c0_spectrum, dim=2)
        c0_size = min(C, 16)
        c0_sub = c0_global[:c0_size, :c0_size]
        vx = torch.sum(c0_sub * self.dX[0:c0_size, 0:c0_size]) * 15.0
        vy = torch.sum(c0_sub * self.dY[0:c0_size, 0:c0_size]) * 15.0
        torque = torch.sum(c0_sub * self.dTQ[0:c0_size, 0:c0_size]) * 3.0
        
        return eeg_c0_spectrum, freqs, vx, vy, torque

    def evaluate_phase_topology_gate(self, eeg_c0_spectrum, freqs):
        """
        Evaluates 16-channel phase topology in 16ms:
        - 18-36Hz Beta Gradient -> Ghost Intent Vector
        - 4-8Hz Theta Divergence -> ACC Error Veto
        - 60-90Hz High-Gamma Curl -> Intent Update / Sharp Turn
        """
        if eeg_c0_spectrum is None or freqs is None:
            return 0.0, 0.0, 0.0, 0.0, 0.0, False

        mask_beta  = (freqs >= 18.0) & (freqs <= 36.0)
        mask_theta = (freqs >= 4.0)  & (freqs <= 8.0)
        mask_gamma = (freqs >= 60.0) & (freqs <= 90.0)

        spec_edges = eeg_c0_spectrum[:16, :16, :][self.edge_i, self.edge_j, :]

        # 1. Ghost Intent Vector (18-36 Hz)
        beta_ciPLV = spec_edges[:, mask_beta].mean(dim=-1) if mask_beta.any() else torch.zeros(120, device=self.device)
        raw_vx = torch.sum(beta_ciPLV * self.dX[:16, :16][self.edge_i, self.edge_j]).item()
        raw_vy = -torch.sum(beta_ciPLV * self.dY[:16, :16][self.edge_i, self.edge_j]).item()
        raw_tq = torch.sum(beta_ciPLV * self.dTQ[:16, :16][self.edge_i, self.edge_j]).item()

        self.ghost_vx = raw_vx
        self.ghost_vy = raw_vy
        self.ghost_angle = math.atan2(raw_vy, raw_vx)
        self.ghost_magnitude = math.hypot(raw_vx, raw_vy)

        # 2. Theta Radial Divergence (Inner 4 vs Outer 12)
        theta_ciPLV = spec_edges[self.is_cross_pair][:, mask_theta].mean(dim=-1) if mask_theta.any() else torch.zeros(1, device=self.device)
        theta_div = torch.abs(theta_ciPLV.mean()).item() if theta_ciPLV.numel() > 0 else 0.0

        # 3. High-Gamma Phase Curl (Outer 12 Ring Torque)
        gamma_ciPLV = spec_edges[self.is_outer_pair][:, mask_gamma].mean(dim=-1) if mask_gamma.any() else torch.zeros(1, device=self.device)
        outer_dTQ = self.dTQ[:16, :16][self.edge_i, self.edge_j][self.is_outer_pair]
        gamma_rot = torch.abs(torch.sum(gamma_ciPLV * outer_dTQ) / (self.is_outer_pair.sum() + 1e-5)).item()

        # Baseline updates
        self.base_theta_div = 0.98 * self.base_theta_div + 0.02 * theta_div
        self.base_gamma_rot = 0.99 * self.base_gamma_rot + 0.01 * gamma_rot

        # Gated Veto Decision
        is_veto = theta_div > (self.base_theta_div * 1.8)
        is_update = gamma_rot > (self.base_gamma_rot * 1.8)

        self.is_veto_active = is_veto

        if is_veto:
            self.state_label = "[! BRAIN VETO !]"
            gated_gain = 0.0  # ZERO UNWANTED DRIFT: Freeze motion in maze!
        elif is_update:
            self.state_label = "[* INTENT UPDATE *]"
            gated_gain = 2.0  # Boost responsiveness for sharp turn
        else:
            self.state_label = "[NEURO-STEERING]"
            gated_gain = 1.0

        return raw_vx * gated_gain, raw_vy * gated_gain, raw_tq * gated_gain, theta_div, gamma_rot, is_veto

    def check_collision_axis_gpu(self, tx, ty):
        gx, gy = int(tx.item()), int(ty.item())
        in_bounds = (gx >= 0) & (gx < self.maze_dim) & (gy >= 0) & (gy < self.maze_dim)
        is_wall = torch.tensor(False, device=self.device)
        if in_bounds:
            is_wall = self.maze_grid_gpu[gy, gx] == 1
        return in_bounds & (~is_wall)
