# fluid_solver.py
import torch
import torch.nn.functional as F
import math

class SafeComplexLaminarFluidSolver:
    """ Vectorized 2D Navier-Stokes & Multi-Channel Wave Solver """
    def __init__(self, res, device):
        self.res = res
        self.device = device
        y, x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, res, device=device),
            torch.linspace(-1.0, 1.0, res, device=device), indexing='ij'
        )
        self.grid_x, self.grid_y = x, y
        
        self.w = torch.zeros((1, 1, res, res), device=device)

    def _ensure_4d(self, tensor):
        orig_dim = tensor.dim()
        if orig_dim == 2: return tensor.unsqueeze(0).unsqueeze(0), orig_dim
        elif orig_dim == 3: return tensor.unsqueeze(0), orig_dim
        return tensor, orig_dim

    def _restore_dim(self, tensor, orig_dim):
        if orig_dim == 2: return tensor.squeeze(0).squeeze(0)
        elif orig_dim == 3: return tensor.squeeze(0)
        return tensor

    def compute_gradients(self, field):
        field_4d, _ = self._ensure_4d(field)
        pad = F.pad(field_4d, (1, 1, 1, 1), mode='replicate')
        grad_x = 0.5 * (pad[..., 1:-1, 2:] - pad[..., 1:-1, :-2])
        grad_y = 0.5 * (pad[..., 2:, 1:-1] - pad[..., :-2, 1:-1])
        return grad_x, grad_y

    def apply_3d_vortex_stretching(self, u, v, dt):
        """ 2.5D Vortex Stretching without self-harm explosions """
        u_4d, orig_dim = self._ensure_4d(u)
        v_4d, _ = self._ensure_4d(v)

        du_dx, du_dy = self.compute_gradients(u_4d)
        dv_dx, dv_dy = self.compute_gradients(v_4d)
        dw_dx, dw_dy = self.compute_gradients(self.w)

        omega_x = dw_dy
        omega_y = -dw_dx
        omega_z = dv_dx - du_dy

        stretch_u = (omega_x * du_dx + omega_y * du_dy) * 0.15
        stretch_v = (omega_x * dv_dx + omega_y * dv_dy) * 0.15
        stretch_w = (omega_x * dw_dx + omega_y * dw_dy + omega_z * (du_dx + dv_dy)) * 0.15

        u_4d += stretch_u * dt
        v_4d += stretch_v * dt
        self.w += stretch_w * dt
        
        self.w *= torch.clamp(torch.tensor(1.0 - 2.0 * dt, device=self.device), 0.0, 1.0)

        vorticity_mag = torch.sqrt(omega_x**2 + omega_y**2 + omega_z**2)
        singularity_mask = (vorticity_mag > 3500.0)
        
        if singularity_mask.any():
            u_4d = torch.where(singularity_mask, torch.zeros_like(u_4d), u_4d)
            v_4d = torch.where(singularity_mask, torch.zeros_like(v_4d), v_4d)
            self.w = torch.where(singularity_mask, torch.zeros_like(self.w), self.w)
            
        return self._restore_dim(u_4d, orig_dim), self._restore_dim(v_4d, orig_dim), self._restore_dim(singularity_mask, orig_dim)

    def advect(self, field, u, v, dt):
        field_4d, orig_dim = self._ensure_4d(field)
        u_4d, _ = self._ensure_4d(u)
        v_4d, _ = self._ensure_4d(v)
        
        C = field_4d.shape[0] * field_4d.shape[1]
        field_flat = field_4d.view(C, 1, self.res, self.res)
        
        dx = u_4d[0, 0] * (dt * 2.0 / self.res)
        dy = v_4d[0, 0] * (dt * 2.0 / self.res)
        sampling_grid = torch.stack([self.grid_x - dx, self.grid_y - dy], dim=-1).unsqueeze(0)
        sampling_grid = sampling_grid.expand(C, -1, -1, -1).clamp(-1.0, 1.0)
        
        res = F.grid_sample(field_flat, sampling_grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        return self._restore_dim(res.view(field_4d.shape), orig_dim)

    def compute_laplacian(self, field):
        field_4d, orig_dim = self._ensure_4d(field)
        C = field_4d.shape[0] * field_4d.shape[1]
        field_flat = field_4d.view(C, 1, self.res, self.res)
        
        pad = F.pad(field_flat, (1, 1, 1, 1), mode='replicate')
        lap = (pad[..., 1:-1, 2:] + pad[..., 1:-1, :-2] +
               pad[..., 2:, 1:-1] + pad[..., :-2, 1:-1] - 4.0 * field_flat)
        return self._restore_dim(lap.view(field_4d.shape), orig_dim)

    def phase_to_momentum(self, Re, Im):
        Re_4d, orig_dim = self._ensure_4d(Re)
        Im_4d, _ = self._ensure_4d(Im)
        
        phase = torch.atan2(Im_4d, Re_4d + 1e-8)
        amp = torch.sqrt(Re_4d**2 + Im_4d**2 + 1e-8)
        mask = (amp > 0.1).float()
        
        phase_pad = F.pad(phase, (1, 1, 1, 1), mode='replicate')
        dphi_dx = 0.5 * (phase_pad[..., 1:-1, 2:] - phase_pad[..., 1:-1, :-2])
        dphi_dy = 0.5 * (phase_pad[..., 2:, 1:-1] - phase_pad[..., :-2, 1:-1])
        
        dphi_dx = (dphi_dx + math.pi) % (2 * math.pi) - math.pi
        dphi_dy = (dphi_dy + math.pi) % (2 * math.pi) - math.pi
        
        Jx = torch.clamp(dphi_dx * mask, -1.5, 1.5)
        Jy = torch.clamp(dphi_dy * mask, -1.5, 1.5)
        return self._restore_dim(Jx, orig_dim), self._restore_dim(Jy, orig_dim)

    def project(self, u, v, wall_density):
        u_4d, orig_dim = self._ensure_4d(u)
        v_4d, _ = self._ensure_4d(v)
        
        block_mask = (wall_density > 0.4).float()
        
        # Soft partial-slip boundary dampening along walls rather than hard zeroing tangential flow
        u_4d = u_4d * (1.0 - block_mask * 0.8)
        v_4d = v_4d * (1.0 - block_mask * 0.8)
        self.w = self.w * (1.0 - block_mask * 0.8)
        
        u_pad = F.pad(u_4d, (1, 1, 1, 1), mode='replicate')
        v_pad = F.pad(v_4d, (1, 1, 1, 1), mode='replicate')
        div = 0.5 * (u_pad[..., 1:-1, 2:] - u_pad[..., 1:-1, :-2] + v_pad[..., 2:, 1:-1] - v_pad[..., :-2, 1:-1])
        
        p = torch.zeros_like(u_4d)
        for _ in range(8):
            p_pad = F.pad(p, (1, 1, 1, 1), mode='replicate')
            p = 0.25 * (p_pad[..., 1:-1, 2:] + p_pad[..., 1:-1, :-2] + p_pad[..., 2:, 1:-1] + p_pad[..., :-2, 1:-1] - div)
                    
        p_pad = F.pad(p, (1, 1, 1, 1), mode='replicate')
        u_4d -= 0.5 * (p_pad[..., 1:-1, 2:] - p_pad[..., 1:-1, :-2])
        v_4d -= 0.5 * (p_pad[..., 2:, 1:-1] - p_pad[..., :-2, 1:-1])
        return self._restore_dim(u_4d * (1.0 - block_mask * 0.8), orig_dim), self._restore_dim(v_4d * (1.0 - block_mask * 0.8), orig_dim)
