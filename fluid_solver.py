import torch
import torch.nn.functional as F
import math

class SafeComplexLaminarFluidSolver:
    def __init__(self, res, device):
        self.res = res
        self.device = device
        y, x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, res, device=device),
            torch.linspace(-1.0, 1.0, res, device=device), indexing='ij'
        )
        self.grid_x, self.grid_y = x, y

    def _ensure_4d(self, tensor):
        orig_dim = tensor.dim()
        if orig_dim == 2: return tensor.unsqueeze(0).unsqueeze(0), orig_dim
        elif orig_dim == 3: return tensor.unsqueeze(0), orig_dim
        return tensor, orig_dim

    def _restore_dim(self, tensor, orig_dim):
        if orig_dim == 2: return tensor.squeeze(0).squeeze(0)
        elif orig_dim == 3: return tensor.squeeze(0)
        return tensor

    def advect(self, field, u, v, dt):
        field_4d, orig_dim = self._ensure_4d(field)
        u_4d, _ = self._ensure_4d(u)
        v_4d, _ = self._ensure_4d(v)
        
        dx = u_4d[0, 0] * (dt * 2.0 / self.res)
        dy = v_4d[0, 0] * (dt * 2.0 / self.res)
        sampling_grid = torch.stack([self.grid_x - dx, self.grid_y - dy], dim=-1).unsqueeze(0)
        sampling_grid = torch.clamp(sampling_grid, -1.0, 1.0)
        res = F.grid_sample(field_4d, sampling_grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        return self._restore_dim(res, orig_dim)

    def compute_laplacian(self, field):
        field_4d, orig_dim = self._ensure_4d(field)
        pad = F.pad(field_4d, (1, 1, 1, 1), mode='replicate')
        lap = (pad[..., 1:-1, 2:] + pad[..., 1:-1, :-2] +
               pad[..., 2:, 1:-1] + pad[..., :-2, 1:-1] - 4.0 * field_4d)
        return self._restore_dim(lap, orig_dim)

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
        u_4d = u_4d * (1.0 - block_mask)
        v_4d = v_4d * (1.0 - block_mask)
        
        u_pad = F.pad(u_4d, (1, 1, 1, 1), mode='replicate')
        v_pad = F.pad(v_4d, (1, 1, 1, 1), mode='replicate')
        div = 0.5 * (u_pad[..., 1:-1, 2:] - u_pad[..., 1:-1, :-2] + v_pad[..., 2:, 1:-1] - v_pad[..., :-2, 1:-1])
        
        p = torch.zeros_like(u_4d)
        for _ in range(10):
            p_pad = F.pad(p, (1, 1, 1, 1), mode='replicate')
            p = 0.25 * (p_pad[..., 1:-1, 2:] + p_pad[..., 1:-1, :-2] + p_pad[..., 2:, 1:-1] + p_pad[..., :-2, 1:-1] - div)
                    
        p_pad = F.pad(p, (1, 1, 1, 1), mode='replicate')
        u_4d -= 0.5 * (p_pad[..., 1:-1, 2:] - p_pad[..., 1:-1, :-2])
        v_4d -= 0.5 * (p_pad[..., 2:, 1:-1] - p_pad[..., :-2, 1:-1])
        return self._restore_dim(u_4d * (1.0 - block_mask), orig_dim), self._restore_dim(v_4d * (1.0 - block_mask), orig_dim)
