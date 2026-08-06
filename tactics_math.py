import torch
import torch.nn.functional as F
from config import DEVICE, COMPUTE_RES, L_SUP, L_DEEP, B_HGAM, B_THETA

# 6 Base Classes for AI Bot Actors.
WEAPON_SIG = torch.tensor([
    [120.0, 60.0,   1.0, 0.0, 1.0, 0.0,    0.0],   # 0: Sword
    [10.0,  350.0,  0.9, 0.0, 1.0, 0.0,    0.0],   # 1: Bow
    [0.0,   500.0,  1.8, 0.0, 1.0, 0.0,    0.0],   # 2: Magic
    [90.0,  0.0,    0.2, 1.8, 0.15, 0.0,   0.0],   # 3: Shield
    [40.0,  40.0,   0.0, 1.2, 1.0, 0.0,    1.5],   # 4: Heal 
    [80.0,  180.0,  1.1, 0.0, 1.0, -280.0, 0.0]    # 5: Shuriken
], device=DEVICE)

DX_STENCIL = torch.tensor([-2, -1, 0, 1, 2] * 5, device=DEVICE, dtype=torch.float32)
DY_STENCIL = torch.tensor([-2]*5 + [-1]*5 + [0]*5 + [1]*5 + [2]*5, device=DEVICE, dtype=torch.float32)
FLAT_STENCIL_OFFSETS = (DY_STENCIL * COMPUTE_RES + DX_STENCIL).long() 
STENCIL_GAUSS_WEIGHTS = torch.exp(-(DX_STENCIL**2 + DY_STENCIL**2) / 2.5)
STENCIL_GAUSS_WEIGHTS /= STENCIL_GAUSS_WEIGHTS.sum()

def get_global_gradients(psi):
    """ Fast batched GPU calculation of physical gradients across the arena. """
    Amp = torch.sqrt(psi[0, :, 0]**2 + psi[0, :, 1]**2 + 1e-8)
    
    gamma_t0 = Amp[L_SUP, B_HGAM, 0].reshape(1, 1, COMPUTE_RES, COMPUTE_RES)
    gamma_t1 = Amp[L_SUP, B_HGAM, 1].reshape(1, 1, COMPUTE_RES, COMPUTE_RES)
    theta_t0 = Amp[L_DEEP, B_THETA, 0].reshape(1, 1, COMPUTE_RES, COMPUTE_RES)
    theta_t1 = Amp[L_DEEP, B_THETA, 1].reshape(1, 1, COMPUTE_RES, COMPUTE_RES)

    def blur(f):
        for _ in range(2): f = F.avg_pool2d(f, kernel_size=9, stride=1, padding=4)
        return f

    def get_grad(f):
        pad = F.pad(f, (1, 1, 1, 1), mode='replicate')
        gx = 0.5 * (pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2])
        gy = 0.5 * (pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1])
        mag = torch.sqrt(gx**2 + gy**2) + 1e-5
        return gx / mag, gy / mag

    gx_g0, gy_g0 = get_grad(blur(gamma_t0))
    gx_g1, gy_g1 = get_grad(blur(gamma_t1))
    gx_t0, gy_t0 = get_grad(blur(theta_t0))
    gx_t1, gy_t1 = get_grad(blur(theta_t1))
    
    return gx_g0, gy_g0, gx_g1, gy_g1, gx_t0, gy_t0, gx_t1, gy_t1
