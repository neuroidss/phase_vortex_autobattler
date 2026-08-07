# camera.py
import math
import torch
import tactics_bci
from config import ARENA_WIDTH, HEIGHT, COMPUTE_RES, DEVICE

class Camera2D:
    """
    Affine 2D Camera Transformer for 3rd-Person Heading-Locked View.
    
    3rd-Person Rotation Rule:
    - Turning the avatar RIGHT (+tq / clockwise) rotates the camera with the avatar,
      causing the world/labyrinth on screen to sweep LEFT (counter-clockwise).
    - Turning the avatar LEFT (-tq / counter-clockwise) causes the world on screen
      to sweep RIGHT (clockwise).
    """
    def __init__(self, width=ARENA_WIDTH, height=HEIGHT):
        self.width = width
        self.height = height
        self.center_x = width // 2
        self.center_y = height // 2

    def get_transform(self, p_cx, p_cy, player_angle):
        mode = tactics_bci.CONTROL_ORIENTATION_MODE
        if mode == 0:
            c_a = 1.0
            s_a = 0.0
            norm_px = 0.0
            norm_py = 0.0
            scx, scy = int(p_cx), int(p_cy)
        else:
            cam_angle = player_angle + math.pi / 2.0
            c_a = math.cos(cam_angle)
            s_a = math.sin(cam_angle)
            norm_px = (p_cx / self.width) * 2.0 - 1.0
            norm_py = (p_cy / self.height) * 2.0 - 1.0
            scx, scy = self.center_x, self.center_y

        # Standard 2D Affine Transformation Matrix matching grid_sample
        M = torch.tensor([[[c_a, -s_a, norm_px], [s_a, c_a, norm_py]]], dtype=torch.float32, device=DEVICE)
        return M, c_a, s_a, scx, scy, mode

    def world_to_screen(self, wx, wy, p_cx, p_cy, c_a, s_a, mode):
        if mode == 0:
            return int(wx), int(wy)
        dx = wx - p_cx
        dy = wy - p_cy
        
        # Mathematically identical inverse projection matching PyTorch grid_sample
        rx = c_a * dx + s_a * dy
        ry = -s_a * dx + c_a * dy
        return int(self.center_x + rx), int(self.center_y + ry)
