# game_renderer.py
import pygame
import torch
import torch.nn.functional as F
import numpy as np
import math

from config import ARENA_WIDTH, HEIGHT, COMPUTE_RES, WIDTH, DEVICE
import tactics_bci
from tactics_bci import BCI_FEATURES, FEATURE_NAMES, bci_controller

class GameRenderer:
    """
    Unified Visual & UI Rendering Pipeline for Exocortex Arenas.
    Encapsulates PyTorch fluid tensor mapping, connectome links, 
    node rays, laser intents, and sidebar UI HUDs.
    """
    def __init__(self, screen):
        self.screen = screen
        self.font_med = pygame.font.SysFont("Consolas", 12, bold=True)
        self.font_small = pygame.font.SysFont("Consolas", 10)
        self.font_fps = pygame.font.SysFont("Consolas", 22, bold=True)
        self.font_win = pygame.font.SysFont("Consolas", 32, bold=True)

    def draw_scene(self, arena, camera):
        player_nodes = arena.node_pos[0]
        player_com = player_nodes.mean(dim=0)
        p_cx, p_cy = player_com[0].item(), player_com[1].item()
        player_angle = arena.actors[0].angle if len(arena.actors) > 0 else 0.0

        M, c_a, s_a, scx, scy, mode = camera.get_transform(p_cx, p_cy, player_angle)

        # --- 1. FLUID & PSI TENSOR GRID SAMPLING ---
        Amp = torch.sqrt(arena.psi[0, :, 0]**2 + arena.psi[0, :, 1]**2 + 1e-8)
        R = torch.clamp(Amp[1, 5:8].sum(dim=(0,1)) * 300.0, 0.0, 255.0)
        alpha_wave = Amp[:, 2].sum(dim=(0,1))
        beta_wave = Amp[0, 4].sum(dim=0) + Amp[0, 3].sum(dim=0)
        G = torch.clamp(beta_wave * 300.0 + alpha_wave * 400.0 + (torch.abs(arena.u[0, 0]) + torch.abs(arena.v[0, 0])) * 20.0, 0.0, 255.0)
        B = torch.clamp((Amp[1, 1].sum(dim=0) + Amp[0, 1].sum(dim=0)) * 450.0 + alpha_wave * 350.0, 0.0, 255.0)

        rgb_tensor = torch.stack([R, G, B], dim=0).to(torch.uint8)
        rgb_tensor[:, arena.static_walls[0, 0] > 0.5] = arena.wall_color
        rgb_4d = rgb_tensor.unsqueeze(0).float()

        grid = F.affine_grid(M, size=(1, 3, COMPUTE_RES, COMPUTE_RES), align_corners=True)
        rgb_sampled = F.grid_sample(rgb_4d, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        rgb_scaled = F.interpolate(rgb_sampled, size=(HEIGHT, ARENA_WIDTH), mode='bilinear', align_corners=False).squeeze(0).to(torch.uint8)

        surf_array = rgb_scaled.permute(2, 1, 0).cpu().numpy()
        self.screen.blit(pygame.surfarray.make_surface(surf_array), (0, 0))

        # --- 2. EXIT PORTAL (LABYRINTH MODE) ---
        if hasattr(arena, 'exit_pos'):
            ex_x, ex_y = arena.exit_pos[0].item(), arena.exit_pos[1].item()
            sx, sy = camera.world_to_screen(ex_x, ex_y, p_cx, p_cy, c_a, s_a, mode)
            pygame.draw.circle(self.screen, (0, 255, 102), (sx, sy), 22)
            pygame.draw.circle(self.screen, (255, 255, 255), (sx, sy), 8)

        # --- 3. SOFTBODY ACTORS & CONNECTOME LINKS ---
        pos_cpu = np.nan_to_num(arena.node_pos.cpu().numpy(), nan=400.0)
        edge_intact_cpu = arena.edge_intact.cpu().numpy()
        edge_ciplv_cpu = bci_controller.edge_ciPLV_120.cpu().numpy() if hasattr(bci_controller, 'edge_ciPLV_120') else np.zeros(120)

        for i, act in enumerate(arena.actors):
            if act.is_dead: continue
            intact = edge_intact_cpu[i]
            for e in range(120):
                if intact[e]:
                    i_n, j_n = arena.edge_i_cpu[e], arena.edge_j_cpu[e]
                    p1 = camera.world_to_screen(pos_cpu[i, i_n, 0], pos_cpu[i, i_n, 1], p_cx, p_cy, c_a, s_a, mode)
                    p2 = camera.world_to_screen(pos_cpu[i, j_n, 0], pos_cpu[i, j_n, 1], p_cx, p_cy, c_a, s_a, mode)

                    if i == 0:
                        c_val = edge_ciplv_cpu[e]
                        width_val = max(1, int(1 + abs(c_val) * 4))
                        if c_val > 0.1:
                            link_col = (0, int(200 + c_val * 55), 255)
                        elif c_val < -0.1:
                            link_col = (255, int(100 * abs(c_val)), 50)
                        else:
                            is_inner_link = (i_n in [2, 5, 10, 13]) or (j_n in [2, 5, 10, 13])
                            link_col = bci_controller.inner_color if is_inner_link else bci_controller.outer_color
                        pygame.draw.line(self.screen, link_col, p1, p2, width_val)
                    else:
                        pygame.draw.line(self.screen, act.color, p1, p2, 1)

            for n in range(16):
                pn = camera.world_to_screen(pos_cpu[i, n, 0], pos_cpu[i, n, 1], p_cx, p_cy, c_a, s_a, mode)
                if i == 0:
                    n_col = bci_controller.inner_color if n in [2, 5, 10, 13] else bci_controller.outer_color
                else:
                    n_col = (255, 220, 50) if n in [2, 5, 10, 13] else act.color
                pygame.draw.circle(self.screen, n_col, pn, 4)

        # --- 4. RAW UNFILTERED BCI INTENT LASER ARROW ---
        laser_col = bci_controller.inner_color
        pygame.draw.circle(self.screen, (0, 255, 230), (scx, scy), 14)
        pygame.draw.circle(self.screen, (255, 255, 255), (scx, scy), 5)

        if bci_controller.ghost_magnitude > 0.001:
            laser_len = min(90.0, max(35.0, bci_controller.ghost_magnitude * 40.0))
            l_world_x = p_cx + math.cos(bci_controller.ghost_angle) * laser_len
            l_world_y = p_cy + math.sin(bci_controller.ghost_angle) * laser_len
            lx_scr, ly_scr = camera.world_to_screen(l_world_x, l_world_y, p_cx, p_cy, c_a, s_a, mode)
            pygame.draw.line(self.screen, laser_col, (scx, scy), (lx_scr, ly_scr), 4)
            pygame.draw.circle(self.screen, laser_col, (lx_scr, ly_scr), 7)
            pygame.draw.circle(self.screen, (255, 255, 255), (lx_scr, ly_scr), 3)

        # --- 5. FLOATING AVATAR NEUROFEEDBACK OVERLAY ---
        if BCI_FEATURES.get("l", False) or BCI_FEATURES.get("v", False):
            hud_dir = bci_controller.avatar_hud_dir
            hud_pct = bci_controller.avatar_hud_sim_pct
            is_locked = bci_controller.live_is_locked
            best_dir = bci_controller.global_best_dir
            best_pct = bci_controller.global_best_sim_pct
            
            hud_color = (0, 255, 100) if is_locked else (255, 50, 50)
            status_tag = "LOCK" if is_locked else "SEEK"
            
            # Draw primary floating HUD text directly above avatar
            txt_main = self.font_med.render(f"{hud_dir}: {hud_pct:.0f}% [{status_tag}]", True, hud_color)
            self.screen.blit(txt_main, (scx - txt_main.get_width() // 2, scy - 38))
            
            # Draw global best matched pattern prediction directly below avatar
            txt_match = self.font_small.render(f"Match: {best_dir} ({best_pct:.0f}%)", True, (0, 255, 200))
            self.screen.blit(txt_match, (scx - txt_match.get_width() // 2, scy + 22))

    def draw_ui(self, arena, camera, clock, input_status_str, active_location, input_manager):
        status_color = bci_controller.inner_color
        mode_str = bci_controller.state_label
        orient_str = "SCREEN 2D" if tactics_bci.CONTROL_ORIENTATION_MODE == 0 else "HEADING-LOCKED"
        confirm_str = "AUTO" if input_manager.auto_confirm_mode else "MANUAL (L2/R2)"

        gp_status = f"[{orient_str}] | {mode_str} | CFG: [{confirm_str}] | {input_status_str}"

        overlay_surf = pygame.Surface((ARENA_WIDTH - 20, 36), pygame.SRCALPHA)
        overlay_surf.fill((0, 0, 0, 220))
        self.screen.blit(overlay_surf, (10, 10))
        pygame.draw.rect(self.screen, status_color, (10, 10, ARENA_WIDTH - 20, 36), 1)
        self.screen.blit(self.font_med.render(gp_status, True, status_color), (18, 18))

        sidebar_x = ARENA_WIDTH
        pygame.draw.rect(self.screen, (15, 12, 22), pygame.Rect(sidebar_x, 0, WIDTH - ARENA_WIDTH, HEIGHT))
        pygame.draw.line(self.screen, (0, 255, 200), (sidebar_x, 0), (sidebar_x, HEIGHT), 2)

        current_fps = int(clock.get_fps())
        self.screen.blit(self.font_fps.render(f"REALTIME FPS: {current_fps}", True, (0, 255, 100)), (sidebar_x + 15, 10))
        self.screen.blit(self.font_small.render(f"LOCATION: [{active_location.upper()}]", True, (255, 220, 0)), (sidebar_x + 15, 35))

        pac_val = bci_controller.pac_ratio
        smr_val = bci_controller.smr_ratio
        ent_val = bci_controller.phase_entropy
        vis_val = bci_controller.fluid_viscosity
        tq_val  = bci_controller.last_tq
        p_angle_deg = math.degrees(arena.actors[0].angle) if len(arena.actors) > 0 else 0.0

        self.screen.blit(self.font_small.render(f"PAC (Gamma/Theta) : {pac_val:.2f}", True, (0, 255, 200)), (sidebar_x + 15, 55))
        self.screen.blit(self.font_small.render(f"SMR Focus Ratio   : {smr_val:.2f}", True, (255, 215, 0)), (sidebar_x + 15, 70))
        self.screen.blit(self.font_small.render(f"Phase Entropy (H) : {ent_val:.2f}", True, (255, 100, 200)), (sidebar_x + 15, 85))
        self.screen.blit(self.font_small.render(f"Fluid Viscosity   : x{vis_val:.1f}", True, (100, 200, 255)), (sidebar_x + 15, 100))
        self.screen.blit(self.font_small.render(f"Avatar Angle     : {p_angle_deg:+.1f}°", True, (255, 255, 100)), (sidebar_x + 15, 115))
        self.screen.blit(self.font_small.render(f"Torque Output    : {tq_val:+.3f}", True, (255, 150, 255)), (sidebar_x + 15, 130))

        self.screen.blit(self.font_med.render("--- COMPOSABLE BCI LAYERS ---", True, (0, 255, 200)), (sidebar_x + 15, 150))

        y_offset = 165
        self.screen.blit(self.font_small.render("[0] CLEAR ALL (RAW BETA DRIVE)", True, (150, 150, 150)), (sidebar_x + 15, y_offset))
        for feat_idx in range(1, 10):
            y_offset += 14
            is_on = BCI_FEATURES[feat_idx]
            col = (0, 255, 100) if is_on else (100, 100, 100)
            status = "[ON] " if is_on else "[OFF]"
            self.screen.blit(self.font_small.render(f"{status} {FEATURE_NAMES[feat_idx]}", True, col), (sidebar_x + 15, y_offset))

        for extra_key in ["p", "k", "u", "v", "n", "l", "dry_mode"]:
            y_offset += 14
            is_on_extra = BCI_FEATURES.get(extra_key, False)
            col_extra = (0, 255, 100) if is_on_extra else (100, 100, 100)
            stat_extra = "[ON] " if is_on_extra else "[OFF]"
            self.screen.blit(self.font_small.render(f"{stat_extra} {FEATURE_NAMES[extra_key]}", True, col_extra), (sidebar_x + 15, y_offset))

        # --- LIVE LEARNING DEBUG HUD ---
        if BCI_FEATURES.get("l", False):
            y_offset += 25
            self.screen.blit(self.font_med.render("--- LIVE-LEARNING DEBUG ---", True, (255, 100, 0)), (sidebar_x + 15, y_offset))
            y_offset += 15
            dir_str = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"][bci_controller.debug_ll_bin]
            self.screen.blit(self.font_small.render(f"Target Intent Dir : {dir_str} [{bci_controller.debug_ll_bin}]", True, (255, 255, 100)), (sidebar_x + 15, y_offset))
            y_offset += 15
            self.screen.blit(self.font_small.render(f"Global Best Match : {bci_controller.global_best_dir} ({bci_controller.global_best_sim_pct:.1f}%)", True, (0, 255, 200)), (sidebar_x + 15, y_offset))
            y_offset += 15
            visits = bci_controller.learned_visits[bci_controller.debug_ll_bin].item()
            visit_col = (0, 255, 0) if visits >= 1.0 else (255, 100, 100)
            self.screen.blit(self.font_small.render(f"Anchor Visits     : {visits:.0f}", True, visit_col), (sidebar_x + 15, y_offset))
            y_offset += 15
            sim_col = (0, 255, 0) if bci_controller.live_is_locked else (255, 100, 100)
            self.screen.blit(self.font_small.render(f"Intent Alignment  : {bci_controller.avatar_hud_sim_pct:.1f}%", True, sim_col), (sidebar_x + 15, y_offset))
            y_offset += 15
            lock_str = "LOCKED [MOVING]" if bci_controller.live_is_locked else "SEEKING [FROZEN]"
            self.screen.blit(self.font_med.render(f"STATUS: {lock_str}", True, sim_col), (sidebar_x + 15, y_offset))

        # --- BLOCKCHAIN DEBUG HUD ---
        elif BCI_FEATURES.get("v", False):
            y_offset += 25
            self.screen.blit(self.font_med.render("--- BLOCKCHAIN DEBUG ---", True, (0, 255, 120)), (sidebar_x + 15, y_offset))
            y_offset += 15
            self.screen.blit(self.font_small.render(f"Spatial Shift Mag (Plan): {bci_controller.debug_sim_pf:.3f}", True, (200, 200, 200)), (sidebar_x + 15, y_offset))
            y_offset += 15
            self.screen.blit(self.font_small.render(f"Directional Match (Align): {bci_controller.debug_sim_fb:+.3f}", True, (200, 200, 200)), (sidebar_x + 15, y_offset))
            y_offset += 15
            self.screen.blit(self.font_small.render(f"Diff Score (Orthogonal): {bci_controller.debug_diff:.3f}", True, (255, 255, 100)), (sidebar_x + 15, y_offset))
            y_offset += 15
            self.screen.blit(self.font_small.render(f"Align Score (Beta): {bci_controller.debug_align:.3f}", True, (255, 255, 100)), (sidebar_x + 15, y_offset))
            y_offset += 20
            val_col = (0, 255, 0) if bci_controller.live_is_locked else (255, 50, 50)
            lock_str = "LOCKED [MOVING]" if bci_controller.live_is_locked else "FROZEN [RED]"
            self.screen.blit(self.font_med.render(f"STATUS: {lock_str}", True, val_col), (sidebar_x + 15, y_offset))

        self.screen.blit(self.font_med.render("--- CONTROLS ---", True, (0, 255, 200)), (sidebar_x + 15, 560))
        self.screen.blit(self.font_small.render("Press [M]: Load Labyrinth", True, (255, 255, 0)), (sidebar_x + 15, 575))
        self.screen.blit(self.font_small.render("Press [B]: Load Boss Arena", True, (255, 255, 0)), (sidebar_x + 15, 590))
        self.screen.blit(self.font_small.render("Press [C]: Toggle Camera Mode", True, (255, 220, 0)), (sidebar_x + 15, 605))
        self.screen.blit(self.font_small.render("Press [P/F1]: Adaptive Kappa PAC", True, (0, 255, 180)), (sidebar_x + 15, 620))
        self.screen.blit(self.font_small.render("Press [K/F2]: Preferred Phase PAC", True, (0, 255, 180)), (sidebar_x + 15, 635))
        self.screen.blit(self.font_small.render("Press [U/F3]: KL Modulation Gain", True, (0, 255, 180)), (sidebar_x + 15, 650))
        self.screen.blit(self.font_small.render("Press [V/F5]: Spatial Blockchain", True, (0, 255, 180)), (sidebar_x + 15, 665))
        self.screen.blit(self.font_small.render("Press [N/F6]: Sigma Level (1 / 3)", True, (0, 255, 180)), (sidebar_x + 15, 680))
        self.screen.blit(self.font_small.render("Press [L/F7]: Live-Learning Anchor", True, (0, 255, 180)), (sidebar_x + 15, 695))
        self.screen.blit(self.font_small.render("Press [F/F4]: Dry Kinematics Mode", True, (255, 220, 0)), (sidebar_x + 15, 710))

        if arena.winner is not None:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 180))
            self.screen.blit(overlay, (0, 0))
            res_text = self.font_win.render(f"{arena.winner}", True, (0, 255, 180))
            self.screen.blit(res_text, (WIDTH // 2 - res_text.get_width()//2, HEIGHT // 2 - 40))
