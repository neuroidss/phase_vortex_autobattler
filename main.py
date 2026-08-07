# main.py
import sys
import time
import torch
import torch.nn.functional as F
import numpy as np
import math

from config import (
    WIDTH, HEIGHT, ARENA_WIDTH, COMPUTE_RES, TOURNAMENT_SEED, 
    COMBAT_BALANCE_CONFIG, WEAPON_CONFIGS, HEADLESS_MODE, CLI_INPUT_MODE,
    AUTO_ROTATE_CAMERA, CAMERA_TRACK_PLAYER, CAMERA_ZOOM, AI_ASSIST_DEFAULT, DEVICE
)
from boss_arena import BossFightArena, IDEAL_SHAPE
from maze_arena import MazeArena
from input_manager import UnifiedInputManager
from progression import GachaProgressionSystem

import tactics_bci
from tactics_bci import (
    BCI_MODE_NAMES, CONTROL_ORIENTATION_MODE,
    set_bci_mode, cycle_bci_mode, toggle_control_orientation_mode, bci_controller
)

try:
    from neuro_driver import RealNeuroDriver
    from symbiotic_engine import SymbioticEngineGPU
    HAS_NEURO = True
except ImportError:
    HAS_NEURO = False


def main_gui():
    import pygame

    pygame.init()
    pygame.font.init()
    pygame.joystick.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("EXOCORTEX: PARALLEL LABYRINTH & ARENA LOCATIONS")
    clock = pygame.time.Clock()
    
    font_large = pygame.font.SysFont("Consolas", 16, bold=True)
    font_med = pygame.font.SysFont("Consolas", 12, bold=True)
    font_small = pygame.font.SysFont("Consolas", 10)
    font_fps = pygame.font.SysFont("Consolas", 22, bold=True)

    input_manager = UnifiedInputManager(WIDTH, HEIGHT)
    active_input_source = "gamepad"

    if HAS_NEURO:
        driver = RealNeuroDriver()
        driver.start_lsl_scanning_thread()
        driver.start_ble_scanning_thread()
        neuro_engine = SymbioticEngineGPU(device_name='cuda')
        print("[HW-INIT] FreeEEG16 Drivers loaded successfully!")

    progression = GachaProgressionSystem()
    active_squad = progression.select_optimal_squad(None)

    active_location = 'labyrinth'
    maze_seed_offset = 0

    def load_location_scene(location_name):
        if location_name == 'labyrinth':
            return MazeArena(master_seed=TOURNAMENT_SEED + maze_seed_offset, current_stage=progression.current_stage)
        else:
            return BossFightArena(master_seed=TOURNAMENT_SEED, current_stage=progression.current_stage, ally_squad_configs=active_squad)

    arena = load_location_scene(active_location)
    
    running = True
    last_time = time.time()

    while running:
        dt = min(0.032, time.time() - last_time)
        last_time = time.time()
        
        joysticks = [pygame.joystick.Joystick(i) for i in range(pygame.joystick.get_count())]
        for j in joysticks:
            if not j.get_init():
                j.init()

        progression.tick_passive_resources(dt)

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE): 
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r: 
                    arena = load_location_scene(active_location)
                elif event.key == pygame.K_m:
                    active_location = 'labyrinth'
                    arena = load_location_scene(active_location)
                elif event.key == pygame.K_b:
                    active_location = 'arena'
                    arena = load_location_scene(active_location)
                elif event.key == pygame.K_c or event.key == pygame.K_4:
                    toggle_control_orientation_mode()
                elif event.key == pygame.K_g or event.key == pygame.K_TAB:
                    active_input_source = "eeg" if active_input_source == "gamepad" else "gamepad"
                    print(f"[INPUT SOURCE] Switched to: {active_input_source.upper()}")
                elif event.key == pygame.K_t:
                    input_manager.auto_confirm_mode = not input_manager.auto_confirm_mode
                    print(f"[INPUT] BCI AUTO-CONFIRM MODE: {'ON (Smart)' if input_manager.auto_confirm_mode else 'OFF (Trigger Only)'}")
                elif event.key in [pygame.K_0, pygame.K_KP0]: set_bci_mode(0)
                elif event.key in [pygame.K_1, pygame.K_KP1]: set_bci_mode(1)
                elif event.key in [pygame.K_2, pygame.K_KP2]: set_bci_mode(2)
                elif event.key in [pygame.K_3, pygame.K_KP3]: set_bci_mode(3)
                elif event.key in [pygame.K_4, pygame.K_KP4]: set_bci_mode(4)
                elif event.key in [pygame.K_5, pygame.K_KP5]: set_bci_mode(5)
                elif event.key in [pygame.K_6, pygame.K_KP6]: set_bci_mode(6)
                elif event.key in [pygame.K_7, pygame.K_KP7]: set_bci_mode(7)
                elif event.key in [pygame.K_8, pygame.K_KP8]: set_bci_mode(8)
                elif event.key in [pygame.K_9, pygame.K_KP9]: set_bci_mode(9)
                elif event.key == pygame.K_k: cycle_bci_mode()

        eeg_c0_spectrum, eeg_freqs = None, None

        if active_input_source == "gamepad":
            vx, vy, alch_freq = input_manager.process_analog_axes(joysticks, dt)
            eeg_c0_spectrum, eeg_freqs = input_manager.generate_spectrum_from_axes(vx, vy, alch_freq)
            input_status_str = f"INPUT: [GAMEPAD] | LX:{vx:+.2f} LY:{vy:+.2f}"
        else:
            input_status_str = "INPUT: [REAL EEG / BLE HEADSET]"
            is_eeg_active = HAS_NEURO
            active_slots = [i for i in range(5) if driver.workers[i].is_connected or any(v == i for v in driver.lsl_inlets.values())] if is_eeg_active else []

            if is_eeg_active and active_slots:
                for slot_idx in active_slots:
                    q = driver.queues[slot_idx]
                    q_len = len(q)
                    if q_len > 0:
                        samples = [q.popleft() for _ in range(q_len)]
                        new_data = torch.tensor(samples, dtype=torch.float32).T
                        if len(samples) >= 500:
                            neuro_engine.pinned_cpu_buffer[slot_idx*16:(slot_idx+1)*16, :] = new_data[:, -500:]
                        else:
                            K = len(samples)
                            neuro_engine.pinned_cpu_buffer[slot_idx*16:(slot_idx+1)*16, :-K] = neuro_engine.pinned_cpu_buffer[slot_idx*16:(slot_idx+1)*16, K:].clone()
                            neuro_engine.pinned_cpu_buffer[slot_idx*16:(slot_idx+1)*16, -K:] = new_data
                
                c0_spec, freqs, _, _, _ = neuro_engine.get_predictive_ciplv(len(active_slots) * 16, 0.0)
                eeg_c0_spectrum = c0_spec[:16, :16, :]
                eeg_freqs = freqs

        arena.step(dt, eeg_c0_spectrum, eeg_freqs, ai_assist=False)

        if arena.winner is not None and arena.transition_timer <= 0.0:
            if active_location == 'labyrinth':
                progression.resources += 500.0
                maze_seed_offset += 1
                arena = load_location_scene('labyrinth')
            elif active_location == 'arena':
                if "Alliance" in arena.winner:
                    progression.on_stage_cleared()
                else:
                    progression.on_stage_failed()
                active_squad = progression.select_optimal_squad(None)
                arena = load_location_scene('arena')

        player_nodes = arena.node_pos[0]
        player_com = player_nodes.mean(dim=0)
        p_cx, p_cy = player_com[0].item(), player_com[1].item()
        player_angle = arena.actors[0].angle if len(arena.actors) > 0 else 0.0

        center_x, center_y = ARENA_WIDTH // 2, HEIGHT // 2

        if CONTROL_ORIENTATION_MODE == 0:
            c_a = 1.0
            s_a = 0.0
            norm_px = 0.0
            norm_py = 0.0
            
            def world_to_screen(wx, wy):
                return int(wx), int(wy)

            scx, scy = int(p_cx), int(p_cy)
        else:
            c_a = math.cos(player_angle)
            s_a = math.sin(player_angle)
            norm_px = (p_cx / ARENA_WIDTH) * 2.0 - 1.0
            norm_py = (p_cy / HEIGHT) * 2.0 - 1.0

            def world_to_screen(wx, wy):
                dx = wx - p_cx
                dy = wy - p_cy
                rx = dx * c_a + dy * s_a
                ry = -dx * s_a + dy * c_a
                return int(center_x + rx), int(center_y + ry)

            scx, scy = center_x, center_y

        Amp = torch.sqrt(arena.psi[0, :, 0]**2 + arena.psi[0, :, 1]**2 + 1e-8)
        R = torch.clamp(Amp[1, 5:8].sum(dim=(0,1)) * 300.0, 0.0, 255.0)
        alpha_wave = Amp[:, 2].sum(dim=(0,1))
        beta_wave = Amp[0, 4].sum(dim=0) + Amp[0, 3].sum(dim=0)
        G = torch.clamp(beta_wave * 300.0 + alpha_wave * 400.0 + (torch.abs(arena.u[0, 0]) + torch.abs(arena.v[0, 0])) * 20.0, 0.0, 255.0)
        B = torch.clamp((Amp[1, 1].sum(dim=0) + Amp[0, 1].sum(dim=0)) * 450.0 + alpha_wave * 350.0, 0.0, 255.0)

        rgb_tensor = torch.stack([R, G, B], dim=0).to(torch.uint8)
        rgb_tensor[:, arena.static_walls[0, 0] > 0.5] = arena.wall_color
        rgb_4d = rgb_tensor.unsqueeze(0).float()

        M = torch.tensor([[[c_a, -s_a, norm_px], [s_a, c_a, norm_py]]], dtype=torch.float32, device=DEVICE)
        grid = F.affine_grid(M, size=(1, 3, COMPUTE_RES, COMPUTE_RES), align_corners=True)
        rgb_sampled = F.grid_sample(rgb_4d, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        rgb_scaled = F.interpolate(rgb_sampled, size=(HEIGHT, ARENA_WIDTH), mode='bilinear', align_corners=False).squeeze(0).to(torch.uint8)
        
        surf_array = rgb_scaled.permute(2, 1, 0).cpu().numpy()
        screen.blit(pygame.surfarray.make_surface(surf_array), (0, 0))

        if active_location == 'labyrinth' and hasattr(arena, 'exit_pos'):
            ex_x, ex_y = arena.exit_pos[0].item(), arena.exit_pos[1].item()
            sx, sy = world_to_screen(ex_x, ex_y)
            pygame.draw.circle(screen, (0, 255, 102), (sx, sy), 22)
            pygame.draw.circle(screen, (255, 255, 255), (sx, sy), 8)

        pos_cpu = np.nan_to_num(arena.node_pos.cpu().numpy(), nan=400.0)
        edge_intact_cpu = arena.edge_intact.cpu().numpy()

        edge_ciplv_cpu = bci_controller.edge_ciPLV_120.cpu().numpy() if hasattr(bci_controller, 'edge_ciPLV_120') else np.zeros(120)

        for i, act in enumerate(arena.actors):
            if act.is_dead: continue
            intact = edge_intact_cpu[i]
            for e in range(120):
                if intact[e]:
                    i_n, j_n = arena.edge_i_cpu[e], arena.edge_j_cpu[e]
                    p1 = world_to_screen(pos_cpu[i, i_n, 0], pos_cpu[i, i_n, 1])
                    p2 = world_to_screen(pos_cpu[i, j_n, 0], pos_cpu[i, j_n, 1])
                    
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
                        pygame.draw.line(screen, link_col, p1, p2, width_val)
                    else:
                        pygame.draw.line(screen, act.color, p1, p2, 1)
                        
            for n in range(16):
                pn = world_to_screen(pos_cpu[i, n, 0], pos_cpu[i, n, 1])
                if i == 0:
                    n_col = bci_controller.inner_color if n in [2, 5, 10, 13] else bci_controller.outer_color
                else:
                    n_col = (255, 220, 50) if n in [2, 5, 10, 13] else act.color
                pygame.draw.circle(screen, n_col, pn, 4)

        # === 16-NODE TENSOR CLOUD / STARBURST RENDERING ===
        is_veto = getattr(arena, 'is_veto_active', False)
        laser_col = (255, 50, 50) if is_veto else (255, 220, 50)

        p_radius = 14
        pygame.draw.circle(screen, (0, 255, 230), (scx, scy), p_radius)
        pygame.draw.circle(screen, (255, 255, 255), (scx, scy), 5)

        current_mode_val = tactics_bci.CURRENT_BCI_MODE
        if current_mode_val in [7, 8, 9] and hasattr(bci_controller, 'node_forces_16_x'):
            n_fx = bci_controller.node_forces_16_x.cpu().numpy()
            n_fy = bci_controller.node_forces_16_y.cpu().numpy()
            for n_idx in range(16):
                pn = world_to_screen(pos_cpu[0, n_idx, 0], pos_cpu[0, n_idx, 1])
                ray_len = math.hypot(n_fx[n_idx], n_fy[n_idx]) * 35.0
                if ray_len > 1.0:
                    r_angle = math.atan2(n_fy[n_idx], n_fx[n_idx])
                    ray_end_x = pn[0] + math.cos(r_angle) * min(45.0, ray_len)
                    ray_end_y = pn[1] + math.sin(r_angle) * min(45.0, ray_len)
                    pygame.draw.line(screen, (0, 255, 255), pn, (int(ray_end_x), int(ray_end_y)), 2)
                    pygame.draw.circle(screen, (0, 255, 255), (int(ray_end_x), int(ray_end_y)), 3)
        else:
            laser_len = 70.0
            laser_end_x = scx + math.cos(arena.ghost_angle) * laser_len
            laser_end_y = scy + math.sin(arena.ghost_angle) * laser_len
            pygame.draw.line(screen, laser_col, (scx, scy), (int(laser_end_x), int(laser_end_y)), 3)
            pygame.draw.circle(screen, laser_col, (int(laser_end_x), int(laser_end_y)), 6)

        status_color = (255, 50, 50) if is_veto else (0, 255, 200)
        mode_str = BCI_MODE_NAMES.get(current_mode_val, "UNKNOWN")
        orient_str = "SCREEN 2D" if CONTROL_ORIENTATION_MODE == 0 else "SLIME UP"
        confirm_str = "AUTO" if input_manager.auto_confirm_mode else "MANUAL (L2/R2)"
        
        gp_status = f"MODE: [{orient_str}] | {mode_str} | CFG: [{confirm_str}] | {input_status_str}"

        overlay_surf = pygame.Surface((ARENA_WIDTH - 20, 36), pygame.SRCALPHA)
        overlay_surf.fill((0, 0, 0, 220))
        screen.blit(overlay_surf, (10, 10))
        pygame.draw.rect(screen, status_color, (10, 10, ARENA_WIDTH - 20, 36), 1)
        screen.blit(font_med.render(gp_status, True, status_color), (18, 18))

        sidebar_x = ARENA_WIDTH
        pygame.draw.rect(screen, (15, 12, 22), pygame.Rect(sidebar_x, 0, WIDTH - ARENA_WIDTH, HEIGHT))
        pygame.draw.line(screen, (0, 255, 200), (sidebar_x, 0), (sidebar_x, HEIGHT), 2)

        current_fps = int(clock.get_fps())
        screen.blit(font_fps.render(f"REALTIME FPS: {current_fps}", True, (0, 255, 100)), (sidebar_x + 15, 10))
        screen.blit(font_small.render(f"LOCATION: [{active_location.upper()}]", True, (255, 220, 0)), (sidebar_x + 15, 35))

        pac_val = bci_controller.pac_ratio
        smr_val = bci_controller.smr_ratio
        ent_val = bci_controller.phase_entropy
        vis_val = bci_controller.fluid_viscosity
        screen.blit(font_small.render(f"PAC (Gamma/Theta) : {pac_val:.2f}", True, (0, 255, 200)), (sidebar_x + 15, 55))
        screen.blit(font_small.render(f"SMR Focus Ratio   : {smr_val:.2f}", True, (255, 215, 0)), (sidebar_x + 15, 70))
        screen.blit(font_small.render(f"Phase Entropy (H) : {ent_val:.2f}", True, (255, 100, 200)), (sidebar_x + 15, 85))
        screen.blit(font_small.render(f"Fluid Viscosity   : x{vis_val:.1f}", True, (100, 200, 255)), (sidebar_x + 15, 100))

        screen.blit(font_med.render("--- CONTROLS ---", True, (0, 255, 200)), (sidebar_x + 15, 120))
        screen.blit(font_small.render("Press [M] to Load Labyrinth", True, (255, 255, 0)), (sidebar_x + 15, 135))
        screen.blit(font_small.render("Press [B] to Load Boss Arena", True, (255, 255, 0)), (sidebar_x + 15, 150))
        screen.blit(font_small.render("Press [C] or [4]: Toggle Camera Mode", True, (255, 220, 0)), (sidebar_x + 15, 165))
        screen.blit(font_small.render("Press [T]: Toggle BCI Confirm (Auto/Trigger)", True, (255, 100, 255)), (sidebar_x + 15, 180))
        screen.blit(font_small.render("Press [G] or [TAB]: Toggle Gamepad / EEG", True, (255, 255, 255)), (sidebar_x + 15, 195))
        
        screen.blit(font_med.render("--- BCI EXPERIMENTAL LEVELS ---", True, (0, 255, 200)), (sidebar_x + 15, 215))
        for lvl_i in range(10):
            col = (255, 220, 0) if lvl_i == current_mode_val else (180, 180, 180)
            lbl = f"Key [{lvl_i}]: Lvl {lvl_i} - {BCI_MODE_NAMES[lvl_i].split(':')[1].strip()}"
            screen.blit(font_small.render(lbl, True, col), (sidebar_x + 15, 232 + lvl_i * 14))

        if arena.winner is not None:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 180))
            screen.blit(overlay, (0, 0))
            res_text = pygame.font.SysFont("Consolas", 32, bold=True).render(f"{arena.winner}", True, (0, 255, 180))
            screen.blit(res_text, (WIDTH // 2 - res_text.get_width()//2, HEIGHT // 2 - 40))

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    if HEADLESS_MODE:
        pass
    else:
        main_gui()
