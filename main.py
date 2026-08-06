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
    current_input_mode = CLI_INPUT_MODE

    if HAS_NEURO:
        driver = RealNeuroDriver()
        driver.start_lsl_scanning_thread()
        driver.start_ble_scanning_thread()
        neuro_engine = SymbioticEngineGPU(device_name='cuda')
        print("[HW-INIT] FreeEEG16 Drivers loaded successfully!")

    progression = GachaProgressionSystem()
    active_squad = progression.select_optimal_squad(None)

    # ДВЕ ПАРАЛЛЕЛЬНЫЕ ЛОКАЦИИ
    active_location = 'labyrinth'  # 'labyrinth' (Фарм/Тренировка) или 'arena' (Кампания/Босс)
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
        
        progression.tick_passive_resources(dt)

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE): 
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r: 
                    arena = load_location_scene(active_location)
                elif event.key == pygame.K_m or event.key == pygame.K_1:
                    # Ручной переход в Локацию Лабиринта
                    active_location = 'labyrinth'
                    arena = load_location_scene(active_location)
                elif event.key == pygame.K_b or event.key == pygame.K_2:
                    # Ручной переход в Локацию Босс-Файта Арены
                    active_location = 'arena'
                    arena = load_location_scene(active_location)

        eeg_c0_spectrum, eeg_freqs = None, None
        active_mode_lbl = f"LOCATION: [{active_location.upper()}] (Press [M] Labyrinth, [B] Boss Arena)"

        is_eeg_active = HAS_NEURO and (current_input_mode in ["eeg", "auto"])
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

        # РЕЗУЛЬТАТЫ ЛОКАЦИЙ
        if arena.winner is not None and arena.transition_timer <= 0.0:
            if active_location == 'labyrinth':
                # Прохождение лабиринта дает ресурсы (+500 Prisms) и генерирует НОВЫЙ лабиринт для фарма!
                progression.resources += 500.0
                maze_seed_offset += 1
                arena = load_location_scene('labyrinth')
            elif active_location == 'arena':
                # Победа или поражение на Арене продвигает уровень кампании
                if "Alliance" in arena.winner:
                    progression.on_stage_cleared()
                else:
                    progression.on_stage_failed()
                active_squad = progression.select_optimal_squad(None)
                arena = load_location_scene('arena')

        player_nodes = arena.node_pos[0]
        player_com = player_nodes.mean(dim=0)
        p_cx, p_cy = player_com[0].item(), player_com[1].item()

        # RENDERING WAVEFIELD
        Amp = torch.sqrt(arena.psi[0, :, 0]**2 + arena.psi[0, :, 1]**2 + 1e-8)
        R = torch.clamp(Amp[1, 5:8].sum(dim=(0,1)) * 300.0, 0.0, 255.0)
        alpha_wave = Amp[:, 2].sum(dim=(0,1))
        beta_wave = Amp[0, 4].sum(dim=0) + Amp[0, 3].sum(dim=0)
        G = torch.clamp(beta_wave * 300.0 + alpha_wave * 400.0 + (torch.abs(arena.u[0, 0]) + torch.abs(arena.v[0, 0])) * 20.0, 0.0, 255.0)
        B = torch.clamp((Amp[1, 1].sum(dim=0) + Amp[0, 1].sum(dim=0)) * 450.0 + alpha_wave * 350.0, 0.0, 255.0)

        rgb_tensor = torch.stack([R, G, B], dim=0).to(torch.uint8)
        rgb_tensor[:, arena.static_walls[0, 0] > 0.5] = arena.wall_color
        rgb_4d = rgb_tensor.unsqueeze(0).float()

        M = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float32, device=DEVICE)
        grid = F.affine_grid(M, size=(1, 3, COMPUTE_RES, COMPUTE_RES), align_corners=True)
        rgb_sampled = F.grid_sample(rgb_4d, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        rgb_scaled = F.interpolate(rgb_sampled, size=(HEIGHT, ARENA_WIDTH), mode='bilinear', align_corners=False).squeeze(0).to(torch.uint8)
        
        surf_array = rgb_scaled.permute(2, 1, 0).cpu().numpy()
        screen.blit(pygame.surfarray.make_surface(surf_array), (0, 0))

        def world_to_screen(wx, wy):
            return int(wx), int(wy)

        # Отрисовка Выхода в режиме Лабиринта
        if active_location == 'labyrinth' and hasattr(arena, 'exit_pos'):
            ex_x, ex_y = int(arena.exit_pos[0].item()), int(arena.exit_pos[1].item())
            pygame.draw.circle(screen, (255, 200, 40), (ex_x, ex_y), 22, 3)
            pygame.draw.circle(screen, (255, 200, 40), (ex_x, ex_y), 5)

        pos_cpu = np.nan_to_num(arena.node_pos.cpu().numpy(), nan=400.0)
        edge_intact_cpu = arena.edge_intact.cpu().numpy()

        for i, act in enumerate(arena.actors):
            if act.is_dead: continue
            intact = edge_intact_cpu[i]
            for e in range(120):
                if intact[e]:
                    i_n, j_n = arena.edge_i_cpu[e], arena.edge_j_cpu[e]
                    p1 = world_to_screen(pos_cpu[i, i_n, 0], pos_cpu[i, i_n, 1])
                    p2 = world_to_screen(pos_cpu[i, j_n, 0], pos_cpu[i, j_n, 1])
                    pygame.draw.line(screen, act.color, p1, p2, 1)
            for n in range(16):
                pn = world_to_screen(pos_cpu[i, n, 0], pos_cpu[i, n, 1])
                n_col = (255, 220, 50) if n in [2, 5, 10, 13] else act.color
                pygame.draw.circle(screen, n_col, pn, 3)

        # Отрисовка Фантомного Лазера Намерения
        scx, scy = world_to_screen(p_cx, p_cy)
        laser_len = 55.0
        g_angle = getattr(arena, 'ghost_angle', 0.0)
        laser_end_x = scx + math.cos(g_angle) * laser_len
        laser_end_y = scy + math.sin(g_angle) * laser_len
        
        is_veto = getattr(arena, 'is_veto_active', False)
        laser_col = (255, 50, 50) if is_veto else (255, 220, 50)
        
        pygame.draw.line(screen, laser_col, (scx, scy), (int(laser_end_x), int(laser_end_y)), 3)
        pygame.draw.circle(screen, laser_col, (int(laser_end_x), int(laser_end_y)), 5)

        # OVERLAY STATUS BAR
        status_color = (255, 50, 50) if is_veto else (0, 255, 200)
        gp_status = f"LOCATION: {active_location.upper()} | PRISMS: {int(progression.resources)} | STATE: {'[! BRAIN VETO !] FROZEN' if is_veto else '[NEURO-STEERING] ADVANCING'}"

        overlay_surf = pygame.Surface((ARENA_WIDTH - 20, 32), pygame.SRCALPHA)
        overlay_surf.fill((0, 0, 0, 220))
        screen.blit(overlay_surf, (10, 10))
        pygame.draw.rect(screen, status_color, (10, 10, ARENA_WIDTH - 20, 32), 1)
        screen.blit(font_med.render(gp_status, True, status_color), (18, 18))

        # SIDEBAR HUD
        sidebar_x = ARENA_WIDTH
        pygame.draw.rect(screen, (15, 12, 22), pygame.Rect(sidebar_x, 0, WIDTH - ARENA_WIDTH, HEIGHT))
        pygame.draw.line(screen, (0, 255, 200), (sidebar_x, 0), (sidebar_x, HEIGHT), 2)

        current_fps = int(clock.get_fps())
        screen.blit(font_fps.render(f"GPU FPS: {current_fps}", True, (0, 255, 100)), (sidebar_x + 15, 10))
        screen.blit(font_small.render(active_mode_lbl, True, (255, 220, 0)), (sidebar_x + 15, 40))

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
