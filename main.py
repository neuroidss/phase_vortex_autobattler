# main.py
import sys
import time
import torch

from config import WIDTH, HEIGHT, TOURNAMENT_SEED, HEADLESS_MODE
from boss_arena import BossFightArena
from maze_arena import MazeArena
from input_manager import UnifiedInputManager
from progression import GachaProgressionSystem
from camera import Camera2D
from game_renderer import GameRenderer

import tactics_bci
from tactics_bci import (
    toggle_control_orientation_mode, clear_all_features, toggle_feature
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

    input_manager = UnifiedInputManager(WIDTH, HEIGHT)
    camera = Camera2D()
    renderer = GameRenderer(screen)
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
                input_manager.toggle_mouse_lock()
            if event.type == pygame.KEYDOWN:
                key = event.key
                ch = event.unicode.lower() if hasattr(event, 'unicode') else ''

                if key == pygame.K_r:
                    arena = load_location_scene(active_location)
                elif key == pygame.K_m:
                    active_location = 'labyrinth'
                    arena = load_location_scene(active_location)
                elif key == pygame.K_b:
                    active_location = 'arena'
                    arena = load_location_scene(active_location)
                elif key == pygame.K_c:
                    toggle_control_orientation_mode()
                elif key in (pygame.K_g, pygame.K_TAB):
                    active_input_source = "eeg" if active_input_source == "gamepad" else "gamepad"
                    print(f"[INPUT SOURCE] Switched to: {active_input_source.upper()}")
                elif key == pygame.K_t:
                    input_manager.auto_confirm_mode = not input_manager.auto_confirm_mode
                    print(f"[INPUT] BCI AUTO-CONFIRM MODE: {'ON (Smart)' if input_manager.auto_confirm_mode else 'OFF (Trigger Only)'}")

                # --- COMPOSABLE BCI TOGGLES (MULTILINGUAL & DUAL FUNCTION KEY MAPPINGS) ---
                elif key in (pygame.K_0, pygame.K_KP0): clear_all_features()
                elif key in (pygame.K_1, pygame.K_KP1): toggle_feature(1)
                elif key in (pygame.K_2, pygame.K_KP2): toggle_feature(2)
                elif key in (pygame.K_3, pygame.K_KP3): toggle_feature(3)
                elif key in (pygame.K_4, pygame.K_KP4): toggle_feature(4)
                elif key in (pygame.K_5, pygame.K_KP5): toggle_feature(5)
                elif key in (pygame.K_6, pygame.K_KP6): toggle_feature(6)
                elif key in (pygame.K_7, pygame.K_KP7): toggle_feature(7)
                elif key in (pygame.K_8, pygame.K_KP8): toggle_feature(8)
                elif key in (pygame.K_9, pygame.K_KP9): toggle_feature(9)
                elif key in (pygame.K_p, pygame.K_F1) or ch in ('p', 'з'): toggle_feature("p")
                elif key in (pygame.K_k, pygame.K_F2) or ch in ('k', 'л'): toggle_feature("k")
                elif key in (pygame.K_u, pygame.K_F3) or ch in ('u', 'г'): toggle_feature("u")
                elif key in (pygame.K_v, pygame.K_F5) or ch in ('v', 'м'): toggle_feature("v")
                elif key in (pygame.K_n, pygame.K_F6) or ch in ('n', 'т'): toggle_feature("n")
                elif key in (pygame.K_l, pygame.K_F7) or ch in ('l', 'д'): toggle_feature("l")
                elif key in (pygame.K_f, pygame.K_F4) or ch in ('f', 'а'): toggle_feature("dry_mode")

        eeg_c0_spectrum, eeg_freqs = None, None

        if active_input_source == "gamepad":
            vx, vy, tq, alch_freq = input_manager.process_analog_axes(joysticks, dt)
            eeg_c0_spectrum, eeg_freqs = input_manager.generate_spectrum_from_axes(vx, vy, tq, alch_freq)
            input_status_str = f"INPUT: [GAMEPAD] | LX:{vx:+.2f} LY:{vy:+.2f} TQ:{tq:+.2f}"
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

        # Render Scene & UI using dedicated modules
        renderer.draw_scene(arena, camera)
        renderer.draw_ui(arena, camera, clock, input_status_str, active_location, input_manager)

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    if HEADLESS_MODE:
        pass
    else:
        main_gui()
