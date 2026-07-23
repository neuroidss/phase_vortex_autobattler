import pygame
import torch
import numpy as np
import math
import time
from config import WIDTH, HEIGHT, ARENA_WIDTH, COMPUTE_RES, TOURNAMENT_SEED, COMBAT_BALANCE_CONFIG, WEAPON_CONFIGS
from boss_arena import BossFightArena
from ai_tactics import predict_squad_matchup

def main():
    pygame.init()
    pygame.font.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("EXOCORTEX SQUAD ARENA: THOUSAND BRAINS WORKING MEMORY 2.0")
    clock = pygame.time.Clock()
    
    font_large = pygame.font.SysFont("Consolas", 16, bold=True)
    font_med = pygame.font.SysFont("Consolas", 12, bold=True)
    font_small = pygame.font.SysFont("Consolas", 10)
    
    current_stage, ally_level, alch_resources = 1, 20, 0.0
    arena = BossFightArena(master_seed=TOURNAMENT_SEED, current_stage=current_stage, ally_level=ally_level, alch_resources=alch_resources)
    
    running = True
    last_time = time.time()
    
    while running:
        dt = min(0.032, time.time() - last_time)
        last_time = time.time()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE): running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r: arena = BossFightArena(master_seed=TOURNAMENT_SEED, current_stage=current_stage, ally_level=ally_level, alch_resources=alch_resources)

        arena.step(dt)
        ally_level, alch_resources = arena.ally_level, arena.alch_resources

        if arena.winner is not None and arena.transition_timer <= 0.0:
            if "Alliance" in arena.winner: current_stage += 1; alch_resources += 500.0 * (1.08) ** current_stage
            arena = BossFightArena(master_seed=TOURNAMENT_SEED, current_stage=current_stage, ally_level=ally_level, alch_resources=alch_resources)

        Amp = torch.sqrt(arena.psi[0, :, 0]**2 + arena.psi[0, :, 1]**2 + 1e-8)
        R = torch.clamp(Amp[1, 5:8].sum(dim=(0,1)) * 200.0, 0.0, 255.0)
        G = torch.clamp((Amp[0, 4].sum(dim=0) + Amp[0, 3].sum(dim=0)) * 200.0, 0.0, 255.0)
        B = torch.clamp((Amp[1, 1].sum(dim=0) + Amp[0, 2].sum(dim=0) + Amp[0, 0].sum(dim=0)) * 200.0, 0.0, 255.0)
        
        rgb_tensor = torch.stack([R, G, B], dim=0).to(torch.uint8)
        rgb_tensor[:, arena.static_walls[0, 0] > 0.5] = arena.wall_color
        
        surf_large = pygame.transform.scale(pygame.surfarray.make_surface(np.transpose(rgb_tensor.permute(1, 2, 0).cpu().numpy(), (1, 0, 2))), (ARENA_WIDTH, HEIGHT))
        screen.blit(surf_large, (0, 0))

        # --- DRAW THOUSAND BRAINS & WORKING MEMORY OVERLAYS ---
        for act in arena.actors:
            if act.is_dead: continue
            
            p_center = (int(act.pos[0].item()), int(act.pos[1].item()))
            t_center = (int(act.target_pos_cache[0]), int(act.target_pos_cache[1]))
            
            if act.target_pos_cache[0] > 0:
                line_color = (0, 220, 255) if act.team == 0 else (255, 120, 0)
                pygame.draw.line(screen, line_color, p_center, t_center, 1)
                if act.last_tuned_radius > 0:
                    pygame.draw.circle(screen, (255, 255, 0), t_center, act.last_tuned_radius * 12, 1)

            if np.linalg.norm(act.evade_vector) > 0.1:
                ev_end = (int(p_center[0] + act.evade_vector[0] * 35.0), int(p_center[1] + act.evade_vector[1] * 35.0))
                pygame.draw.line(screen, (255, 255, 0), p_center, ev_end, 2)

        # Render 120-Edge Softbodies
        for act in arena.actors:
            if act.is_dead: continue
            nodes = act.pin_pos.cpu().numpy()
            intact = act.edge_intact.cpu().numpy()
            for e in range(120):
                if intact[e]:
                    i_n, j_n = act.edge_i[e].item(), act.edge_j[e].item()
                    pygame.draw.line(screen, act.color, (int(nodes[i_n, 0]), int(nodes[i_n, 1])), (int(nodes[j_n, 0]), int(nodes[j_n, 1])), 1)
            for i in range(16):
                pygame.draw.circle(screen, (255, 255, 255) if i in [2, 5, 10, 13] else act.color, (int(nodes[i, 0]), int(nodes[i, 1])), 3)
                
            bx, by = int(act.pos[0].item() - 20), int(act.pos[1].item() - 35)
            pygame.draw.rect(screen, (40, 40, 50), (bx, by, 40, 4))
            pygame.draw.rect(screen, (0, 255, 150) if act.team == 0 else (255, 100, 100), (bx, by, int(40 * act.integrity), 4))
            name_surf = font_small.render(f"{act.name[:8]}", True, (255, 255, 255))
            screen.blit(name_surf, (bx + 20 - name_surf.get_width()//2, by - 12))

        for ft in arena.damage_numbers:
            ts = font_large.render(ft['text'], True, ft['color'])
            ts.set_alpha(int(max(0, min(1.0, ft['life'])) * 255))
            screen.blit(ts, (int(ft['pos'][0] - ts.get_width()//2), int(ft['pos'][1])))

        # Sidebar HUD with Working Memory 2.0 Error & Thousand Brains Feedback
        sidebar_x = ARENA_WIDTH
        pygame.draw.rect(screen, (15, 12, 22), pygame.Rect(sidebar_x, 0, WIDTH - ARENA_WIDTH, HEIGHT))
        pygame.draw.line(screen, (0, 255, 200), (sidebar_x, 0), (sidebar_x, HEIGHT), 2)

        t0_actors = [a for a in arena.actors if a.team == 0]
        t1_actors = [a for a in arena.actors if a.team == 1]
        
        screen.blit(font_large.render(f"ALLIANCE POWER: {sum(a.power for a in t0_actors)}", True, (0, 255, 200)), (sidebar_x + 15, 12))
        screen.blit(font_large.render(f"HORDE POWER: {sum(a.power for a in t1_actors)}", True, (255, 100, 100)), (sidebar_x + 15, 32))
        
        rem_time = max(0.0, COMBAT_BALANCE_CONFIG["MATCH_DURATION_LIMIT"] - arena.combat_time)
        screen.blit(font_small.render(f"TIME REMAINING: {rem_time:.1f}s | Stage: {arena.current_stage}", True, (255, 220, 100)), (sidebar_x + 15, 48))

        preds = predict_squad_matchup(t0_actors, t1_actors)
        screen.blit(font_small.render(f"PREDICTED WIN CHANCE: {preds['win_probability_0']:.1f}%", True, (0, 255, 150) if preds['win_probability_0'] > 50 else (255, 100, 100)), (sidebar_x + 15, 64))

        card_y = 85
        for i in range(8):
            for t_idx, act in enumerate([a for a in arena.actors if a.team == 0][:8] + [a for a in arena.actors if a.team == 1][:8]):
                if t_idx % 8 != i: continue
                cx = sidebar_x + 15 if act.team == 0 else sidebar_x + 210
                pygame.draw.rect(screen, (10, 40, 40) if act.team==0 and not act.is_dead else ((50, 25, 20) if not act.is_dead else (30,30,35)), pygame.Rect(cx, card_y, 175, 78))
                
                status_color = (0, 255, 200) if act.team == 0 else (255, 100, 100)
                screen.blit(font_med.render(f"{act.name[:13]}", True, (255, 255, 255) if not act.is_dead else (120, 120, 120)), (cx + 5, card_y + 3))
                screen.blit(font_small.render(f"Lv.{act.level} {act.weapon} | {act.current_action}", True, status_color if not act.is_dead else (100, 100, 100)), (cx + 5, card_y + 17))
                
                if not act.is_dead:
                    # WORKING MEMORY 2.0 & THOUSAND BRAINS TELEMETRY
                    wm_str = f"WM Error:{act.prediction_error:.2f} | Flank:{int(math.degrees(act.flank_angle_offset))}deg"
                    tune_str = f"Tuned: V:{int(act.last_tuned_vel)} R:{act.last_tuned_radius} P:{int(act.last_tuned_power)}"
                    screen.blit(font_small.render(wm_str, True, (255, 220, 120)), (cx + 5, card_y + 32))
                    screen.blit(font_small.render(tune_str, True, (120, 255, 180)), (cx + 5, card_y + 46))
                    
                    # Working Memory Adaptation Meter (Yellow)
                    err_ratio = max(0.0, min(1.0, act.prediction_error / 1.0))
                    pygame.draw.rect(screen, (255, 180, 0), (cx + 5, card_y + 60, int(165 * err_ratio), 2))
                    
                    # Cooldown Bar (Blue)
                    cd_ratio = max(0.0, min(1.0, 1.0 - act.cooldown / (WEAPON_CONFIGS[act.weapon]["cooldown"] + 1e-5)))
                    pygame.draw.rect(screen, (0, 200, 255), (cx + 5, card_y + 64, int(165 * cd_ratio), 3))
            card_y += 82

        log_y = HEIGHT - 65
        for entry in arena.combat_log[-3:]:
            screen.blit(font_small.render(f"[LOG] {entry}", True, (255, 220, 100)), (sidebar_x + 15, log_y))
            log_y += 15

        if arena.winner is not None:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA); overlay.fill((0, 0, 0, 180)); screen.blit(overlay, (0, 0))
            res_text = pygame.font.SysFont("Consolas", 38, bold=True).render(f"MATCH ENDED: {arena.winner}", True, (0, 255, 180) if 'Alliance' in arena.winner else (255, 80, 80))
            screen.blit(res_text, (WIDTH // 2 - res_text.get_width()//2, HEIGHT // 2 - 40))

        pygame.display.flip()
        clock.tick(60)

if __name__ == "__main__":
    main()
