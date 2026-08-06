# squad_prediction.py
import math
from config import WEAPON_CONFIGS, CREATURE_CONFIGS, COMBAT_BALANCE_CONFIG

def predict_squad_matchup(team0_actors, team1_actors):
    """
    Standalone squad matchup predictor.
    Permanently handles win probability and effective stat calculations
    for both SoftbodyActor instances and dictionary definitions.
    """
    def calc_squad_stats(actors):
        edps, ehps, ehp = 0.0, 0.0, 0.0
        for a in actors:
            is_dead = getattr(a, 'is_dead', False) if hasattr(a, 'is_dead') else a.get('is_dead', False) if isinstance(a, dict) else False
            if is_dead:
                continue

            w_name = getattr(a, 'weapon', 'Sword') if hasattr(a, 'weapon') else a.get('weapon', 'Sword') if isinstance(a, dict) else 'Sword'
            c_name = getattr(a, 'creature', 'Human') if hasattr(a, 'creature') else a.get('creature', 'Human') if isinstance(a, dict) else 'Human'
            lvl = getattr(a, 'level', 1) if hasattr(a, 'level') else a.get('level', 1) if isinstance(a, dict) else 1
            qual = getattr(a, 'quality', 90) if hasattr(a, 'quality') else a.get('quality', 90) if isinstance(a, dict) else 90

            w_cfg = WEAPON_CONFIGS.get(w_name, {"dps_weight": 1.0, "hps_weight": 0.0})
            c_cfg = CREATURE_CONFIGS.get(c_name, {"hp_mult": 1.0, "power_mult": 1.0})

            lvl_scale = (1.0 + lvl * 0.1) * (0.5 + qual / 100.0)
            unit_dps = w_cfg.get("dps_weight", 1.0) * COMBAT_BALANCE_CONFIG.get("DAMAGE_SCALE_BASE", 0.085) * 100.0 * c_cfg.get("power_mult", 1.0) * lvl_scale
            unit_hps = w_cfg.get("hps_weight", 0.0) * COMBAT_BALANCE_CONFIG.get("BASE_HEAL_RATE", 0.045) * 100.0 * c_cfg.get("power_mult", 1.0) * lvl_scale

            integ = getattr(a, 'integrity', 1.0) if hasattr(a, 'integrity') else a.get('integrity', 1.0) if isinstance(a, dict) else 1.0
            unit_hp = integ * 100.0 * c_cfg.get("hp_mult", 1.0)

            edps += unit_dps
            ehps += unit_hps
            ehp += unit_hp
        return edps, ehps, ehp

    edps0, ehps0, ehp0 = calc_squad_stats(team0_actors)
    edps1, ehps1, ehp1 = calc_squad_stats(team1_actors)

    net_dps0_to_1 = max(0.1, edps0 - ehps1 * 0.5)
    net_dps1_to_0 = max(0.1, edps1 - ehps0 * 0.5)

    ttk0_to_1 = ehp1 / net_dps0_to_1  
    ttk1_to_0 = ehp0 / net_dps1_to_0  
    match_limit = COMBAT_BALANCE_CONFIG.get("MATCH_DURATION_LIMIT", 90.0)

    if ttk0_to_1 > match_limit:
        win_prob_0 = max(0.0, 1.0 - (ttk0_to_1 - match_limit) / 30.0) * 0.15
    else:
        ttk_diff = ttk1_to_0 - ttk0_to_1
        scale = COMBAT_BALANCE_CONFIG.get("PREDICTION_SIGMOID_SCALE", 0.12)
        win_prob_0 = 1.0 / (1.0 + math.exp(-scale * ttk_diff))

    return {
        "team0_edps": edps0, "team0_ehps": ehps0, "team0_ehp": ehp0, "ttk_0_to_1": ttk0_to_1,
        "team1_edps": edps1, "team1_ehps": ehps1, "team1_ehp": ehp1, "ttk_1_to_0": ttk1_to_0,
        "win_probability_0": win_prob_0 * 100.0
    }
