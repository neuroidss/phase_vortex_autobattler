# progression.py
import random
import math
import json
import os
import torch
from config import WEAPON_CONFIGS, CREATURE_CONFIGS, COMBAT_BALANCE_CONFIG, DEVICE

# РАДИКАЛЬНОЕ РЕШЕНИЕ: Прямой импорт из родного файла, минуя ai_tactics
from squad_prediction import predict_squad_matchup

SAVE_FILE_PATH = "progression_save.json"

NAME_PREFIXES = ["Astraea", "Fenrir", "Yggdrasil", "Ignis", "Zephyr", "Aether", "Nox", "Valkyrie", "Leviathan", "Solarius"]
NAME_SUFFIXES = ["Nova", "Strike", "Oak", "Ember", "Gale", "Weaver", "Shadow", "Aegis", "Tide", "Spark"]

class GachaProgressionSystem:
    """
    Autonomic Progression, Gacha, Persistence & Passive Income Manager.
    Automatically generates resources over time and saves game state between sessions.
    """
    def __init__(self):
        self.resources = 1500.0
        self.current_stage = 1
        self.auto_gacha_enabled = True
        self.auto_upgrade_enabled = True
        self.auto_squad_enabled = True
        self.is_stuck = False
        
        self.roster = []
        if not self.load_from_file():
            self._init_default_roster()
            self.save_to_file()

    def _init_default_roster(self):
        """ Initializes default 8 starting alliance units """
        default_configs = [
            {"style": "Mage", "weapon": "Magic", "creature": "Angel", "name": "FreeEEG16 Avatar", "is_player": True},
            {"style": "Tank", "weapon": "Shield", "creature": "Dendro", "name": "Yggdrasil Oak"},
            {"style": "Fighter", "weapon": "Sword", "creature": "Furry", "name": "Fenrir Strike"},
            {"style": "Fighter", "weapon": "Sword", "creature": "Human", "name": "King Arthur"},
            {"style": "Fighter", "weapon": "Bow", "creature": "Human", "name": "Robin Arrow"},
            {"style": "Fighter", "weapon": "Shuriken", "creature": "Necro", "name": "Shadow Kunai"},
            {"style": "Mage", "weapon": "Magic", "creature": "Demon", "name": "Lilith Abyss"},
            {"style": "Healer", "weapon": "Heal", "creature": "Angel", "name": "Raphael Cure"}
        ]
        
        for i, cfg in enumerate(default_configs):
            unit = {
                "id": f"unit_{i}",
                "name": cfg["name"],
                "style": cfg["style"],
                "weapon": cfg["weapon"],
                "creature": cfg["creature"],
                "level": 1,
                "invested_resources": 0.0,
                "quality": random.randint(80, 98),
                "is_player": cfg.get("is_player", False)
            }
            self.roster.append(unit)

    def tick_passive_resources(self, dt):
        """ Passive resource auto-generation over time """
        passive_rate = 15.0 + self.current_stage * 3.0  # Prisms accrued per second
        self.resources += passive_rate * dt

    def pull_gacha(self):
        """ Spends resources to pull a new character with procedural attributes """
        cost = 300.0
        if self.resources < cost:
            return None
            
        self.resources -= cost
        weapons = ["Sword", "Bow", "Magic", "Heal", "Shield", "Shuriken"]
        creatures = ["Dendro", "Necro", "Demon", "Furry", "Human", "Angel"]
        styles = {"Sword": "Fighter", "Bow": "Fighter", "Shuriken": "Fighter", "Magic": "Mage", "Shield": "Tank", "Heal": "Healer"}
        
        w = random.choice(weapons)
        c = random.choice(creatures)
        s = styles[w]
        gen_name = f"{random.choice(NAME_PREFIXES)} {random.choice(NAME_SUFFIXES)}"
        
        new_unit = {
            "id": f"unit_{len(self.roster)}",
            "name": gen_name,
            "style": s,
            "weapon": w,
            "creature": c,
            "level": 1,
            "invested_resources": 0.0,
            "quality": random.randint(85, 100),
            "is_player": False
        }
        self.roster.append(new_unit)
        self.save_to_file()
        return new_unit

    def transfer_experience(self, source_unit_id, target_unit_id):
        """ 100% Experience/Resource respec transfer from source unit to target unit """
        source = next((u for u in self.roster if u["id"] == source_unit_id), None)
        target = next((u for u in self.roster if u["id"] == target_unit_id), None)
        
        if not source or not target or source["id"] == target["id"]:
            return False
            
        transferred_res = source["invested_resources"]
        if transferred_res <= 0 and source["level"] <= 1:
            return False
            
        total_points = transferred_res + (source["level"] - 1) * 150.0
        source["level"] = 1
        source["invested_resources"] = 0.0
        
        target["invested_resources"] += total_points
        target["level"] += int(total_points // 150.0)
        self.save_to_file()
        return True

    def auto_upgrade_squad(self, active_squad):
        """ Automatically distributes available resources evenly among the active squad """
        if not self.auto_upgrade_enabled or self.resources < 150.0 or not active_squad:
            return
            
        per_unit_budget = self.resources / len(active_squad)
        for unit in active_squad:
            if self.resources >= 150.0:
                levels_gained = int(per_unit_budget // 150.0)
                if levels_gained > 0:
                    cost = levels_gained * 150.0
                    unit["level"] += levels_gained
                    unit["invested_resources"] += cost
                    self.resources -= cost

    def select_optimal_squad(self, enemy_actors_sample):
        """ Selects the squad that maximizes win probability against current stage enemies """
        if len(self.roster) <= 8:
            return self.roster[:8]
            
        sorted_roster = sorted(self.roster, key=lambda u: u["level"] * 150 + u["quality"] * 10, reverse=True)
        player_unit = next((u for u in self.roster if u.get("is_player", False)), None)
        selected_squad = sorted_roster[:8]
        
        if player_unit and player_unit not in selected_squad:
            selected_squad[-1] = player_unit
            
        return selected_squad

    def on_stage_cleared(self):
        """ Grants stage rewards and advances stage """
        reward = 350.0 + self.current_stage * 120.0
        self.resources += reward
        self.current_stage += 1
        self.is_stuck = False
        self.save_to_file()

    def on_stage_failed(self):
        """ Marks state as stuck, requesting player intervention """
        self.is_stuck = True
        self.save_to_file()

    def save_to_file(self):
        """ Persists game progression state to JSON file """
        data = {
            "resources": self.resources,
            "current_stage": self.current_stage,
            "auto_gacha_enabled": self.auto_gacha_enabled,
            "auto_upgrade_enabled": self.auto_upgrade_enabled,
            "auto_squad_enabled": self.auto_squad_enabled,
            "roster": self.roster
        }
        try:
            with open(SAVE_FILE_PATH, "w") as f:
                json.dump(data, f, indent=4)
        except Exception as e:
            print(f"[SAVE ERROR] Failed to save progression: {e}")

    def load_from_file(self):
        """ Restores game progression state from JSON file if present """
        if not os.path.exists(SAVE_FILE_PATH):
            return False
        try:
            with open(SAVE_FILE_PATH, "r") as f:
                data = json.load(f)
            self.resources = float(data.get("resources", 1500.0))
            self.current_stage = int(data.get("current_stage", 1))
            self.auto_gacha_enabled = bool(data.get("auto_gacha_enabled", True))
            self.auto_upgrade_enabled = bool(data.get("auto_upgrade_enabled", True))
            self.auto_squad_enabled = bool(data.get("auto_squad_enabled", True))
            self.roster = data.get("roster", [])
            return len(self.roster) > 0
        except Exception as e:
            print(f"[LOAD ERROR] Failed to load save file: {e}")
            return False
