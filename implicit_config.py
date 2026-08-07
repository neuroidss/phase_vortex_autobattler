# implicit_config.py
import numpy as np

# Exact Hardware Pogo-Pin Net Names from FreeEEG16-alpha2 KiCad PCB Layout
HARDWARE_PIN_NAMES_16 = [
    "ADC1_AIN0P", "ADC1_AIN1P", "ADC1_AIN2P", "ADC1_AIN3P",
    "ADC1_AIN4P", "ADC1_AIN5P", "ADC1_AIN6P", "ADC1_AIN7P",
    "ADC2_AIN0P", "ADC2_AIN1P", "ADC2_AIN2P", "ADC2_AIN3P",
    "ADC2_AIN4P", "ADC2_AIN5P", "ADC2_AIN6P", "ADC2_AIN7P"
]

# Inner 4 Signal Channels (Concentric Inner Ring Pogo-Pins)
INNER_PIN_NAMES = ["ADC1_AIN5P", "ADC1_AIN2P", "ADC2_AIN2P", "ADC2_AIN5P"]

# Central Axis Reference and Ground Pogo-Pin Net Names
REF_PIN_NAME = "AINREF_POGOPIN"
GND_PIN_NAME = "GND_POGOPIN"

# 16-Channel Spatial Coordinates (mm) matching KiCad PCB layout
COORDS_16_X = np.array([10.14, 7.43, 2.75, 2.72, -2.72, -2.75, -7.42, -10.14, -10.14, -7.43, -2.75, -2.72, 2.72, 2.75, 7.43, 10.14])
COORDS_16_Y = np.array([-2.72, -7.43, -4.77, -10.15, -10.14, -4.77, -7.42, -2.73, 2.72, 7.43, 4.76, 10.14, 10.15, 4.77, 7.42, 2.71])

# Center Axis Reference & Ground Pogo-Pin Coordinates (mm)
REF_16_X = 5.50
REF_16_Y = 0.0

GND_16_X = -5.49
GND_16_Y = 0.0

# === GENERATIVE INGREDIENT REGISTRY ===
ALCHEMY_ENTITIES_CONFIG = [
    {
        'type': 'yang_essence',
        'name': 'YANG ESSENCE',
        'freq': 80.0,
        'tq': 45.0,
        'rgb': 0,
        'vector': [1.0, 0.0, 0.0],
        'color': (255, 50, 0),
        'offset': [-20.0, -10.0]
    },
    {
        'type': 'yin_essence',
        'name': 'YIN ESSENCE',
        'freq': 6.0,
        'tq': -30.0,
        'rgb': 4,
        'vector': [0.0, 0.0, 1.0],
        'color': (0, 100, 255),
        'offset': [20.0, -10.0]
    },
    {
        'type': 'smr_catalyst',
        'name': 'SMR CATALYST',
        'freq': 14.0,
        'tq': 35.0,
        'rgb': 2,
        'vector': [0.0, 1.0, 0.0],
        'color': (0, 255, 50),
        'offset': [0.0, 20.0]
    }
]

# === EMERGENT SYNTHESIS GOALS (PILLS) ===
SEMANTIC_PILLS_DB = {
    "Foundation Pill": {
        "vector": [0.577, 0.577, 0.577],
        "color": (255, 200, 255)
    },
    "Pure Yang Core": {
        "vector": [0.894, 0.447, 0.0],
        "color": (255, 100, 0)
    },
    "Deep Yin Core": {
        "vector": [0.0, 0.447, 0.894],
        "color": (0, 150, 255)
    },
    "Turbulent Anomaly": {
        "vector": [0.707, 0.0, 0.707],
        "color": (200, 0, 255)
    }
}
