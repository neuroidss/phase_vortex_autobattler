# 🌌 EXOCORTEX PHASE VORTEX ENGINE
> **Substrate-Native Cortical AI, 26mm Micro-Array Phase Topology & 120-DoF Connectome Physics Engine**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-Accelerated-76B900.svg?style=flat&logo=nvidia)](https://developer.nvidia.com/cuda-zone)
[![License](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)

An experimental **Substrate-Native BCI Esports & Labyrinth Exploration Engine** powered by multi-layer complex wave equations ($2 \times 2 \times 8 \times 2 \times 128 \times 128$ `psi` tensor), non-linear hydrodynamics (Navier-Stokes with 3D vortex stretching), and coupled 120-edge Kuramoto phase synchronization.

---

## ⚡ 1. HARDWARE FOOTPRINT & KICAD NET NAMES LAYOUT

### FreeEEG16-alpha2 Hardware Architecture
The **FreeEEG16-alpha2** hardware is a 26 mm circular PCB featuring a dual-ADC architecture (ADC1 and ADC2) driving **18 pogo-pin contacts** on the bottom layer:
- **16 Differential EEG Input Pins:** `ADC1_AIN0P`..`7P` (top hemisphere) and `ADC2_AIN0P`..`7P` (bottom hemisphere).
- **2 Central Reference/Ground Pins:** `GND_POGOPIN` ($x = -5.49 \text{ mm}, y = 0.0$) and `AINREF_POGOPIN` ($x = +5.50 \text{ mm}, y = 0.0$) along the horizontal central axis.

```text
               [ FreeEEG16-alpha2: KiCad Net Names Layout ]

                       [ADC1_AIN4P]     [ADC1_AIN3P]
          [ADC1_AIN6P]                                [ADC1_AIN1P]
                 \     [ADC1_AIN5P]     [ADC1_AIN2P]     /
                  \                                     /
          [ADC1_AIN7P] [GND_POGOPIN]   [AINREF_POGOPIN] [ADC1_AIN0P]
                  /                                     \
                 /     [ADC2_AIN2P]     [ADC2_AIN5P]     \
          [ADC2_AIN0P]                                [ADC2_AIN7P]
                       [ADC2_AIN1P]     [ADC2_AIN6P]
                       [ADC2_AIN3P]     [ADC2_AIN4P]
```

### Pin Assignment & Ring Mapping
| Ring | Hardware Net Names | Function / Cortical Role |
| :--- | :--- | :--- |
| **Inner Ring (4 Signal Pins)** | `ADC1_AIN5P`, `ADC1_AIN2P`, `ADC2_AIN2P`, `ADC2_AIN5P` | Performance Monitoring Hub (dACC ERN / RewP) |
| **Center Axis (2 Pins)** | `GND_POGOPIN` (x = -5.49), `AINREF_POGOPIN` (x = +5.50) | Hardware Ground & Common Reference Debiasing |
| **Outer Ring (12 Signal Pins)** | `ADC1_AIN0P`..`1P`, `ADC1_AIN3P`..`4P`, `ADC1_AIN6P`..`7P`<br>`ADC2_AIN0P`..`1P`, `ADC2_AIN3P`..`4P`, `ADC2_AIN6P`..`7P` | Peripheral Motor / Sensorimotor Execution Ring |

### Reference & Ground Debiasing Mathematics
While `GND_POGOPIN` and `AINREF_POGOPIN` are non-signal pogo pins, their exact physical coordinates on the $y=0$ axis are **integrally embedded into the spatial matrix calculations** (`symbiotic_engine.py`):
$$\text{dist}_{\text{ref}}(i) = \sqrt{(x_i - X_{\text{REF}})^2 + (y_i - Y_{\text{REF}})^2}$$
$$\mathbf{W}_{\text{debias}}(i, j) = 1.0 + \frac{\text{dist}_{\text{ref}}(i) + \text{dist}_{\text{ref}}(j)}{40.0}$$
This debiasing weight scales the $dX$, $dY$, and $dTQ$ spatial gradient matrices, compensating for differential distance to the physical `AINREF_POGOPIN` across the 26 mm board.

---

## 🧠 2. FULL-SPECTRUM NEURODYNAMICS & CROSS-FREQUENCY COUPLING (CFC)

In biological cortical networks, motor navigation and error monitoring operate across a nested **Cross-Frequency Phase Coupling (CFC)** hierarchy:

```text
[ DELTA (1-4Hz) ]     --> Movement-Related Cortical Potential (MRCP) momentum
  └─> [ THETA (4-8Hz) ]   --> dACC Path Clock & ERN Error Veto Carrier
        └─> [ ALPHA (8-12Hz) ] --> ERD Sensorimotor Gate & RewP Confirmation
              └─> [ SMR (12-18Hz) ]  --> Calm Focus Readiness Ratio
                    └─> [ BETA (18-36Hz) ]  --> Active Directional Intent Vector (dX, dY, dTQ)
                          └─> [ GAMMA (60-90Hz) ] --> Local Assembly Micro-Bursts & Rotor
```

---

## 🎛️ 3. COMPOSABLE BCI CORRECTION LAYERS & NO-DEADZONE POLICY

Unlike rigid single-mode switches, BCI layers in Exocortex are **fully composable toggles** (switchable dynamically via keys `1` through `9` and `F`). Multiple layers can be active simultaneously at zero latency:

| Key | BCI Feature Layer | Mechanism & Biological Principle |
| :---: | :--- | :--- |
| **`[0]`** | **CLEAR ALL** | Resets to raw unfiltered Beta direct drive. |
| **`[1]`** | **PROCRUSTES SPIN DECOUPLING** | Auto-rotates internal 16-node shape template to match physical node spin. |
| **`[2]`** | **THETA ERN VETO FREEZE** | Freezes physical translation on dACC cross-ring Theta divergence error. |
| **`[3]`** | **NULL-SPACE ORTHOGONAL GLIDE** | Projects intent vector onto null-space orthogonal to error axis (Kaufman et al. 2014). |
| **`[4]`** | **NON-LINEAR VISCOSITY DAMPING** | Scales fluid viscosity proportionally to Error-Related Negativity ($\nu = 1 + 4 \cdot \text{Error}$). |
| **`[5]`** | **SHANNON ENTROPY GATING** | Freezes movement when 120-edge phase distribution becomes chaotic ($H_{\text{norm}} > 0.82$). |
| **`[6]`** | **KURAMOTO PHASE DESYNC** | Randomizes node phase angles on error, collapsing softbody physical thrust. |
| **`[7]`** | **DOPAMINERGIC VIGOR (RewP)** | Accelerates movement speed ($1.5\times - 2.5\times$) on Alpha Reward Positivity confirmation. |
| **`[8]`** | **BETA REBOUND (PMBR Lock)** | Post-Movement Beta Rebound locks movement upon task completion or intent reset. |
| **`[9]`** | **SHARP PAC MANIFOLD** | Von Mises phase sorting filtering High-Gamma through narrow Theta phase windows. |
| **`[F]`** | **DRY KINEMATICS OVERRIDE** | Bypasses Navier-Stokes fluid drift for direct rigid stick verification of raw BCI intent. |

### ⛔ Zero-Deadzone & Un-Censored Neurofeedback Mandate
To ensure pure, unfiltered neurofeedback training, zero (`0.0`) is treated as a continuous, unprivileged point on a seamless $[-1.0 \dots +1.0]$ bipolar continuum. Hard deadzones, zero-clamping thresholds, and input censorship are strictly forbidden across all processing layers.

---

## 📷 4. 3RD-PERSON HEADING-LOCKED CAMERA & TWIN-STICK NAVIGATION

Pressing **`C`** or **`4`** toggles between **`SCREEN 2D`** (static overhead view) and **`HEADING-LOCKED`** (3rd-person camera follow mode).

### 3rd-Person Physical Rotation Dynamics
- **Physical Node Spin:** Rotating the right stick, mouse X, or `Q/E` keys directly applies rotational torque ($\text{world\_tq}$) to the **slime's physical 16 nodes**, spinning its body around its center of mass.
- **Heading-Locked Translation:** Left stick UP (`vy < 0`) translates the slime forward along its physical heading ($\theta_{\text{player}}$), while Left stick RIGHT (`vx > 0`) executes a pure lateral strafe.
- **Camera Follow:** `Camera2D` locks the avatar to the dead center of the screen `(400, 400)` and computes PyTorch `F.affine_grid` sampling matrices to rotate the surrounding world smoothly:
  - Turning the slime **RIGHT** (clockwise) causes the surrounding labyrinth on screen to sweep **LEFT** (counter-clockwise), preserving 3rd-person visual realism.

---

## 🏗️ 5. MODULAR CODEBASE ARCHITECTURE

The codebase is split into modular components for maintainability:

```text
phase_vortex_autobattler/
├── main.py              # Lightweight game loop orchestrator (~110 lines)
├── camera.py            # Affine 2D Camera Transformer & Coordinate Rotator
├── game_renderer.py     # PyTorch tensor grid sampling & Pygame UI HUD pipeline
├── tactics_bci.py       # Composable 120-DoF BCI phase topology & feature toggles
├── ai_tactics.py        # Connectome kinematics & physical node force projection
├── input_manager.py     # Bipolar analog input mapper & raw spectrum generator
├── boss_arena.py        # Multi-layer complex wave physics arena engine
├── maze_arena.py        # Procedural labyrinth arena engine
├── symbiotic_engine.py  # GPU ciPLV cross-coherence solver (Bruña et al. 2018)
└── neuro_driver.py       # Multi-threaded BLE/LSL hardware ingestion driver
```

---

## 🔬 6. PEER-REVIEWED SCIENTIFIC CITATIONS & DOIS

1. **Corrected Imaginary Phase Locking Value (ciPLV):**
   $$\text{ciPLV}_{i,j}(f) = \frac{\text{Im}(\langle e^{-i(\phi_i(f,t) - \phi_j(f,t))} \rangle)}{\sqrt{1 - \text{Re}(\langle e^{-i(\phi_i(f,t) - \phi_j(f,t))} \rangle)^2}}$$
   > *Bruña, R., Maestú, F., & Pereda, E. (2018). Phase locking value revisited: teaching new tricks to an old dog. Journal of Neural Engineering, 15(5), 056011.* **[DOI: 10.1088/1741-2552/aacfe4](https://doi.org/10.1088/1741-2552/aacfe4)**

2. **Null-Space Orthogonal Motor Control:**
   > *Kaufman, M. T., et al. (2014). Cortical activity in the null space: permitting preparation without movement. Nature Neuroscience, 17(3), 440–448.* **[DOI: 10.1038/nn.3643](https://doi.org/10.1038/nn.3643)**

3. **Working Memory 2.0 & Theta-Gamma PAC Phase Sorting:**
   > *Miller, E. K., Lundqvist, M., & Bastos, A. M. (2018). Working Memory 2.0. Neuron, 100(2), 463–475.* **[DOI: 10.1016/j.neuron.2018.09.023](https://doi.org/10.1016/j.neuron.2018.09.023)**

4. **Error-Related Negativity (ERN) & Theta Phase Reset:**
   > *Cavanagh, J. F., Cohen, M. X., & Allen, J. J. (2009). Prelude to and resolution of an error: EEG phase synchrony reveals cognitive control dynamics during action monitoring. NeuroImage, 45(4), 1168-1177.* **[DOI: 10.1016/j.neuroimage.2009.04.018](https://doi.org/10.1016/j.neuroimage.2009.04.018)**

---

## 🛠️ 7. LAUNCHING THE ENGINE

### Installation
```bash
git clone https://github.com/neuroidss/phase_vortex_autobattler.git
cd phase_vortex_autobattler
pip install torch pygame numpy bleak pylsl
```

### Running
```bash
python main.py
```

### Controls & BCI Hotkeys
* **M Key:** Load Procedural Labyrinth.
* **B Key:** Load Campaign Boss Arena.
* **C / 4 Key:** Toggle Camera Orientation (`SCREEN 2D` vs `HEADING-LOCKED`).
* **Keys 1–9:** Toggle Composable BCI Layers (Veto, Null-Space, Viscosity, Vigor, PAC, etc.).
* **F Key:** Toggle `[F] DRY KINEMATICS` (Zero Fluid Direct Drive).
* **0 Key:** Clear all BCI layers to raw Beta drive.
* **G / TAB Key:** Toggle Input Source (`Gamepad` vs `Real EEG`).
* **R Key:** Reset current location.
* **ESC Key:** Exit / Toggle Mouse Lock.

---

## 📜 LICENSE
Licensed under the **GNU Affero General Public License v3.0 (AGPLv3)**. See [LICENSE](LICENSE) for full details.

