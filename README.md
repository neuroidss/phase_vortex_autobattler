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
              [ADC1_AIN6P]                        [ADC1_AIN1P]
                       [ADC1_AIN5P]     [ADC1_AIN2P]      
          [ADC1_AIN7P]                                [ADC1_AIN0P]               
                   [GND_POGOPIN]            [AINREF_POGOPIN] 
          [ADC2_AIN0P]                                [ADC2_AIN7P]
                       [ADC2_AIN2P]     [ADC2_AIN5P]      
              [ADC2_AIN1P]                        [ADC2_AIN6P]
                       [ADC2_AIN3P]     [ADC2_AIN4P]
```

### Pin Assignment & Ring Mapping
| Ring | Hardware Net Names | Function / Cortical Role |
| :--- | :--- | :--- |
| **Inner Ring (4 Signal Pins)** | `ADC1_AIN5P`, `ADC1_AIN2P`, `ADC2_AIN2P`, `ADC2_AIN5P` | Performance Monitoring Hub (dACC ERN / RewP) |
| **Center Axis (2 Pins)** | `GND_POGOPIN` (x = -5.49), `AINREF_POGOPIN` (x = +5.50) | Hardware Ground & Common Reference Debiasing |
| **Outer Ring (12 Signal Pins)** | `ADC1_AIN0P`..`1P`, `ADC1_AIN3P`..`4P`, `ADC1_AIN6P`..`7P`<br>`ADC2_AIN0P`..`1P`, `ADC2_AIN3P`..`4P`, `ADC2_AIN6P`..`7P` | Peripheral Motor / Sensorimotor Execution Ring |

---

## 🧠 2. 120-EDGE CROSS-COHERENCE & COMPOSABLE BCI CONTROL LAYERS

The 16 differential electrodes form $\frac{16 \times 15}{2} = 120$ unique pairwise channel connections. All physics, translation, turning torque, and wave jet propulsion operate **100% directly on the 120 pairwise EEG cross-coherences ($\text{ciPLV}_e, e \in 0 \dots 119$)**.

BCI control layers in Exocortex are **100% composable toggles** (dynamically switchable via keys `1`–`9`, `P`, `K`, `U`, `V`, `N`, `L`, and `F`). When toggled **OFF**, a layer does not freeze, filter, or intervene in user control. When toggled **ON**, each layer executes its neurophysiologically validated mechanism grounded in peer-reviewed neuroscience literature:

| Key | BCI Feature Layer | Mechanism & Biological Principle | Scientific Citation & Mandatory DOI |
| :---: | :--- | :--- | :--- |
| **`-`** | **`ciPLV` Matrix** | Corrected Imaginary Phase Locking Value removing zero-lag volume conduction artifacts across 120 edges. | Bruña et al. (2018), *J. Neural Eng.*<br>**[DOI: 10.1088/1741-2552/aacfe4](https://doi.org/10.1088/1741-2552/aacfe4)** |
| **`[0]`** | **CLEAR ALL** | Resets all BCI feature layers to raw direct Beta kinetic translation. | - |
| **`[1]`** | **PROCRUSTES SPIN DECOUPLING** | Rotates internal 16-node spatial template to align with Riemannian tangent space of physical node rotation. | Zanini et al. (2018), *IEEE Trans. Biomed. Eng.*<br>**[DOI: 10.1109/TBME.2018.2889705](https://doi.org/10.1109/TBME.2018.2889705)**<br>Gower (1975), *Psychometrika*<br>**[DOI: 10.1007/BF02291478](https://doi.org/10.1007/BF02291478)** |
| **`[2]`** | **THETA ERN VETO FREEZE** | Dorsal anterior cingulate cortex (dACC) midfrontal Theta phase-reset freezes motor output upon Error-Related Negativity (ERN). | Cavanagh & Frank (2014), *Trends Cogn. Sci.*<br>**[DOI: 10.1016/j.tics.2014.04.012](https://doi.org/10.1016/j.tics.2014.04.012)**<br>Cavanagh et al. (2009), *NeuroImage*<br>**[DOI: 10.1016/j.neuroimage.2009.04.018](https://doi.org/10.1016/j.neuroimage.2009.04.018)** |
| **`[3]`** | **NULL-SPACE ORTHOGONAL GLIDE** | Motor cortex null-space projection permits movement preparation without premature execution, projecting movement orthogonal to error axes. | Kaufman et al. (2014), *Nat. Neurosci.*<br>**[DOI: 10.1038/nn.3643](https://doi.org/10.1038/nn.3643)** |
| **`[4]`** | **NON-LINEAR VISCOSITY DAMPING** | Scales fluid viscosity dynamically based on dACC error processing and dopamine reinforcement learning models ($\nu = 1 + 4 \cdot \text{Error}$). | Holroyd & Coles (2002), *Psychol. Rev.*<br>**[DOI: 10.1037/0033-295X.109.4.679](https://doi.org/10.1037/0033-295X.109.4.679)** |
| **`[5]`** | **SHANNON ENTROPY GATING** | Quantifies 120-edge phase synchronization complexity; freezes motor translation when phase distribution entropy exceeds threshold ($H_{\text{norm}} > 0.82$). | Tass (2003), *Biol. Cybern.*<br>**[DOI: 10.1007/s00422-003-0425-7](https://doi.org/10.1007/s00422-003-0425-7)**<br>Tass et al. (1998), *Phys. Rev. Lett.*<br>**[DOI: 10.1103/PhysRevLett.81.3291](https://doi.org/10.1103/PhysRevLett.81.3291)** |
| **`[6]`** | **KURAMOTO PHASE DESYNC** | Implements Kuramoto phase oscillator desynchronization; randomizes node phase angles on error, collapsing softbody physical thrust. | Breakspear et al. (2010), *Front. Hum. Neurosci.*<br>**[DOI: 10.3389/fnhum.2010.00190](https://doi.org/10.3389/fnhum.2010.00190)** |
| **`[7]`** | **DOPAMINERGIC VIGOR (RewP Speed+)** | Reward Positivity (RewP) and striatal dopamine scale movement vigor ($1.0\times - 2.5\times$) upon task confirmation or target hit. | Niv et al. (2007), *Psychopharmacology*<br>**[DOI: 10.1007/s00213-006-0502-4](https://doi.org/10.1007/s00213-006-0502-4)**<br>Proudfit (2015), *Psychophysiology*<br>**[DOI: 10.1111/psyp.12370](https://doi.org/10.1111/psyp.12370)** |
| **`[8]`** | **BETA REBOUND (PMBR Lock)** | Sensorimotor Post-Movement Beta Rebound (PMBR) locks motor cortex excitability upon task completion or movement termination. | Jurkiewicz et al. (2006), *NeuroImage*<br>**[DOI: 10.1016/j.neuroimage.2006.06.005](https://doi.org/10.1016/j.neuroimage.2006.06.005)**<br>Pfuertscheller et al. (1996), *Clin. Neurophysiol.*<br>**[DOI: 10.1016/0020-7101(95)00069-0](https://doi.org/10.1016/0020-7101(95)00069-0)** |
| **`[9]`** | **SHARP PAC MANIFOLD (Von Mises)** | Laminar prefrontal Working Memory 2.0 model: Von Mises phase sorting gates High-Gamma micro-bursts through superficial vs deep layer Theta phase windows. | Miller, Lundqvist & Bastos (2018), *Neuron*<br>**[DOI: 10.1016/j.neuron.2018.09.023](https://doi.org/10.1016/j.neuron.2018.09.023)**<br>Canolty et al. (2006), *Science*<br>**[DOI: 10.1126/science.1128115](https://doi.org/10.1126/science.1128115)** |
| **`[P]`** | **ADAPTIVE KAPPA PAC** | Dynamically sharpens von Mises concentration parameter $\kappa(t)$ based on real-time SMR/Alpha focus ratio. | Tort et al. (2010), *J. Neurophysiol.*<br>**[DOI: 10.1152/jn.00106.2010](https://doi.org/10.1152/jn.00106.2010)** |
| **`[K]`** | **PREFERRED PHASE PAC** | Automatically tracks and aligns preferred modulation phase $\mu_0$ via circular mean vector evaluation to eliminate phase mismatch. | Canolty & Knight (2010), *Trends Cogn. Sci.*<br>**[DOI: 10.1016/j.tics.2010.09.001](https://doi.org/10.1016/j.tics.2010.09.001)** |
| **`[U]`** | **KL-DIVERGENCE PAC GAIN** | Calculates real-time Kullback-Leibler modulation index SNR gain gating ($D_{\text{KL}}$) to boost statistical phase coupling. | Tort et al. (2008), *PNAS*<br>**[DOI: 10.1073/pnas.0810588105](https://doi.org/10.1073/pnas.0810588105)** |
| **`[V]`** | **SPATIAL TRAJECTORY BLOCKCHAIN** | 2D Gram matrix projection validating that the high-frequency Gamma plan trajectory matches the physical Beta execution vector. | Hawkins, Leadholm & Clay (2025), *arXiv*<br>**[DOI: 10.48550/arXiv.2507.05888](https://doi.org/10.48550/arXiv.2507.05888)** |
| **`[N]`** | **REPLAY SIGMA LEVEL** | Toggles required confidence history depth between 1 Theta Cycle (Fast, $\alpha=0.25$) and 3 Theta Cycles (Strict, $\alpha=0.05$). | Fuentemilla et al. (2010), *Curr. Biol.*<br>**[DOI: 10.1016/j.cub.2010.01.054](https://doi.org/10.1016/j.cub.2010.01.054)** |
| **`[L]`** | **LIVE-LEARNING AUTO-CALIBRATION (F7)** | Real-time Adaptive Hebbian BCI filter. Dynamically records, merges, and validates direction-specific Gamma SDRs on GPU, featuring floating in-game neurofeedback overlays (`[LOCK]` / `[SEEK]`). | Fuentemilla et al. (2010), *Curr. Biol.*<br>**[DOI: 10.1016/j.cub.2010.01.054](https://doi.org/10.1016/j.cub.2010.01.054)**<br>Herman et al. (2013), *Brain Res.*<br>**[DOI: 10.1016/j.brainres.2013.08.016](https://doi.org/10.1016/j.brainres.2013.08.016)** |
| **`[F]`** | **DRY KINEMATICS OVERRIDE** | Thousand Brains sensorimotor framework: Bypasses Navier-Stokes fluid advection for rigid direct stick verification of cortical intent with 2-axis wall sliding. | Hawkins, Leadholm & Clay (2025), *arXiv*<br>**[DOI: 10.48550/arXiv.2507.05888](https://doi.org/10.48550/arXiv.2507.05888)** |

---

## 🎯 3. FLOATING IN-GAME NEUROFEEDBACK HUD & ADAPTIVE LEARNING (MODE F7)

### Live-Learning Auto-Calibration (`Mode [L]` / `F7`)
Mode F7 converts the BCI into an **Adaptive Hebbian Operant Conditioning System**. Instead of imposing static, hardcoded rules onto the user's brain, Mode F7 continuously learns the user's unique direction-specific High-Gamma Sparse Distributed Representations (SDRs) in real-time on GPU:

1. **Instant Directional Anchoring:** As the user asserts motor intent in a direction (e.g., North-West), the engine records the 120-edge Gamma SDR pair ($\text{SDR}_{\text{past}}, \text{SDR}_{\text{future}}$) into one of 8 direction-specific memory bins on GPU.
2. **Dynamic Pattern Merging:** If subsequent thoughts match the learned anchor above `MERGE_THRESHOLD`, the engine smoothly updates the anchor via an Exponential Moving Average (EMA).
3. **Instant Re-binding:** If the pattern significantly diverges below `REBIND_THRESHOLD` while the user firmly asserts Beta intent, the anchor instantly overwrites to the new pattern in 1 Theta cycle.
4. **Floating Neurofeedback Overlay:** Floating text is rendered directly above the player avatar:
   - **Target Direction & Similarity Match:** e.g., `NW: 87%`
   - **Lock Status:** Displays `[LOCK]` in Green when similarity exceeds `LOCK_THRESHOLD` (allowing movement) or `[SEEK]` in Red when learning/unlocked (freezing the avatar while keeping the intent laser arrow active).
   - **Global Match Prediction:** Displays the best-matching direction across all 8 stored anchors below the avatar (e.g., `Match: NW (91%)`).

### User-Configurable Similarity Parameters (`config.py`)
Users can fine-tune the strictness of pattern matching directly in `config.py` via `BCI_SIMILARITY_CONFIG`:
```python
BCI_SIMILARITY_CONFIG = {
    "LOCK_THRESHOLD": 0.60,       # Similarity required to lock and move (0.0 to 1.0)
    "MERGE_THRESHOLD": 0.45,      # Similarity required to merge/reinforce an existing anchor
    "REBIND_THRESHOLD": 0.25,     # Below this, instantly overwrite anchor with new brain pattern
    "LEARNING_RATE": 0.15,        # Adaptation speed during pattern merging
    "INSTANT_BOOTSTRAP": True,    # Instantly lock and move on 1st encounter with a direction
}
```

---

## 🚀 4. TECHNICAL ROADMAP: CONTINUOUS 120-DoF MANIFOLD & NON-MOTOR SDRs

Future developments for the Exocortex engine focus on expanding the discrete 8-bin directional mapping into a continuous, high-dimensional manifold:

- **Continuous 120-DoF Polar Space:** Transitioning from 8 discrete directional sectors to continuous 360° polar angle projections using high-dimensional manifold alignment.
- **Integrated Angular Velocity ($\Omega_{\text{torque}}$):** Binding turning/rotation intents into the 120-edge High-Gamma topological anchors alongside linear translation ($V_x, V_y$).
- **Non-Motor Cortical State Separation:** Filtering out cognitive/idle/emotional SDRs that do not pertain to motor direction from the movement validation manifold.
- **Long-Term Memory Persistence:** Saving learned directional anchors across game sessions in `progression_save.json`.

---

## ⛔ 5. ZERO-DEADZONE & ZERO-CENSORSHIP MANDATE

To ensure pure, unfiltered neurofeedback training, zero (`0.0`) is treated as a continuous, unprivileged point on a seamless $[-1.0 \dots +1.0]$ bipolar continuum. Hard deadzones, zero-clamping thresholds, and input censorship are strictly forbidden across all processing layers.

---

## 🏗️ 6. MODULAR CODEBASE ARCHITECTURE

```text
phase_vortex_autobattler/
├── main.py              # Lightweight game loop orchestrator
├── camera.py            # Affine 2D Camera Transformer & Coordinate Rotator
├── game_renderer.py     # PyTorch tensor grid sampling & Floating Neurofeedback HUD
├── tactics_bci.py       # Composable 120-DoF BCI phase topology, Live-Learning [L], & 3x3 Gram un-mixing
├── ai_tactics.py        # Connectome kinematics & 2-axis wall-sliding collision
├── input_manager.py     # Bipolar analog input mapper & normalized spectrum generator
├── boss_arena.py        # Multi-layer complex wave physics arena engine
├── maze_arena.py        # Procedural labyrinth arena engine with distance-gradient walls
├── symbiotic_engine.py  # GPU ciPLV cross-coherence solver (Bruña et al. 2018)
└── neuro_driver.py       # Multi-threaded BLE/LSL hardware ingestion driver
```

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
* **C Key:** Toggle Camera Orientation (`SCREEN 2D` vs `HEADING-LOCKED`).
* **Keys 1–9:** Toggle Composable BCI Layers (Veto, Null-Space, Viscosity, Vigor, PAC, etc.).
* **P Key / F1:** Toggle `[P]` Adaptive von Mises Concentration (SMR Focus).
* **K Key / F2:** Toggle `[K]` Preferred Phase Auto-Calibration ($\mu_0$).
* **U Key / F3:** Toggle `[U]` Kullback-Leibler PAC Modulation Index Gain.
* **V Key / F5:** Toggle `[V]` Spatial Trajectory Blockchain Protocol.
* **N Key / F6:** Toggle `[N]` Replay Sigma Level (1 vs 3 Theta Cycles).
* **L Key / F7:** Toggle `[L]` Live-Learning Adaptive Auto-Calibration.
* **F Key / F4:** Toggle `[F]` Dry Kinematics (Zero Fluid Direct Drive with Wall Sliding).
* **0 Key:** Clear all BCI layers to raw Beta drive.
* **G / TAB Key:** Toggle Input Source (`Gamepad` vs `Real EEG`).
* **R Key:** Reset current location.
* **ESC Key:** Exit / Toggle Mouse Lock.

---

## 📜 LICENSE
Licensed under the **GNU Affero General Public License v3.0 (AGPLv3)**. See [LICENSE](LICENSE) for full details.

