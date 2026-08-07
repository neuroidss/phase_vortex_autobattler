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
                    └─> [ BETA (18-36Hz) ]  --> Active Directional Intent Vector (dX, dY)
                          └─> [ GAMMA (60-90Hz) ] --> Local Assembly Micro-Bursts & Rotor
```

### Lisman-Idiart / Miller Theta-Gamma Phase Sorting
In Working Memory 2.0 (Lisman & Idiart, 1995; Miller et al., 2018), 4–8 Hz Theta acts as a temporal carrier wave for High-Gamma bursts:
- **Theta Peak ($\cos \phi_\theta > 0$):** Carries **Future Intended Trajectory**. Gamma bursts aligned with the Theta peak amplify confirmed motor intent ($\vec{V}_{\text{future}}$).
- **Theta Trough ($\cos \phi_\theta \le 0$):** Carries **Past Sensory Deviation / ERN Error**. Gamma bursts during the Theta trough trigger localized phase disruption and motor veto ($\vec{V}_{\text{past}}$).

### Multi-Band Intent Vector Sum
Movement intent is computed as a weighted multi-band phase vector sum across all 120 electrode pairs:
$$\vec{V}_{\text{intent}} = 0.15 \vec{V}_{\Delta} + 0.20 \vec{V}_{\Theta} + 0.15 \vec{V}_{\text{Mu}} + 0.35 \vec{V}_{\text{Beta}} + 0.15 \vec{V}_{\text{Gamma}}$$

---

## 🎛️ 3. 10 REAL-TIME BCI CORRECTION PARADIGMS (LEVELS 0–9)

The engine provides 10 distinct, real-time BCI correction modes (switchable instantly via keys `0` through `9`):

| Level | BCI Mode Name | Scientific Principle | Mechanism |
| :---: | :--- | :--- | :--- |
| **Lvl 0** | **RAW DIRECT DRIVE** | Unfiltered Direct BCI | Direct un-gated Beta vector drive for baseline control comparison. |
| **Lvl 1** | **AUTO-ASSIGNED VORTEX TEMPLATE** | Procrustes Realignment | Rotates the virtual FreeEEG16 template to match current node spin angle ($\theta_{\text{rot}}$), allowing internal micro-vortices to spin freely while keeping 2D translation 100% screen-fixed and stable. |
| **Lvl 2** | **THETA ERN RADIAL FREEZE** | ACC Binary Error Veto | Freezes physical translation when cross-ring Theta divergence exceeds threshold. |
| **Lvl 3** | **NULL-SPACE ORTHOGONAL PROJECTION** | Motor Subspace Gating (Kaufman et al. 2014, *Nature*) | Projects the intent vector onto the null-space orthogonal to the error axis $\vec{E}$. The avatar slides smoothly along safe trajectories instead of freezing abruptly. |
| **Lvl 4** | **PHASE VISCOSITY DAMPING** | Non-Linear Hydro-Damping | High Theta error scales non-linear fluid viscosity ($\nu = 1.0 + 4.0 \cdot \text{Error}$). Movement feels like pushing through heavy syrup. |
| **Lvl 5** | **SHANNON PHASE ENTROPY GATING** | Info-Theoretic Uncertainty | Calculates Shannon Phase Entropy ($H = -\sum p_e \ln p_e$) across 120 edges. Gates movement when phase distribution is chaotic ($H_{\text{norm}} > 0.82$). |
| **Lvl 6** | **KURAMOTO DESYNCHRONIZATION** | Softbody Phase Collapse | Randomizes 16 node phases ($\Delta \phi \sim \text{Uniform}(-\pi, \pi)$) on error, causing the softbody to collapse and physically lose hydrodynamic thrust. |
| **Lvl 7** | **REWP ADAPTIVE K_AUTO FLOW** | Dopaminergic Gain Flow | Smoothly blends intent vectors based on RewP Alpha resonance ($K_{\text{auto}}$). |
| **Lvl 8** | **120-DoF UN-COLLAPSED CONNECTOME** | 120 Independent Edges | Disables 2D vector collapsing. Each of the 120 electrode pairs independently scales its own spring rest-length and fluid jet vector. |
| **Lvl 9** | **THETA-GAMMA PAC PHASE MANIFOLD** | Lisman-Idiart Phase Sorting | Sorts Gamma bursts into Future Intent (Theta Peak) vs Past Error (Theta Trough) for full-spectrum manifold navigation. |

---

## 🎨 4. TOPOLOGICAL STRUCTURAL NEUROFEEDBACK & VISUALS

To give the brain instant visual feedback of its internal error-monitoring networks ("learning to learn"), the Slime Avatar's 16-node connectome serves as a direct topological mirror:

```text
               ( Outer Motor Ring: 12 Nodes )  <-- Green = Confirm, Amber = Rotor, Grey = Idle
              /                                \
             /      [ Inner ACC Hub: 4 Nodes ]  \  <-- Red = ERN Veto, Cyan = RewP, Gold = SMR
            |                (  ●  )             |
             \               /  │  \            /
              \             /   │   \          /
               (────────────    ▼    ─────────)
                      [ 16-Node Tensor Starburst ]  <-- 120-DoF Un-collapsed Local Rays
```

1. **16-Node Tensor Starburst (Levels 7, 8, 9):** Replaces the single 2D laser with 16 independent directional force rays radiating from each vertex, showing the 120-dimensional force cloud.
2. **Inner Ring Nodes (`ADC1_AIN5P`, `ADC1_AIN2P`, `ADC2_AIN2P`, `ADC2_AIN5P`):**
   - **Crimson Red:** ERN Theta Error Veto active.
   - **Cyan / Azure:** RewP Alpha Confirmation active.
   - **Bright Gold:** SMR Focused Readiness active.
3. **Outer Ring Nodes (12 Motor Pins):**
   - **Emerald Green:** Active kinetic movement execution.
   - **Amber Gold:** High-Gamma phase curl (trajectory re-planning rotor).
4. **120 Connectome Spring Links:** Rendered in real-time with thickness and color proportional to each edge's individual $\text{ciPLV}_e$ phase locking value.

---

## 🔬 5. PEER-REVIEWED SCIENTIFIC CITATIONS & DOIS

Every mathematical transformation in this engine is grounded in peer-reviewed neuroscience literature:

1. **Corrected Imaginary Phase Locking Value (ciPLV):**
   Isolates genuine non-zero-lag synaptic phase-locking across 120 pogo-pin pairs while completely eliminating zero-lag volume conduction artifacts on 26 mm micro-arrays:
   $$\text{ciPLV}_{i,j}(f) = \frac{\text{Im}(\langle e^{-i(\phi_i(f,t) - \phi_j(f,t))} \rangle)}{\sqrt{1 - \text{Re}(\langle e^{-i(\phi_i(f,t) - \phi_j(f,t))} \rangle)^2}}$$
   > *Bruña, R., Maestú, F., & Pereda, E. (2018). Phase locking value revisited: teaching new tricks to an old dog. Journal of Neural Engineering, 15(5), 056011.* **[DOI: 10.1088/1741-2552/aacfe4](https://doi.org/10.1088/1741-2552/aacfe4)**

2. **Null-Space Orthogonal Motor Control:**
   Demonstrates that cortical motor preparation and error re-planning occur in a "Null-Space" orthogonal to movement execution, preventing premature muscle contraction:
   > *Kaufman, M. T., Churchland, M. M., Ryu, S. I., & Shenoy, K. V. (2014). Cortical activity in the null space: permitting preparation without movement. Nature Neuroscience, 17(3), 440–448.* **[DOI: 10.1038/nn.3643](https://doi.org/10.1038/nn.3643)**

3. **Error-Related Negativity (ERN) & Theta Phase Reset:**
   dACC performance monitoring generates rapid phase resets in the theta band (4–8 Hz) upon detecting mismatches between motor intent and target goals:
   > *Cavanagh, J. F., Cohen, M. X., & Allen, J. J. (2009). Prelude to and resolution of an error: EEG phase synchrony reveals cognitive control dynamics during action monitoring. NeuroImage, 45(4), 1168-1177.* **[DOI: 10.1016/j.neuroimage.2009.04.018](https://doi.org/10.1016/j.neuroimage.2009.04.018)**

4. **Working Memory 2.0 & Theta-Gamma PAC Phase Sorting:**
   Deep layer Alpha/Beta (8–30 Hz) provides top-down gating, while Theta-Gamma Phase-Amplitude Coupling sorts intended future plans (Theta Peak) from past error feedback (Theta Trough):
   > *Miller, E. K., Lundqvist, M., & Bastos, A. M. (2018). Working Memory 2.0. Neuron, 100(2), 463–475.* **[DOI: 10.1016/j.neuron.2018.09.023](https://doi.org/10.1016/j.neuron.2018.09.023)**  
   > *Lisman, J. E., & Idiart, M. A. (1995). Storage of 7 +/- 2 short-term memories in oscillatory subcycles. Science, 267(5203), 1512–1515.* **[DOI: 10.1126/science.7878473](https://doi.org/10.1126/science.7878473)**

5. **Beta Oscillations in Voluntary Motor Control:**
   Cortico-muscular coherence occurs predominantly in the Beta band (18–36 Hz) during voluntary force regulation and kinetic state hold:
   > *Baker, S. N. (2007). Oscillatory interactions between sensorimotor cortex and the periphery. The Journal of Physiology, 580(2), 357–363.* **[DOI: 10.1113/jphysiol.2007.134833](https://doi.org/10.1113/jphysiol.2007.134833)**

6. **Reward Positivity (RewP) & Reinforcement Learning:**
   Dopaminergic confirmation signals enhance alpha/beta inter-ring resonance when actions align with internal intentions:
   > *Holroyd, C. B., & Coles, M. G. (2002). The neural basis of human error processing: reinforcement learning, dopamine, and the error-related negativity. Psychological Review, 109(4), 679–709.* **[DOI: 10.1037/0033-295X.109.4.679](https://doi.org/10.1037/0033-295X.109.4.679)**

7. **High-Gamma Phase Dynamics in Action Re-Planning:**
   Intracranial studies demonstrate that local motor re-planning triggers high-gamma (60–90 Hz) phase dynamics in motor cortex within milliseconds:
   > *Völker, A. C., et al. (2018). The dynamics of error processing in the human brain as reflected by high-gamma activity in noninvasive and intracranial EEG. Frontiers in Human Neuroscience, 12, 333.* **[DOI: 10.3389/fnhum.2018.00333](https://doi.org/10.3389/fnhum.2018.00333)**

8. **Information-Theoretic Phase Entropy:**
   Uses Shannon Entropy across multi-channel phase distributions to measure brain state synchronization vs. chaotic noise:
   > *Tass, P., et al. (1998). Detection of n:m Phase Locking from Noisy Data: Application to Magnetoencephalography. Physical Review Letters, 81(15), 3291–3294.* **[DOI: 10.1103/PhysRevLett.81.3291](https://doi.org/10.1103/PhysRevLett.81.3291)**

---

## 🛠️ 6. LAUNCHING THE ENGINE

### Installation
```bash
git clone https://github.com/neuroidss/phase_vortex_autobattler.git
cd phase_vortex_autobattler
pip install torch pygame numpy bleak pylsl
```

### Running Locations

#### 1. Labyrinth Cultivation Location (Procedural Navigation & Neurofeedback)
```bash
python main.py
# Press 'M' to switch to Labyrinth Mode
```

#### 2. Campaign Boss Arena Location (Squad Battles & Boss Fights)
```bash
python main.py
# Press 'B' to switch to Boss Arena Mode
```

### Controls & BCI Hotkeys
* **M Key:** Load Procedural Labyrinth.
* **B Key:** Load Campaign Boss Arena.
* **C / 4 Key:** Toggle Camera Orientation (`Screen 2D` vs `Heading-Locked`).
* **T Key:** Toggle BCI Confirmation Mode (`Smart Auto-Confirm` vs `Manual Trigger`).
* **Keys 0–9:** Switch BCI Experimental Veto Levels (Lvl 0 Raw Beta to Lvl 9 Theta-Gamma PAC Manifold).
* **G / TAB Key:** Toggle Input Source (`Gamepad` vs `Real EEG`).
* **R Key:** Reset current location.
* **ESC Key:** Exit / Unlock mouse cursor.

---

## 📜 LICENSE
Licensed under the **GNU Affero General Public License v3.0 (AGPLv3)**. See [LICENSE](LICENSE) for full details.

