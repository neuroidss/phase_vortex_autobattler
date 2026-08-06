# 🌌 EXOCORTEX PHASE VORTEX ENGINE
> **Substrate-Native Cortical AI, 16ms Phase-Topology Error Veto & 120-DoF Connectome Physics Engine**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-Accelerated-76B900.svg?style=flat&logo=nvidia)](https://developer.nvidia.com/cuda-zone)
[![License](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)

An experimental **Substrate-Native BCI Esports & Labyrinth Exploration Engine** powered by multi-layer complex wave equations ($2 \times 2 \times 8 \times 2 \times 128 \times 128$ `psi` tensor), non-linear hydrodynamics (Navier-Stokes with 3D vortex stretching), and coupled 120-edge Kuramoto phase synchronization.

---

## ⚡ 1. ZERO-LATENCY PHASE TOPOLOGY & GATED EXECUTION (ANTI-DRIFT ENGINE)

Operating on a 26 mm footprint (*FreeEEG16-alpha2*), volume conduction renders raw EEG amplitudes virtually uniform across all 16 electrodes. Any amplitude variance is predominantly muscle noise (EMG) or impedance mismatch.

To achieve robust real-time BCI control, the engine operates **100% in the Phase Domain**, extracting non-zero-lag phase differences ($\sin(\Delta\theta)$ via `ciPLV`) without amplitude weighting.

```
                  [ Outer Ring: 12 Electrodes ]
                       ( O   O   O   O )
                  ( O  [ Inner Ring: 4 ]  O )  <-- Nodes [2, 5, 10, 13]
                  ( O   ( O   O   O )   O )       Deep Cortical Projection (Cz/FCz)
                       ( O   O   O   O )
```

### The 3 Spectral Phase Layers (16ms Sliding FFT Window):
1. **18–36 Hz Beta Phase Gradient ($\vec{V}_{\text{ghost}}$):**
   Calculated by weighting cross-spectral phase differences across all 120 electrode pairs against spatial coordinate deltas ($dX, dY$).
   * **Function:** Generates the real-time **Ghost Intent Laser Vector** radiating from the avatar, showing the brain's 2D intended direction at 60 FPS (16 ms).
2. **4–8 Hz Theta Radial Divergence ($E_{\text{global}}$ / ERN):**
   Calculated specifically across pairs between the **4 Inner Nodes** (`[2, 5, 10, 13]`) and the **12 Outer Ring Nodes**.
   * **Function:** Detects deep Medial Frontal / Anterior Cingulate Cortex (ACC) conflict. When $E_{\text{global}}$ exceeds threshold or the Ghost Vector points into a wall, the engine engages **Gated Veto (Freeze)**:
     $$\vec{V}_{\text{avatar}} = 0.0$$
   * **Result:** Zero Unintended Drift. The avatar freezes dead in place, while the Ghost Laser continues rotating in real time (16ms), enabling continuous operant conditioning learning without making collisions.
3. **60–90 Hz High-Gamma Phase Curl ($U_{\text{local}}$ / Intent Update):**
   Calculated as the rotational torque (vector curl $\oint \nabla \theta \cdot d\vec{l}$) along the 12 Outer Ring Nodes.
   * **Function:** Detects local motor re-planning in the premotor cortex (SMA). Triggers unblocking and sensitivity boosts for rapid, sharp directional changes.

---

## 🔬 2. PEER-REVIEWED NEUROSCIENTIFIC FOUNDATIONS & DOIs

Every mathematical transformation in this engine is grounded in peer-reviewed neuroscience:

1. **Corrected Imaginary Phase Locking Value (ciPLV):**
   Isolates genuine non-zero-lag synaptic phase-locking across 120 electrode pairs while completely eliminating zero-lag volume conduction artifacts on 26 mm micro-arrays:
   $$\text{ciPLV}_{i,j}(f) = \frac{\text{Im}(\langle e^{-i(\phi_i(f,t) - \phi_j(f,t))} \rangle)}{\sqrt{1 - \text{Re}(\langle e^{-i(\phi_i(f,t) - \phi_j(f,t))} \rangle)^2}}$$
   > *Bruña, R., Maestú, F., & Pereda, E. (2018). Phase locking value revisited: teaching new tricks to an old dog. Journal of Neural Engineering, 15(5), 056011.* **[DOI: 10.1088/1741-2552/aacfe4]**

2. **Error-Related Negativity (ERN) & Phase Resetting:**
   The ACC monitors performance and generates rapid phase resets in the theta band (4–8 Hz) upon detecting mismatches between descending motor commands and target goals:
   > *Cavanagh, J. F., Cohen, M. X., & Allen, J. J. (2009). Prelude to and resolution of an error: EEG phase synchrony reveals cognitive control dynamics during action monitoring. NeuroImage, 45(4), 1168-1177.* **[DOI: 10.1016/j.neuroimage.2009.04.018]**

3. **High-Gamma Phase Dynamics in Human Action Monitoring:**
   Intracranial ECoG/iEEG studies demonstrate that local motor re-planning and conscious error updating trigger high-gamma (60–90 Hz) phase dynamics in the SMA within milliseconds:
   > *Völker, A. C., et al. (2018). The dynamics of error processing in the human brain as reflected by high-gamma activity in noninvasive and intracranial EEG. Frontiers in Human Neuroscience, 12, 333.* **[DOI: 10.3389/fnhum.2018.00333]**

4. **Working Memory 2.0 & Laminar Rhythms:**
   Deep layer Alpha/Beta (8–30 Hz) provides top-down gating and status-quo maintenance, while superficial layer Gamma (30–100 Hz) carries bottom-up prediction errors:
   > *Miller, E. K., Lundqvist, M., & Bastos, A. M. (2018). Working Memory 2.0. Neuron, 100(2), 463–475.* **[DOI: 10.1016/j.neuron.2018.09.023]**

5. **Reward Positivity (RewP) & Reinforcement Learning:**
    Dopaminergic reward signals suppress theta divergence and enhance alpha/beta inter-ring resonance when actions align with internal intentions:
   > *Holroyd, C. B., & Coles, M. G. (2002). The neural basis of human error processing: reinforcement learning, dopamine, and the error-related negativity. Psychological Review, 109(4), 679–709.* **[DOI: 10.1037/0033-295X.109.4.679]**

6. **Asynchronous Gated BCI Execution:**
   Preventing false positives during non-control states using two-stage intent preview and threshold gating:
   > *Millán, J. d. R., et al. (2010). Non-invasive brain-computer interfaces for motor rehabilitation and device control. IEEE Reviews in Biomedical Engineering, 3, 86–98.* **[DOI: 10.1109/RBME.2010.2082539]**

---

## 🚀 3. PROPOSED ADVANCED ERROR PROCESSING EXTENSIONS (ROADMAP)

To further refine neuro-control and resolve "unclear" brain states without requiring user training, the following advanced processing mechanisms are architected:

### A. Cross-Frequency Phase-Phase Coupling (CFP-Coupling)
Currently, Theta divergence (4–8 Hz) and High-Gamma curl (60–90 Hz) are calculated independently.
* **Proposed Extension:** Calculate $n:m$ phase locking (e.g., $1:10$ phase-phase coupling) between the phase angle of the 6 Hz Theta wave and the envelope phase of the 80 Hz Gamma wave:
$$
\text{CFP}_{\theta,\gamma} = \left| \left\langle e^{i \left( \phi_\theta(t) - \frac{f_\theta}{f_\gamma} \phi_\gamma(t) \right) } \right\rangle \right|
$$
* **Benefit:** Differentiates casual motor jitter (low CFP) from genuine conscious frustration / error perception (high CFP).

### B. Reward Positivity (RewP) Anti-ERN Auto-Tuning
* **Proposed Extension:** Track 10–15 Hz Mu/Alpha phase resonance across the inner/outer rings. When the player feels "In Control" (Flow State / RewP), the system automatically lowers the veto threshold, transitioning from Gated Mode ($V=0$) to Free-Drive Mode ($V=V_{\text{raw}}$).

### C. In-Game Avatar Orbital Telemetry HUD
* **Problem:** Text logs displayed at the top or side of the screen force the user to look away from the avatar, disrupting foveal focus and breaking neurofeedback.
* **Solution (Avatar Orbital Telemetry):** All analytics are mapped directly onto neon rings around the avatar body:

```
                      ( Outer High-Gamma Torque Ring )  <-- Spins CW/CCW
                     /                                \
                    /     [ Inner Theta Error Ring ]   \  <-- Red = Veto, Green = Free
                   |             (  ●  )                |
                    \            /  │  \               /
                     \          /   │   \             /
                      (─────────    ▼    ────────────)
                             [ Ghost Intent Laser ]     <-- Rotates 360° in 16ms
```

1. **Ghost Intent Laser:** Projects 16ms Beta phase vector direction ($\vec{V}_{\text{ghost}}$) as a bright yellow laser from the avatar's core.
2. **Inner Aura Shield:** Glows **Bright Red** when `theta_div` triggers a Veto (freezing movement), and **Cyan/Green** during normal advance.
3. **Outer Spinning Halo:** Rotates clockwise or counter-clockwise according to `gamma_rot`, indicating local motor re-planning intensity.

---

## 🛠️ 4. LAUNCHING THE ENGINE

### Installation
```bash
git clone https://github.com/neuroidss/phase_vortex_autobattler.git
cd phase_vortex_autobattler
pip install torch pygame numpy bleak pylsl
```

### Running Locations

#### 1. Labyrinth Cultivation Location (Farming & BCI Training)
```bash
python main.py
# Press 'M' to switch to Labyrinth Mode
```

#### 2. Campaign Boss Arena Location (Squad Battles & Boss Fights)
```bash
python main.py
# Press 'B' to switch to Boss Arena Mode
```

### Hotkeys
* **M Key:** Load Labyrinth Trial Location.
* **B Key:** Load Boss Arena Location.
* **R Key:** Reset current location / Regenerate seeds.
* **ESC Key:** Exit / Unlock mouse cursor.

---

## 📜 LICENSE
Licensed under the **GNU Affero General Public License v3.0 (AGPLv3)**. See [LICENSE](LICENSE) for full details.

