# 🌌 EXOCORTEX PHASE VORTEX AUTOBATTLER
> **Substrate-Native Cortical AI & Viscoelastic Wave Physics Engine**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-Accelerated-76B900.svg?style=flat&logo=nvidia)](https://developer.nvidia.com/cuda-zone)
[![License](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)

An experimental **Substrate-Native Tactical Auto-Battler** powered by non-linear 2D hydrodynamics (Navier-Stokes), complex-valued wave equations (Ginzburg-Landau / NLSE), and coupled phase synchronization (Kuramoto Model).

Unlike traditional game AI that relies on CPU-side state machines (`if/else`), pathfinding trees, or discrete state loops, **the artificial intelligence in this engine is a self-sustaining physical process evaluated directly on the GPU**. The 2D fluid medium acts as a continuous cortical surface, and the 16-node softbody actors (modeling 26mm FreeEEG16-alpha2 micro-electrode arrays) behave as physical probes and effectors guided by tensor field gradients.

[bot vs bot](https://drive.google.com/file/d/1vfLzEZzu9t_BaAbBm9M5Unkwvk7KsAzc/view)

---

## 📸 SYSTEM PREVIEW & LIVE TELEMETRY

```
[ALLIANCE POWER: 56328]  VS  [HORDE POWER: 29242]
+-------------------------------------------------------------------+
|  [Gabriel Aegis]  ──(Target Lock)──>  [Hundun Guard]             |
|   (Tank / Shield)                    (Phase Burst Emission)       |
|                                                                   |
|   [Lilith Abyss]  <──(Kiting Flow)───  [Lich Thrall]              |
|   (Mage / Beam)                      (High Gamma Threat)          |
|                                                                   |
|  * 100% Vectorized PyTorch Operations (Zero CUDA Sync Bottlenecks)|
|  * 60 FPS Real-time Fluid Dynamics + Kuramoto Phase Transitions   |
+-------------------------------------------------------------------+
```

---

## 🔬 NEUROSCIENTIFIC & PHYSICAL ARCHITECTURE

### 1. Substrate-Native Morphological AI (Tensor Chemotaxis)
The traditional CPU AI loop is completely eliminated. AI movement and decision-making emerge from **Tensor Chemotaxis**:
* **Emission (Writing to the Field):** Actors physically write their health distress into the **Theta band (4–8 Hz)** and their threat/power into the **Gamma band (60–100 Hz)** across a 2D tensor grid ($128 \times 128$).
* **Tensor Gravity & Diffusion:** Fast GPU pooling (`F.avg_pool2d`) diffuses the spectral energy across space. Spatial gradients ($\nabla \Psi$) are calculated in parallel via PyTorch tensor operations.
* **Affinity Matrix:** Each character class (Tank, Mage, Fighter, Healer) possesses a class-specific **Affinity Weight Matrix**. The steering vector is computed directly as the dot product of the class affinity matrix and the local physical field gradients:
$$\vec{F}\_{\text{steer}} = w\_{\gamma} \nabla \Psi\_{\text{gamma}} + w\_{\theta} \nabla \Psi\_{\text{theta}} + w\_{\alpha} \nabla \Psi\_{\text{alpha}} + w\_{\text{fluid}} \vec{u}$$

### 2. Working Memory 2.0 & Laminar Rhythms
Based on the framework proposed by **Miller et al. (2018)**:
* **Deep Layers ($L_{\text{DEEP}}$ - Alpha/Beta 8–30 Hz):** Represent top-down goal states, squad cohesion, and rule enforcement. Healthy units emit **Alpha waves** to establish squad mass, allowing backline Mages and Healers to hide behind Tanks.
* **Superficial Layers ($L_{\text{SUP}}$ - Gamma 60–100 Hz):** Carry bottom-up sensory information, attacks, and threat signatures.
* **Gating:** High deep-layer inhibition modulates superficial gamma expressions, giving rise to natural kiting, screening, and squad formation.

### 3. Kuramoto Phase Oscillators (Attack Triggers)
Skill cooldowns are replaced by **Kuramoto Coupled Phase Synchronization**. Each 16-node softbody actor contains ring-coupled phase oscillators:
$$\frac{d\theta_i}{dt} = \omega_0 + K_{\text{sync}} \sum_{j=1}^{16} \sin(\theta_j - \theta_i)$$
* **Phase Transition:** When local excitation (field threat + target lock) drives the Kuramoto order parameter (coherence $R$) above the critical threshold ($R > 0.95$), a **Phase Burst** is triggered.
* **Action:** The actor casts its weapon (launching a Soliton wave or beam), and its node phases immediately scramble (desynchronize), mimicking post-spike refractory periods.

### 4. Thousand Brains Heterarchy & 26mm Micro-Arrays
Derived from **Hawkins et al. (2025)**:
* Each 16-node softbody represents a physical **FreeEEG16-alpha2** electrode array with a 26mm footprint.
* Cortical columns (nodes) perform allocentric-to-egocentric pose transformations to align squad formation angles, maintain personal space via cubic boundary repulsion ($F_{\text{wall}} \propto -x^3$), and prevent clustering.

---

## ⚡ PERFORMANCE & GPU OPTIMIZATION

Traditional Python loops over game entities calling `.item()` or `grid_sample()` individually create massive CPU-GPU synchronization bottlenecks. This engine solves performance through **Complete Tensor Vectorization**:

* **Batched Field Operations:** Field diffusion, gradient calculations, and fluid advection are computed in $O(1)$ operations relative to unit count.
* **Batched Distance Matrices:** Pairwise softbody collisions and anti-clumping repulsions are resolved in a single CUDA kernel using `torch.cdist`.
* **Zero CPU Wait-States:** All physics, phase updates, and steering vectors remain in GPU memory tensor space during the execution cycle.

---

## 📚 SCIENTIFIC REFERENCES & DOIs

1. **Hawkins, J., Leadholm, N., & Clay, V. (2025).** *Hierarchy or Heterarchy? A Theory of Long-Range Connections for the Sensorimotor Brain.* Thousand Brains Project Preprint.
   * **arXiv / Paper:** [arXiv:2507.05888](https://arxiv.org/abs/2507.05888)

2. **Miller, E. K., Lundqvist, M., & Bastos, A. M. (2018).** *Working Memory 2.0.* Neuron, 100(2), 463-475.
   * **DOI:** [10.1016/j.neuron.2018.09.023](https://doi.org/10.1016/j.neuron.2018.09.023)

3. **Bruña, R., Maestú, F., & Pereda, E. (2018).** *Phase locking value revisited: teaching new tricks to an old dog.* Journal of Neural Engineering, 15(5), 056011.
   * **DOI:** [10.1088/1741-2552/aacfe4](https://doi.org/10.1088/1741-2552/aacfe4)

4. **Kuramoto, Y. (1984).** *Chemical Oscillations, Waves, and Turbulence.* Springer Series in Synergetics, Vol. 19.
   * **DOI:** [10.1007/978-3-642-69689-3](https://doi.org/10.1007/978-3-642-69689-3)

5. **Ermentrout, B., & Kleinfeld, D. (2001).** *Traveling electrical waves in cortex: insights from three phases of cortical computation.* Neuron, 29(1), 33-44.
   * **DOI:** [10.1016/S0896-6273(01)00178-7](https://doi.org/10.1016/S0896-6273(01)00178-7)

---

## 🛠️ INSTALLATION & RUNNING

### Prerequisites
* Python 3.10+
* PyTorch 2.0+ (CUDA supported recommended)
* Pygame
* NumPy

### Installation
```bash
git clone https://github.com/neuroidss/phase_vortex_autobattler.git
cd phase_vortex_autobattler
pip install torch pygame numpy
```

### Launching the Autobattler
```bash
python main.py
```

* **R Key:** Reset match / Generate new seeds.
* **ESC Key:** Exit simulation.

---

## 📜 LICENSE
Licensed under the **GNU Affero General Public License v3.0 (AGPLv3)**. See [LICENSE](LICENSE) for full details.

