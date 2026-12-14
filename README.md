<div align="center">

# 🐱 Min-Cat

## From Geometric Phase to Minimal Quadruped Aerial Righting

**Open Science Hackathon 2026 Project**

[![MuJoCo](https://img.shields.io/badge/Simulator-MuJoCo-00ADD8?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0id2hpdGUiPjxwYXRoIGQ9Ik0xMiAyTDIgN2wxMCA1IDEwLTVMMTIgMnoiLz48cGF0aCBkPSJNMiAxN2wxMCA1IDEwLTVNMiAxMmwxMCA1IDEwLTUiIGZpbGw9Im5vbmUiIHN0cm9rZT0id2hpdGUiIHN0cm9rZS13aWR0aD0iMiIvPjwvc3ZnPg==)](https://mujoco.org/)
[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)]()

---

</div>

## 📖 Overview

The falling cat problem — how a cat always lands on its feet with zero initial angular momentum — is a century-old puzzle in physics and a classic demonstration of **geometric phase** theory. By periodically changing its body shape (tracing a closed loop in "shape space"), a cat can achieve a net change in overall orientation.

This project systematically investigates the phenomenon **bottom-up**, starting from minimal models: beginning with a 2D planar quadruped, progressively extending to a 3D quadruped robot, a spine-augmented model, and finally trajectory optimization on a Mini-Cheetah-style platform. All simulations run on the MuJoCo physics engine, with the goal of connecting three foundational studies: the Kane & Scher two-body model, the Square Cat gauge theory, and the Mini Cheetah robotic implementation.

---

## 🌟 Key Results

<div align="center">

| Research Dimension | Core Finding | Quantitative Metric |
|:------------------:|:-------------|:-------------------:|
| 🧩 **2D Geometric Phase** | Rotation scales linearly with shape-loop area | **R² = 0.92** |
| 🚣 **3D Paddle Mode** | Novel paddling gait discovered for roll-axis righting | **~2° / cycle** |
| 🦴 **Spine-Augmented Model** | Single spine joint yields dramatic pitch righting improvement | **94× boost** |
| ⚡ **Trajectory Optimization** | Fourier parameterization + SLSQP-optimized righting gait | **177% improvement** |

</div>

> **Key Insight**: Spinal flexibility is the decisive factor in aerial righting efficiency — adding just one spine joint improves pitch righting by 94×, directly validating the core insight of the Kane & Scher two-body model.

---

## 📁 Project Structure

```
.
├── sim/
│   ├── models/                  # MuJoCo model files
│   │   ├── planar_quadruped_2d.xml    # 2D planar quadruped
│   │   ├── quadruped_3d.xml           # 3D quadruped robot (12 DOF)
│   │   ├── quadruped_3d_spine.xml     # 3D model with spine (14 DOF)
│   │   └── mini_cheetah.xml           # Mini-Cheetah-style model
│   │
│   ├── scripts/                 # Simulation & analysis scripts
│   │   ├── 01_free_fall_test.py        # Free fall baseline
│   │   ├── 02_controlled_righting.py   # Controlled righting experiments
│   │   ├── 03_geometric_phase_analysis.py  # 2D geometric phase analysis
│   │   ├── 04_visualize_animation.py   # Animation visualization
│   │   ├── 05_trajectory_optimization.py   # Trajectory optimization (v1)
│   │   ├── 06_curvature_field.py       # Curvature field visualization
│   │   ├── 06b_phase_analysis.py       # Shape comparison & phase analysis
│   │   ├── 07_3d_righting.py           # 3D righting mode exploration
│   │   ├── 07b_3d_paddle_analysis.py   # 3D paddle mode deep dive
│   │   ├── 08_gravity_fall.py          # Gravity fall experiments
│   │   ├── 09_mini_cheetah_falling_cat.py  # Mini Cheetah experiments
│   │   ├── 11_spine_geometric_phase.py # Spine model geometric phase
│   │   ├── 12_trajopt_ilqr.py          # Fourier trajectory optimization
│   │   └── viewer_*.py                 # Interactive viewer series
│   │
│   └── results/                 # Result figures & animations
│       ├── 03_geometric_phase_analysis.png
│       ├── 06b_phase_analysis.png
│       ├── 07b_3d_paddle_analysis.png
│       ├── 08_gravity_fall.png
│       ├── 11_spine_analysis.png
│       ├── 12_trajopt_ilqr.png
│       └── research_film_v2.mp4      # Research film (32s)
│
├── references/                  # Reference PDFs
│   ├── kane_scher_1969.pdf           # Kane & Scher (1969) — two-body cat model
│   ├── square_cat.pdf                # Shapere & Wilczek — Square Cat model
│   └── mini_cheetah_falling_cat.pdf  # Kurtz et al. (2022) — Mini Cheetah
│
├── paper_outline.md             # Paper outline & notes
├── paper.md                     # Full paper draft
└── README.md
```

---

## 🚀 Quick Start

### Requirements

- Python 3.8+
- MuJoCo 4.x

### Installation

```bash
pip install mujoco numpy scipy matplotlib glfw mujoco-python-viewer
```

### Run Core Experiments

```bash
cd sim/scripts

# ① 2D geometric phase verification (shape comparison + area law)
python3 06b_phase_analysis.py

# ② 3D paddle mode analysis (angular momentum + frequency independence)
python3 07b_3d_paddle_analysis.py

# ③ Spine model comparison (94× improvement validation)
python3 11_spine_geometric_phase.py

# ④ Trajectory optimization (Fourier + SLSQP)
python3 12_trajopt_ilqr.py

# ⑤ Interactive 3D viewer (keyboard control)
python3 viewer_3d_paddle.py
```

### Interactive Viewer Controls

| Key | Function |
|:---:|:---------|
| `Space` | Pause / resume |
| `M` | Toggle mode (paddle / tuck_twist / wobble) |
| `R` | Reset robot |
| `+` / `-` | Speed up / slow down |
| `Q` / `Esc` | Quit |

> **Note**: Avoid clicking inside the viewer window — it may cause crashes on some systems. Use keyboard controls instead.

---

## 🧭 Research Storyline

### Chapter 1: 2D Planar Model — Verifying Geometric Phase

> *"The area of the shape loop determines the rotation."*

Starting from the simplest 2D planar quadruped model (trunk + front/back legs), we systematically verify the core predictions of geometric phase theory:

- ✅ **Area law**: Net rotation scales linearly with shape-space loop area (R² = 0.92)
- ✅ **Figure-8 cancellation**: Figure-8 trajectories produce ~0° net rotation (positive and negative lobes cancel), exactly as theory predicts
- ✅ **Shape comparison**: Ellipse > Rectangle > Diamond — the ellipse is near-optimal

Average curvature is approximately 1.82 °/rad², qualitatively consistent with the Square Cat model.

### Chapter 2: 3D Quadruped — Discovering Paddle Mode

> *"The paddling gait — geometric phase in 3D space."*

Extending to a 12-DOF full 3D quadruped, we explored multiple gait patterns and discovered the **Paddle mode** to be most efficient:

- Each leg traces an ellipse in (abduction, flexion) space
- Right legs move clockwise, left legs counterclockwise, with front/back phase offset
- Produces ~2° of roll rotation per cycle

All geometric phase signatures hold: angular momentum conservation (L_total ≈ 0), frequency independence (~2–3°/cycle across 0.5–3 Hz), and linear per-cycle accumulation.

### Chapter 3: Spine-Augmented Model — 94× Efficiency Leap

> *"The spine is the key — Kane & Scher's prophecy fulfilled."*

Inspired by the Kane & Scher two-body model, we split the trunk in two and added a 2-DOF spine joint:

| Mode | No Spine | With Spine | Improvement |
|:----:|:--------:|:----------:|:-----------:|
| **Pitch** | ~0.01°/cycle | **~1.13°/cycle** | **94×** |
| **Roll** | ~5.5°/cycle | **~9.1°/cycle** | 65% |

**Core mechanism**: Spinal bending creates moment-of-inertia asymmetry between front and back halves — the front half tucks (smaller I, faster rotation), the back half extends (larger I, slower rotation), yielding net rotation over one cycle. This is precisely the mechanism Kane & Scher proposed in 1969.

### Chapter 4: Trajectory Optimization — 177% Performance Gain

> *"Let the optimal trajectory speak for itself."*

On a Mini-Cheetah-style model, we parameterized 4 hip-joint trajectories with Fourier series and used SLSQP optimization to maximize pitch rotation per cycle:

| Gait | Rotation per Cycle | Relative Gain |
|:----:|:------------------:|:-------------:|
| Sinusoidal scissor gait | 4.8° | Baseline |
| **Optimized trajectory** | **13.3°** | **+177%** |

The optimization discovered non-sinusoidal trajectories that more effectively exploit the curvature field, demonstrating that for complex models, simple periodic gaits are far from optimal. This result echoes the DDP optimization findings of Kurtz et al. on the Mini Cheetah hardware.

---

## 📚 References

| # | Paper | Core Contribution |
|:-:|:------|:------------------|
| 1 | **Kane & Scher (1969)** <br/>*A dynamical explanation of the falling cat phenomenon* <br/>Int. J. Solids Structures | Classic two-body cat model — first dynamical explanation of falling cat righting, proposing the central role of spinal bending |
| 2 | **Shapere & Wilczek (1989)** <br/>*Gauge kinematics of deformable bodies* <br/>Am. J. Phys. | Square Cat minimal model — reformulates the falling cat problem in gauge theory language, deriving analytic curvature tensors |
| 3 | **Kurtz et al. (2022)** <br/>*Mini Cheetah, the Falling Cat* <br/>IEEE ICRA | First quadruped robot hardware implementation — DDP trajectory optimization + learned reflex network, achieving 90° righting from 3m fall |

---

## 👥 Team

| Role | Responsibility |
|:----:|:---------------|
| 🔢 **Theory Lead** | Geometric phase theory, mathematical derivation |
| 🤖 **Simulation Lead** | MuJoCo simulation, trajectory optimization |
| 📝 **Writing Lead** | Paper outline & drafting |

*Open Science Hackathon 2026*

---

<div align="center">

**From a falling cat, to the deep world of geometric phase.** 🐱 → 🧮 → 🤖

</div>
