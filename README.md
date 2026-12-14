# Min-Cat: A Minimal Model Study of the Falling Cat Problem

> **Open Science Hackathon 2026 Project**

Can a robot right itself mid-air, just like a cat? We study the falling cat problem from the perspective of **geometric phase**, starting from minimal 2D models and extending to a 3D quadruped robot simulated in MuJoCo.

## 🎯 Project Overview

The falling cat problem — how cats always land on their feet despite zero initial angular momentum — is a classic demonstration of **geometric phase** (also known as the Hannay angle / Berry phase for mechanical systems). By cyclically deforming its body (tracing a closed loop in "shape space"), the cat achieves a net change in overall orientation.

We systematically investigate this phenomenon:

| Layer | Model | DOF | Key Finding |
|-------|-------|-----|-------------|
| **2D Planar** | Planar quadruped (front + back leg) | 2 shape vars | Δθ ∝ loop area (R²=0.92), ellipse is near-optimal |
| **3D Quadruped** | Full 3D quadruped (12 joints) | 12 shape vars | "Paddle" gait generates ~2° roll rotation per cycle |

## 📁 Repository Structure

```
.
├── sim/
│   ├── models/                  # MuJoCo model XML files
│   │   ├── planar_quadruped_2d.xml   # 2D planar model
│   │   └── quadruped_3d.xml          # 3D quadruped model
│   ├── scripts/                 # Simulation & analysis scripts
│   │   ├── 01_free_fall_test.py
│   │   ├── 02_controlled_righting.py
│   │   ├── 03_geometric_phase_analysis.py
│   │   ├── 05b_traj_opt_v2.py        # Trajectory optimization
│   │   ├── 06b_phase_analysis.py     # Shape comparison & curvature
│   │   ├── 07_3d_righting.py         # 3D righting modes
│   │   ├── 07b_3d_paddle_analysis.py # 3D paddle mode analysis
│   │   ├── viewer_safe.py            # 2D interactive viewer
│   │   └── viewer_3d_paddle.py       # 3D interactive viewer
│   └── results/                 # Generated figures & animations
├── references/                  # Key papers
│   ├── kane_scher_1969.pdf           # Classic 2-body cat model
│   ├── square_cat.pdf                # Square Cat minimal model
│   └── mini_cheetah_falling_cat.pdf  # Mini Cheetah robot implementation
├── paper_outline.md             # Paper draft & outline
└── README.md
```

## 🚀 Getting Started

### Prerequisites

```bash
pip install mujoco numpy scipy matplotlib glfw mujoco-python-viewer
```

### Run Simulations

```bash
cd sim/scripts

# 2D geometric phase analysis
python3 06b_phase_analysis.py

# 3D paddle mode analysis
python3 07b_3d_paddle_analysis.py

# Interactive 3D viewer (keyboard controlled)
python3 viewer_3d_paddle.py
```

### Viewer Controls

| Key | Action |
|-----|--------|
| `Space` | Pause / resume |
| `M` | Switch mode (paddle / tuck_twist / wobble) |
| `R` | Reset robot |
| `+` / `-` | Speed up / slow down |
| `Q` / `Esc` | Quit |

> ⚠️ Avoid clicking inside the viewer window — it may crash on some systems. Use keyboard controls instead.

## 📊 Key Results

### 2D Planar Model
- **Geometric phase verified**: Net rotation scales linearly with loop area (R² = 0.92)
- **Average curvature**: ~1.82 °/rad²
- **Shape efficiency**: Ellipse (2.32 °/rad²) > Rectangle (1.91) > Diamond (1.89)
- **Figure-8 test**: ~0° rotation (area cancellation, as predicted)
- **Trajectory optimization**: Ellipse is near-optimal (curvature field relatively uniform)

### 3D Quadruped Model
- **Paddle mode**: ~2° roll rotation per cycle
- **Angular momentum conserved**: Total L ≈ 0 throughout
- **Frequency independent**: 1.8–2.9 °/cycle across 0.5–3 Hz
- **Amplitude scaling**: Sub-linear growth with leg amplitude
- **Best mode**: Paddle >> Tuck-twist > Wobble

## 📚 References

1. **Kane & Scher (1969)** — *A dynamical explanation of the falling cat phenomenon* — Classic 2-body model
2. **Putterman & Raz (2008)** — *The Square Cat* — Minimal 2D gauge theory model
3. **Kurtz et al. (2022)** — *Mini Cheetah, the Falling Cat* — Trajectory optimization + ML on real robot

## 🤝 Team

- **Math member** — Geometric phase theory
- **Simulation lead** — MuJoCo simulation, trajectory optimization
- TBD...

## 📝 License

TBD
