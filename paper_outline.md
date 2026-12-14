# Min-Model Analysis of the Falling Cat Problem:
## Geometric Phase from 2D Planar Model to 3D Quadruped Robot

*Open Science Hackathon Project*

---

## 0. Team & Roles

- **Math member**: Geometric phase theory, mathematical derivations
- **Member 1 (you)**: MuJoCo simulation, trajectory optimization, 2D model
- **Member 2**: 
- **Member 3**: 

---

## 1. Abstract

The falling cat problem — how a cat always lands on its feet despite zero initial angular momentum — has fascinated physicists for over a century. While the geometric phase framework provides a theoretical explanation, practical verification on robotic systems remains challenging, and the question of *minimal* internal degrees of freedom remains open. We present a minimal-model analysis of the falling cat problem using both a 2D planar quadruped and a 3D quadruped robot simulated in MuJoCo.

**Our contributions:**
1. We verify the geometric phase theory in a 2D planar quadruped model, confirming that net body rotation scales linearly with the area of the closed loop in shape space (R² = 0.92).
2. We systematically compare different shape trajectories (ellipse, rectangle, diamond, figure-8) and find that the ellipse is near-optimal for rotation efficiency, consistent with a relatively uniform curvature field.
3. We extend the analysis to a 3D quadruped model and discover a "paddle" gait that generates roll-axis geometric phase, with ~2° of rotation per cycle.
4. We confirm key signatures of geometric phase: angular momentum conservation, frequency-independent rotation per cycle, and consistent per-cycle rotation.

**Keywords**: falling cat problem, geometric phase, nonholonomic systems, quadruped robots, MuJoCo simulation

---

## 2. Introduction

### 2.1 The Falling Cat Problem
- Classic problem: a cat released upside-down can right itself mid-air despite zero initial angular momentum
- First systematically studied by Marey (1894) with chronophotography
- Explanations evolved from "tail as rotor" to body deformation models
- Kane & Scher (1969): two-body model with variable moment of inertia
- Montgomery (1990): connection to gauge theory and geometric phase

### 2.2 Geometric Phase Framework
- System has shape variables (internal configuration) and orientation variables (external)
- Zero angular momentum constraint defines a connection on the shape space
- Parallel transport around a closed loop in shape space results in net orientation change = geometric phase
- Δθ = ∫∫_A F(s₁,s₂) ds₁ds₂, where F is the curvature (gauge field strength)

### 2.3 Our Approach
- **Bottom-up**: Start with minimal models and gradually add complexity
- **Question**: What is the minimal set of internal degrees of freedom needed for self-righting?
- **Method**: MuJoCo simulation with PD-controlled joints, zero gravity
- **Extent**: 2D planar (pitch rotation) → 3D (roll/yaw rotation)

---

## 3. Theory

### 3.1 Geometric Phase in a Nutshell
- Configuration space Q = shape space S × orientation group G
- Symmetry: G acts on Q (body rotation doesn't change physics)
- Constraint: zero angular momentum (defines horizontal distribution)
- Holonomy: parallel transport around closed loop in S → element of G
- For 2D planar case (G = SO(2)):
  Δθ = ∮ A₁ ds₁ + A₂ ds₂ = ∫∫ (∂A₂/∂s₁ - ∂A₁/∂s₂) ds₁ds₂ = ∫∫ F ds₁ds₂

### 3.2 The Square Cat Model (Wilczek & Shapere)
- Two rectangular "bobs" connected by a joint
- Shape variables: bend angle θ and twist angle φ
- Analytic expression for curvature
- One shape variable is insufficient; at least two needed

### 3.3 Our Model: Planar Quadruped
- Extends the Square Cat idea to a quadruped
- Shape variables: s₁ (front leg angle), s₂ (back leg angle)
- Both legs move periodically → closed loop in (s₁,s₂) space
- Expect net pitch rotation per cycle

---

## 4. Methods

### 4.1 2D Planar Quadruped Model
- 1 trunk + 2 legs (front/back)
- Each leg: 2 joints (hip + knee)
- 2 shape variables (front leg s₁, back leg s₂)
- PD control for trajectory tracking
- Zero gravity (pure geometric phase, no confounding effects)

**Model parameters:**
- Trunk mass: 2.0 kg
- Leg mass: ~0.3 kg each
- Joint limits: ±1.57 rad (hip), -2.5 to 0.5 rad (knee)

### 4.2 3D Quadruped Model
- 1 trunk + 4 legs (FR/FL/BR/BL)
- Each leg: 3 joints (hip abduction + hip flexion + knee)
- 12 actuated joints total
- Full 3D orientation (roll/pitch/yaw)

### 4.3 Simulation Setup
- Engine: MuJoCo 3.17
- Timestep: 0.002 s
- Control: PD (kp=1000, kd=30 for high-fidelity tracking)
- Zero gravity for geometric phase measurements
- Measurements: body orientation via quaternion → Euler angles

### 4.4 Trajectory Optimization
- Parameterization: Fourier series (2nd-3rd order)
- Optimizer: SLSQP (scipy.optimize)
- Objective: maximize |Δθ| per cycle
- Constraint: joint angle limits

---

## 5. Results

### 5.1 2D Planar Model: Geometric Phase Verification

**Experiment 1: Rotation vs Loop Area (Ellipse Trajectories)**
- Varied ellipse amplitude from 0.1 to 0.9 rad
- Measured net pitch rotation after one full cycle
- **Result**: Linear relationship Δθ = F_avg × Area (R² = 0.92)
- Average curvature F_avg ≈ 1.82 °/rad²

**Experiment 2: Shape Comparison (Same Area)**
- Tested 4 shapes with comparable area:
  - Ellipse: 2.32 °/rad² (highest efficiency)
  - Rectangle: 1.91 °/rad²
  - Diamond: 1.89 °/rad²
  - Figure-8: ~0° (area cancels out, as predicted)
- **Result**: Ellipse is most efficient; shape matters but less than area

**Experiment 3: Trajectory Optimization**
- Fourier parameterization (3rd order, 12 variables)
- SLSQP optimization from ellipse initial guess
- **Result**: No significant improvement over ellipse
- **Interpretation**: Curvature field is relatively uniform, so ellipse (maximum area for given amplitude constraint) is near-optimal

### 5.2 2D Planar Model: Gravity Righting
- Robot dropped from 3m height with -90° initial pitch
- Legs execute periodic elliptical motion
- **Result**: Robot successfully rights itself, landing with ~1° pitch
- Demonstrates practical application of geometric phase

### 5.3 3D Model: Paddle Mode Geometric Phase

**Experiment 1: Paddle Gait Discovery**
- Tested 3 gaits: tuck-twist, paddle, wobble
- **Paddle mode**: each leg moves in a circular (ellipsoidal) trajectory
- Result: ~2° roll rotation per cycle (far most effective)

**Experiment 2: Geometric Phase Verification**
- Angular momentum conservation: ✓ (total L ≈ 0)
- Frequency independence: ~2.0-2.9 °/cycle across 0.5-3 Hz (relatively flat)
- Per-cycle consistency: consistent rotation per cycle

**Experiment 3: Amplitude Scaling**
- Rotation per cycle increases with amplitude
- Sub-linear growth (saturation at larger amplitudes)
- Consistent with geometric phase theory

---

## 6. Discussion

### 6.1 Key Findings
1. **Geometric phase confirmed** in both 2D and 3D quadruped models
2. **Shape matters, but area matters more**: curvature is fairly uniform
3. **Ellipse is near-optimal**: simple sinusoidal motion works very well
4. **3D paddle mode is effective**: ~2°/cycle roll rotation with simple circular leg motion
5. **Frequency independence verified**: hallmark of geometric phase

### 6.2 Comparison with Prior Work
- Our 2D results qualitatively agree with Square Cat model predictions
- 3D paddle mode extends the concept to roll-axis rotation
- Rotation per cycle is modest (~2°) but accumulates over multiple cycles

### 6.3 Limitations
- Simple model (not a real cat, not Mini Cheetah)
- PD control (no optimal control)
- Zero gravity (real falling has finite time)
- Simulation only (no hardware validation)

### 6.4 Future Work
- Full Mini Cheetah model with contact dynamics
- Optimal control for maximum righting efficiency
- Experimental validation on real robot
- Connection to Wilczek's time-reversal / free will discussion

---

## 7. Conclusion

We presented a systematic minimal-model analysis of the falling cat problem using MuJoCo simulations. Starting from a 2D planar quadruped, we verified the geometric phase theory and characterized how different shape trajectories affect rotation efficiency. We then extended to a 3D quadruped and discovered a "paddle" gait that generates roll-axis geometric phase. Our results confirm that simple periodic leg motions can produce significant body reorientation through geometric phase, with the ellipse being a near-optimal shape trajectory.

---

## Appendices

### A. Simulation Code
All simulation scripts are available in `sim/scripts/`
- `01_free_fall_test.py` — Basic model validation
- `03_geometric_phase_analysis.py` — 2D geometric phase verification
- `06b_phase_analysis.py` — Shape comparison + trajectory optimization
- `07b_3d_paddle_analysis.py` — 3D paddle mode analysis

### B. Model Files
- `sim/models/planar_quadruped_2d.xml` — 2D model
- `sim/models/quadruped_3d.xml` — 3D model

### C. Result Figures
All figures in `sim/results/`
