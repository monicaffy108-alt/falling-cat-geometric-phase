# Min-Model Analysis of the Falling Cat Problem:
## From Geometric Phase Theory to Quadruped Robot Righting

*Open Science Hackathon 2026 Project*

---

## 0. Team & Roles

- **Math member**: Geometric phase theory, mathematical derivations
- **Robotics/ML member 1**: MuJoCo simulation, trajectory optimization
- **Robotics/ML member 2**: 
- **Robotics/ML member 3**: 

---

## 1. Abstract

The falling cat problem — how a cat always lands on its feet despite zero initial angular momentum — has fascinated physicists for over a century. The geometric phase framework provides a theoretical foundation, but systematic studies bridging minimal models, realistic robots, and trajectory optimization remain scarce. We present a comprehensive analysis of the falling cat problem using progressively more complex models, from a 2D planar quadruped to a 3D Mini-Cheetah-inspired robot with spine joints, all simulated in MuJoCo.

**Our contributions:**
1. We verify the geometric phase theory in a 2D planar quadruped model, confirming the Kane & Scher [1] paradigm that body deformation drives reorientation, and quantitatively validate the Square Cat [2] prediction that net rotation scales with shape-space loop area (R² = 0.92).
2. We systematically compare shape trajectories and find the ellipse near-optimal, consistent with relatively uniform curvature in shape space. Trajectory optimization (Fourier parameterization + SLSQP) yields only marginal improvement over the ellipse baseline.
3. We extend to a 3D quadruped model and discover a "paddle" gait generating ~2° roll rotation per cycle, confirming key geometric phase signatures: angular momentum conservation, frequency-independent rotation, and consistent per-cycle accumulation.
4. We demonstrate that adding a spine joint dramatically improves righting efficiency — pitch rotation increases by 94× — highlighting the critical role of spinal flexibility, consistent with biological observations and the two-body Kane & Scher model.
5. We apply trajectory optimization to a Mini-Cheetah-inspired model and achieve 13.3° of pitch rotation per cycle (vs. 4.8° for a simple sinusoid), a 177% improvement. This approaches the Mini Cheetah hardware results of Kurtz et al. [3], who demonstrated 90° righting in 0.5s using DDP.

**Keywords**: falling cat problem, geometric phase, nonholonomic systems, quadruped robots, trajectory optimization, MuJoCo simulation

---

## 2. Introduction

### 2.1 The Falling Cat Problem: A Century-Old Puzzle
- First systematically studied by Étienne-Jules Marey (1894) using chronophotography
- Early explanations: "tail as rotor" theory — discredited (cats without tails still right themselves)
- **Kane & Scher (1969)** [1]: Two-body dynamical model — cat modeled as two rigid cylinders connected by a "spine" joint. Alternating tucking and extending of front/back halves produces net rotation. This was the first convincing dynamical explanation.
- **Montgomery (1990)**: Gauge theory interpretation — the falling cat is a classic example of geometric phase (holonomy) in a fiber bundle
- **Shapere & Wilczek (1989)**: "Square Cat" model [2] — minimal two-bob model with analytically computable curvature, demonstrating that at least two shape variables are needed for self-righting
- **Kurtz et al. (2022)** [3]: Mini Cheetah robot — first hardware demonstration of cat-like righting on a quadruped, using DDP trajectory optimization + learned reflex network

### 2.2 Geometric Phase Framework
- Configuration space Q = shape space S × orientation group G
- Symmetry: G acts on Q (body rotation doesn't change physics)
- Constraint: zero angular momentum defines a connection (horizontal distribution) on shape space
- Parallel transport around a closed loop in shape space → net orientation change = geometric phase (holonomy)
- For SO(2) case: Δθ = ∮ A·ds = ∫∫ F dA, where F = dA is curvature (field strength)
- Key insight: the amount of rotation depends only on the *area* enclosed in shape space and the *curvature* at each point, NOT on the speed of traversal (frequency independence)

### 2.3 Three Foundational Papers and Our Position

**Kane & Scher (1969) [1]** — The two-body model
- Two rigid bodies connected by a universal joint
- Demonstrated that realistic cat-like motions produce ~180° rotation
- Dynamical approach (not yet gauge theory language)
- Our contribution: we verify and extend this paradigm — our spine model is essentially a multi-body Kane-Scher cat with legs

**The Square Cat (Shapere & Wilczek) [2]** — Minimal geometric phase model
- Two rectangular bobs, two shape variables (bend and twist)
- Analytical expression for curvature tensor
- Proved at least 2 shape DOF are necessary
- Our contribution: we test these predictions in a more realistic quadruped model, finding qualitative agreement and quantifying the curvature field

**Mini Cheetah Falling Cat (Kurtz et al. 2022) [3]** — Robotic implementation
- Hardware: Mini Cheetah quadruped, ~3kg
- Method: DDP trajectory optimization offline + neural network "reflex" online
- Result: 90° pitch righting from 10ft fall
- Limitation: only ±90° pitch (not full 180°), only sagittal plane
- Our contribution: we provide a minimal-model analysis connecting the geometric phase theory to this robotic implementation, showing where the efficiency comes from and how spine flexibility and optimization both contribute

### 2.4 Our Approach: Progressive Complexity
- **Bottom-up philosophy**: Start with minimal models, add complexity layer by layer
- **Research questions**:
  1. Can we verify geometric phase in a simple quadruped model? (→ 2D model)
  2. How does shape affect rotation efficiency? (→ shape comparison)
  3. What new modes emerge in 3D? (→ paddle mode)
  4. How much does spine flexibility help? (→ spine model)
  5. How much can trajectory optimization improve on simple gaits? (→ Mini Cheetah + opt)
- **Method**: MuJoCo simulation with PD control, zero gravity for clean geometric phase measurements
- **Scope**: 2D planar → 3D quadruped → 3D with spine → trajectory-optimized Mini Cheetah

---

## 3. Theoretical Background

### 3.1 Geometric Phase: Gauge Theory for Mechanical Systems
- Fiber bundle: Q → Q/G (shape space)
- Connection: decomposition of tangent space into horizontal (shape change) and vertical (rotation)
- Zero angular momentum = horizontal constraint
- Holonomy: after a closed loop in shape space, you end up rotated by the geometric phase
- Formula: Δθ_geom = ∫∫_D F(s₁, s₂) ds₁ ds₂
  where F = ∂A₂/∂s₁ - ∂A₁/∂s₂ is the curvature

### 3.2 The Kane & Scher Model [1]
- Two symmetric bodies, each with moment of inertia I
- Connected by a joint that can bend and twist
- When front half tucks (low I) and back half extends (high I), they counter-rotate at different rates
- Net rotation after one cycle = geometric phase
- Key insight: the *difference* in moments of inertia creates the effect

### 3.3 The Square Cat Model [2]
- Minimal model: two rectangular "bobs" of dimensions a×b×c
- Two shape variables: α (bend angle) and β (twist angle)
- Analytic curvature: F(α,β) = function of moments of inertia
- Demonstrates that 1 shape variable is insufficient (can't enclose area)
- Predicts that rotation scales with shape-space loop area (for small loops in uniform curvature)

### 3.4 From Theory to Simulation: Our Models
- **2D planar**: 2 shape variables (front leg, back leg) → pitch rotation
  - Analogous to Square Cat but with legs instead of body bending
- **3D quadruped**: 12 joints → roll/pitch/yaw rotation
  - Paddle mode uses all legs in coordinated circular motion
- **3D with spine**: 14 joints (12 legs + 2 spine)
  - Directly tests the Kane & Scher "flexible body" hypothesis
- **Mini Cheetah**: realistic proportions + trajectory optimization
  - Bridges to the Kurtz et al. hardware results [3]

---

## 4. Methods

### 4.1 2D Planar Quadruped Model
- 1 trunk + 2 legs (front/back)
- Each leg: 2 joints (hip + knee)
- 2 independent shape variables (front leg pose, back leg pose)
- PD control for trajectory tracking
- Zero gravity (isolates geometric phase from gravity effects)
- **Model parameters**: Trunk mass 2.0 kg, leg mass ~0.3 kg each

### 4.2 3D Quadruped Model
- 1 trunk + 4 legs (FR/FL/BR/BL)
- Each leg: 3 joints (hip abduction + hip flexion + knee)
- 12 actuated joints total
- Full 3D orientation (roll/pitch/yaw)
- Free joint with 6 DOF (3 translation + 3 rotation)

### 4.3 Spine-Augmented 3D Model
- Based on Kane & Scher's two-body insight [1]
- Trunk split into front (1.0 kg) and back (1.0 kg) segments
- Spine joint with 2 DOF:
  - `spine_pitch`: sagittal plane bending (±1.0 rad)
  - `spine_roll`: lateral bending (±0.5 rad)
- Front legs attached to front trunk, back legs to back trunk
- Tests the hypothesis that spinal flexibility dramatically improves righting efficiency

### 4.4 Mini Cheetah Model
- Realistic proportions inspired by Kurtz et al. [3]
- Total mass: ~3.2 kg (body + battery + legs)
- 12 DOF (same structure as our 3D model but smaller/lighter)
- Used for trajectory optimization experiments
- Focus on pitch-plane righting (same as [3])

### 4.5 Simulation Setup
- Engine: MuJoCo 4.x
- Timestep: 0.002 s
- Control: PD control (kp/kd tuned per model)
- Zero gravity for geometric phase measurements (isolates the effect)
- Measurements: body orientation via quaternion → Euler angles, with unwrapping
- Angular momentum computed via body-level summation (spin + orbital)

### 4.6 Trajectory Optimization
- **Parameterization**: Fourier series (3rd order, 4 joints × 3 harmonics = 24 params → 12 with symmetry)
- **Optimizer**: `scipy.optimize.minimize` with `trust-constr` method
- **Objective**: maximize |Δpitch| per cycle (minimize -Δpitch)
- **Constraints**: joint angle limits (soft penalty + variable bounds), torque limits (±20 Nm)
- **Baseline**: sinusoidal scissor gait (front/back legs 180° out of phase)
- Inspired by the DDP approach of Kurtz et al. [3] but using direct collocation with Fourier basis for simplicity

---

## 5. Results

### 5.1 2D Planar Model: Geometric Phase Verification

**Experiment 1: Rotation vs Loop Area (Ellipse Trajectories)**
- Varied ellipse amplitude 0.1–0.9 rad
- **Result**: Δθ ≈ F_avg × Area, R² = 0.92
- Average curvature F_avg ≈ 1.82 °/rad²
- Consistent with Square Cat model [2] prediction

**Experiment 2: Shape Comparison (Equal Area)**
- 4 shapes: ellipse (best), rectangle, diamond, figure-8 (~0°, cancels as predicted)
- Ellipse is most efficient; shape matters less than area
- Consistent with relatively uniform curvature field

**Experiment 3: Trajectory Optimization**
- Fourier (3rd order, 12 variables) + SLSQP
- Result: no major improvement over ellipse
- Interpretation: ellipse ≈ maximum-area shape under amplitude constraints → near-optimal

### 5.2 3D Model: Paddle Mode Discovery

**Experiment 1: Gait Comparison**
- Tested: tuck-twist, wobble, paddle
- **Paddle mode**: each leg traces an ellipse in (abduction, flexion) space
  - Right legs: clockwise; Left legs: counterclockwise
  - Front/back legs phase-offset for continuous "paddling"
- Result: ~2° roll rotation per cycle (most effective by far)

**Experiment 2: Geometric Phase Signatures**
- Angular momentum conservation: ✓ (L_total ≈ 0)
- Frequency independence: ~2.0–2.9 °/cycle across 0.5–3 Hz
- Per-cycle consistency: linear accumulation over cycles

**Experiment 3: Amplitude Scaling**
- Sub-linear growth with amplitude
- Saturation at large amplitudes (joint limits)

### 5.3 Spine-Augmented Model: The Kane & Scher Effect

**Experiment 1: Pitch Mode (Sagittal Bending)**
- Without spine: ~0.01° pitch/cycle (negligible)
- **With spine: ~1.13° pitch/cycle (94× improvement)**
- Direct confirmation of the Kane & Scher [1] mechanism: body bending is essential
- The spine creates the front/back moment-of-inertia asymmetry that drives rotation

**Experiment 2: Roll Mode (Lateral Bending + Leg Paddling)**
- Without spine: ~5.5°/cycle (mixed roll + yaw)
- **With spine: ~9.1°/cycle (65% improvement)**
- Spine roll adds an additional shape variable, enlarging the effective loop in shape space

**Interpretation**: Real cats have highly flexible spines with ~50 vertebrae vs. our 1 spine joint. The dramatic improvement from adding just 1 spine DOF suggests that the full 180° righting of real cats is enabled primarily by spinal flexibility, not just leg motion.

### 5.4 Mini Cheetah + Trajectory Optimization

**Experiment 1: Baseline Sinusoidal Gait**
- Scissor mode (front/back legs out of phase)
- Result: 4.8° pitch rotation per cycle

**Experiment 2: Trajectory-Optimized Gait**
- Fourier-parameterized, trust-constr optimized
- **Result: 13.3° pitch rotation per cycle (177% improvement)**
- Optimization finds non-sinusoidal trajectories that better exploit the curvature field
- Comparison with Kurtz et al. [3]:
  - Their DDP: 90° in 0.5s → much higher rate
  - Our direct optimization: 13.3°/cycle → at ~10Hz could reach ~133°/s
  - Difference due to: DDP handles full nonlinear dynamics better; their model includes more detailed actuation; different cost function

**Experiment 3: Gravity Fall Test**
- Simple gait from 3m: only ~20° rotation (cannot right from 90°)
- Optimized gait would do better but still limited by fall time
- Consistent with [3]: they needed 10ft (~3m) for 90° righting using optimal DDP trajectories

---

## 6. Discussion

### 6.1 Synthesis: Connecting Three Classics

Our results weave together the three foundational papers:

1. **Kane & Scher (1969) [1] ↔ Spine model**: We quantitatively confirm that spinal flexibility is the single most important factor for righting efficiency. Adding just 1 spine joint improved pitch rotation by 94×. This validates the two-body model's core insight.

2. **Square Cat [2] ↔ 2D + 3D models**: Our 2D results (linear area-rotation relationship, R²=0.92; figure-8 cancellation) directly confirm Square Cat predictions. The 3D paddle mode extends this to higher-dimensional shape spaces.

3. **Mini Cheetah [3] ↔ Trajectory optimization**: Our optimized gait (13.3°/cycle) shows that trajectory optimization dramatically improves on simple periodic gaits. The gap between our result and [3]'s hardware result (90° in 0.5s) suggests room for improvement with more sophisticated methods like DDP and full 3D motion.

### 6.2 Key Findings Summary
1. **Geometric phase confirmed** across 2D, 3D, spine, and Mini Cheetah models
2. **Shape matters, but area matters more** — curvature is relatively uniform
3. **Ellipse is near-optimal for simple models** — but optimization finds better for complex models
4. **Spine is game-changing** — 94× improvement in pitch mode from 1 joint
5. **Trajectory optimization doubles performance** — 177% improvement over sinusoidal baseline
6. **Full 180° righting with a rigid quadruped is hard** — spine + optimization both needed

### 6.3 Limitations
- Simulation only (no hardware validation)
- Simple PD control (vs. full torque control in [3])
- Direct method optimization (vs. DDP/iLQR which may find better solutions)
- Only 1 spine joint (real cats have ~30+ vertebrae)
- No aerodynamic effects (negligible at these speeds but present for real cats)

### 6.4 Future Work
- **Hardware validation**: Test on a real quadruped (e.g., Unitree Go2)
- **Full DDP/iLQR**: More sophisticated trajectory optimization
- **Multi-segment spine**: 3-5 spine joints for more realistic bending
- **3D optimized trajectories**: Roll + pitch + yaw combined
- **Learning-based approaches**: Neural network reflex policies like [3]
- **Contact-aware optimization**: Landing phase optimization

---

## 7. Conclusion

We presented a systematic minimal-model analysis of the falling cat problem, progressively adding complexity from a 2D planar quadruped to a spine-augmented 3D Mini-Cheetah-inspired robot with trajectory optimization. Our results connect three classic studies — the Kane & Scher two-body dynamical model, the Square Cat geometric phase analysis, and the Mini Cheetah robotic implementation — into a coherent picture. We find that (1) geometric phase accurately predicts mid-air reorientation, (2) spinal flexibility provides order-of-magnitude improvements in righting efficiency, and (3) trajectory optimization can nearly triple the rotation rate of simple periodic gaits. These results help bridge the gap between theoretical physics and robotic implementation of the falling cat phenomenon.

---

## References

[1] T. R. Kane and M. P. Scher, "A dynamical explanation of the falling cat phenomenon," *International Journal of Solids and Structures*, vol. 5, no. 7, pp. 663–670, 1969.

[2] A. Shapere and F. Wilczek, "Gauge kinematics of deformable bodies," *American Journal of Physics*, vol. 57, no. 6, pp. 514–518, 1989. [Also: "Self-propulsion at low Reynolds number", PRL 1987]

[3] V. Kurtz, H. Li, P. M. Wensing, and H. Lin, "Mini Cheetah, the Falling Cat: A Case Study in Machine Learning and Trajectory Optimization for Robot Acrobatics," in *IEEE International Conference on Robotics and Automation (ICRA)*, 2022.

---

## Appendices

### A. Simulation Code
All scripts in `sim/scripts/`:
- `01_free_fall_test.py` — Basic model validation
- `03_geometric_phase_analysis.py` — 2D geometric phase verification
- `06b_phase_analysis.py` — Shape comparison + trajectory optimization (2D)
- `07b_3d_paddle_analysis.py` — 3D paddle mode analysis
- `08_gravity_fall.py` — Gravity fall righting experiments
- `09_mini_cheetah_falling_cat.py` — Mini Cheetah model analysis
- `11_spine_geometric_phase.py` — Spine-augmented model analysis
- `12_trajopt_ilqr.py` — Fourier-based trajectory optimization

### B. Model Files
All models in `sim/models/`:
- `planar_quadruped_2d.xml` — 2D planar model
- `quadruped_3d.xml` — 3D quadruped (12 DOF)
- `quadruped_3d_spine.xml` — 3D with spine (14 DOF)
- `mini_cheetah.xml` — Mini-Cheetah-inspired model

### C. Result Figures
All figures in `sim/results/`

### D. Research Film
- `sim/results/research_film.mp4` — 26s video summarizing the study
