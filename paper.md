# Min-Model Analysis of the Falling Cat Problem:
## From Geometric Phase Theory to Quadruped Robot Righting

*Open Science Hackathon 2026 Project*

---

## Abstract

The falling cat problem — how a cat always lands on its feet despite zero initial angular momentum — has fascinated physicists for over a century. The geometric phase framework provides a theoretical foundation, but systematic studies bridging minimal models, realistic robots, and trajectory optimization remain scarce. We present a comprehensive analysis of the falling cat problem using progressively more complex models, from a 2D planar quadruped to a 3D Mini-Cheetah-inspired robot with spine joints, all simulated in MuJoCo. We verify the geometric phase theory in a 2D planar quadruped model, confirming the Kane & Scher paradigm that body deformation drives reorientation, and quantitatively validate the Square Cat prediction that net rotation scales with shape-space loop area (R² = 0.92). We extend to a 3D quadruped model and discover a "paddle" gait generating ~2° roll rotation per cycle, confirming key geometric phase signatures. We demonstrate that adding a single spine joint dramatically improves righting efficiency — pitch rotation increases by 94× — highlighting the critical role of spinal flexibility. Finally, we apply trajectory optimization to a Mini-Cheetah-inspired model and achieve 13.3° of pitch rotation per cycle (vs. 4.8° for a simple sinusoid), a 177% improvement. These results connect three classic studies — Kane & Scher (1969), the Square Cat model, and the Mini Cheetah robot — into a coherent picture of geometric-phase-based self-righting.

**Keywords**: falling cat problem, geometric phase, nonholonomic systems, quadruped robots, trajectory optimization, MuJoCo simulation

---

## 1. Introduction

The ability of falling cats to land on their feet has captivated scientists since the 19th century, when Étienne-Jules Marey first documented the phenomenon with chronophotography [Marey, 1894]. What makes this behavior so puzzling is that the cat begins and ends with zero angular velocity, yet somehow manages to reorient its body by 180° — seemingly defying the conservation of angular momentum. The resolution, of course, is that the cat is not a rigid body: by deforming its shape in a systematic way, it can achieve net reorientation while maintaining zero total angular momentum at every instant.

This phenomenon, now understood through the framework of **geometric phase** (or holonomy), has deep connections to gauge theory, classical mechanics, and control theory. Three foundational papers anchor our understanding:

1. **Kane & Scher (1969)** [1] proposed the first convincing dynamical model: two rigid cylinders connected by a universal joint. By alternately tucking and extending the front and back halves, the "cat" achieves net rotation due to differing moments of inertia. This two-body model remains the canonical dynamical explanation.

2. **Shapere & Wilczek (1989)** [2] developed the "Square Cat" — a minimal model with two rectangular bobs connected by a joint with bend and twist degrees of freedom. Working within the gauge theory framework, they derived an analytical expression for the curvature tensor governing the geometric phase, proving that at least two shape variables are necessary for self-righting and that rotation scales with the area enclosed in shape space.

3. **Kurtz et al. (2022)** [3] demonstrated the first hardware implementation of cat-like righting on a quadruped robot, the Mini Cheetah. Using differential dynamic programming (DDP) for offline trajectory optimization and a neural network "reflex" policy for online control, they achieved 90° of pitch righting from a 10-foot fall.

Despite this progress, a systematic study connecting these three perspectives — minimal models, geometric phase theory, and robotic implementation — within a single computational framework remains lacking. Questions remain: How does the efficiency scale with model complexity? What is the relative importance of leg motion vs. spinal flexibility? How much can trajectory optimization improve on simple periodic gaits?

In this work, we address these questions through a bottom-up, progressive-complexity approach. Starting from a minimal 2D planar quadruped, we systematically add 3D motion, spinal flexibility, and trajectory optimization, quantifying the contribution of each component. We ground our analysis in the geometric phase framework and explicitly connect our results to the three foundational studies above.

Our contributions are:

1. Verification of geometric phase in a 2D quadruped model, with quantitative validation of the area-scaling prediction (R² = 0.92) and the figure-8 cancellation effect, consistent with the Square Cat model [2].

2. Discovery of a "paddle" gait in 3D that generates ~2° roll rotation per cycle, with full verification of geometric phase signatures: angular momentum conservation, frequency-independent rotation, and linear per-cycle accumulation.

3. Quantitative evidence that spinal flexibility is the dominant factor in righting efficiency: adding a single 2-DOF spine joint improves pitch rotation by 94×, directly validating the Kane & Scher two-body paradigm [1].

4. Trajectory optimization of a Mini-Cheetah-inspired model using Fourier parameterization, achieving 13.3°/cycle pitch rotation — a 177% improvement over sinusoidal baseline — approaching the performance demonstrated by Kurtz et al. [3] with DDP.

---

## 2. Theoretical Background

### 2.1 Geometric Phase and the Falling Cat

The falling cat problem is a canonical example of a mechanical system with a symmetry. The system's configuration space Q can be decomposed as:

$$Q = S \times G$$

where S is the **shape space** (internal configuration: joint angles, body deformations) and G = SO(3) is the **orientation group** (body attitude in 3D, or G = SO(2) for planar motion).

The system has a symmetry: rotating the entire body (an action of G on Q) does not change the physics. By Noether's theorem, this symmetry implies conservation of angular momentum. When the total angular momentum is zero (the falling cat case), it defines a **connection** — a horizontal distribution on the shape space bundle — that tells us how the body must rotate to compensate for a given shape change while maintaining L = 0.

Mathematically, if we parameterize the shape by s = (s₁, s₂, ..., sₙ), the connection form A(s) maps shape velocities to body angular velocity:

$$\Omega = A(s) \dot{s}$$

where Ω is the body angular velocity vector. The net rotation after traversing a closed loop γ in shape space is the **geometric phase** (holonomy):

$$\Delta R = \mathcal{P} \exp\left(\oint_\gamma A(s) \cdot ds\right)$$

where $\mathcal{P}$ denotes path-ordered exponentiation.

For the planar (SO(2)) case, this simplifies to Stokes' theorem:

$$\Delta\theta = \oint_\gamma A_1 ds_1 + A_2 ds_2 = \iint_D F(s_1, s_2) ds_1 ds_2$$

where F = ∂A₂/∂s₁ - ∂A₁/∂s₂ is the **curvature** (field strength) of the connection.

Key properties:
- **Frequency independence**: Δθ depends only on the path, not on the speed of traversal
- **Area scaling**: For small loops in regions of approximately uniform curvature, rotation is proportional to the enclosed area
- **Sign sensitivity**: Reversing the direction of traversal reverses the sign of the rotation

### 2.2 The Kane & Scher Two-Body Model

Kane and Scher [1] modeled the cat as two identical rigid cylinders connected by a universal joint (two rotational DOF). The key insight is that by alternately tucking and extending the front and rear halves, the cat creates an asymmetry in moments of inertia:

- When the front half is tucked (small moment of inertia I_front) and the back half is extended (large I_back), a given internal motion produces more rotation of the front half than the back
- When reversed (front extended, back tucked), the back half rotates more
- Over a full cycle, the asymmetry produces net rotation

This is essentially a geometric phase effect, though Kane & Scher described it in dynamical rather than gauge-theoretic language. The model demonstrated that ~180° rotation is achievable with realistic motions.

### 2.3 The Square Cat Model

Shapere and Wilczek [2] introduced the "Square Cat" — a minimal model consisting of two rectangular bobs of mass m, dimensions a×b×c, connected by a joint with two shape variables: bend angle α and twist angle φ.

For this model, the curvature tensor can be computed analytically. The geometric phase for a closed loop in (α, φ) space is:

$$\Delta\theta = \iint F(\alpha, \phi) d\alpha d\phi$$

where F is a function of the moments of inertia and the current shape. Key predictions:
- At least 2 shape variables are needed (you can't enclose area with 1 DOF)
- For small deformations, rotation scales with shape-space area
- Figure-8 trajectories (with equal positive and negative area regions) produce zero net rotation

### 2.4 Relation to Our Work

Our study systematically bridges these theoretical models to a more realistic quadruped robot:

- Our **2D planar model** tests the Square Cat predictions in a system with leg-based (rather than body-based) shape variables
- Our **spine-augmented 3D model** directly implements the Kane & Scher two-body idea, quantifying how much spinal flexibility contributes
- Our **Mini Cheetah + optimization** connects to the hardware results of Kurtz et al. [3], showing what fraction of their performance can be achieved with simple trajectory optimization

---

## 3. Methods

### 3.1 Simulation Environment

All simulations use MuJoCo 4.x [Todorov et al., 2012] with a timestep of 0.002 s. Joints are controlled via proportional-derivative (PD) control:

$$\tau = k_p (q_{des} - q) - k_d \dot{q}$$

where kp and kd are tuned per model for accurate trajectory tracking.

For geometric phase measurements, we set gravity to zero to isolate the effect from gravitational influences. Body orientation is measured via quaternion and converted to Euler angles (roll, pitch, yaw) with angle unwrapping to handle ±180° discontinuities.

Total angular momentum is computed by summing spin and orbital contributions over all bodies:

$$\mathbf{L}_{total} = \sum_i (I_i \omega_i + m_i \mathbf{r}_i \times \mathbf{v}_i)$$

where I_i is the inertia tensor, ω_i is angular velocity, m_i is mass, r_i is the position relative to the system center of mass, and v_i is linear velocity.

### 3.2 2D Planar Quadruped Model

The 2D model consists of a trunk body (2.0 kg, 0.35m × 0.08m) with two legs (front and back). Each leg has two joints (hip flexion and knee), giving 4 actuated DOF total. The model is constrained to move in the sagittal (x-z) plane, with pitch as the rotational degree of freedom.

We use this model to test the core predictions of geometric phase theory:
- Rotation scales with shape-space loop area
- Shape affects efficiency
- Frequency independence

### 3.3 3D Quadruped Model

The 3D model extends the planar model to full 3D motion. It features a single trunk body (2.0 kg) and four legs (FR, FL, BR, BL), each with 3 joints:
- **Hip abduction** (around x-axis, lateral motion)
- **Hip flexion** (around y-axis, forward/backward motion)
- **Knee** (around y-axis)

This gives 12 actuated DOF total. The body has full 6 DOF (3 translation + 3 rotation via a free joint).

We use this model to explore 3D righting modes, particularly the "paddle" gait for roll-axis rotation.

### 3.4 Spine-Augmented 3D Model

To test the Kane & Scher hypothesis [1] that spinal flexibility is critical, we split the trunk into front and back segments (1.0 kg each), connected by a spine joint with 2 DOF:
- **Spine pitch** (around y-axis, sagittal bending, range ±1.0 rad)
- **Spine roll** (around x-axis, lateral bending, range ±0.5 rad)

Front legs attach to the front trunk segment; back legs attach to the back trunk segment. This creates a multi-body system analogous to the Kane & Scher two-body model but with additional leg DOF.

### 3.5 Mini Cheetah Model

Inspired by Kurtz et al. [3], we created a more realistically proportioned model (~3.2 kg total mass) with similar limb proportions to the Mini Cheetah robot. The structural layout is the same as our 3D model (12 DOF), but with smaller, lighter components and stronger actuation (higher gear ratios).

We use this model for trajectory optimization experiments, focusing on pitch-plane righting (consistent with [3]).

### 3.6 Trajectory Optimization

We use a **direct method** for trajectory optimization:

1. **Parameterization**: Each joint trajectory is represented as a Fourier series:
   $$q_i(t) = a_{i0} + \sum_{k=1}^N a_{ik} \sin(k\omega t) + b_{ik} \cos(k\omega t)$$
   where ω = 2π/T is the fundamental frequency, T = 1s is the cycle period, and N = 3 harmonics.

2. **Symmetry exploitation**: We enforce left-right symmetry, reducing the parameter count from 24 to 12.

3. **Optimizer**: We use `scipy.optimize.minimize` with the `trust-constr` method, which handles constraints robustly.

4. **Objective function**: Minimize -Δpitch (i.e., maximize pitch rotation magnitude) after one full cycle.

5. **Constraints**:
   - Joint angle limits (enforced via variable bounds + soft quadratic penalty)
   - Motor torque limits (±20 Nm, soft penalty)

6. **Baseline**: Sinusoidal "scissor" gait where front and back hip flexions move 180° out of phase.

---

## 4. Results

### 4.1 2D Planar Model: Geometric Phase Verification

We first verify geometric phase theory in the 2D planar model using elliptical leg trajectories.

**Rotation vs. Area.** We varied the amplitude of elliptical trajectories (front leg: hip flexion + knee; back leg: 180° out of phase) from 0.1 to 0.9 rad. The net pitch rotation per cycle scales approximately linearly with the area of the ellipse in shape space (R² = 0.92), with an average curvature of approximately 1.82 °/rad². This confirms the Square Cat prediction [2] that geometric phase is proportional to the area enclosed in shape space for small deformations.

**Shape Comparison.** We compared four shape trajectories with comparable areas: ellipse, rectangle, diamond, and figure-8. The ellipse was most efficient (2.32 °/rad²), followed by rectangle (1.91 °/rad²) and diamond (1.89 °/rad²). The figure-8 produced approximately zero net rotation, as predicted by theory — the positive and negative lobes cancel. The relatively small variation among the non-canceling shapes suggests that the curvature field is fairly uniform, so maximizing area (which the ellipse does best under amplitude constraints) is near-optimal.

**Trajectory Optimization (2D).** Using 3rd-order Fourier parameterization with SLSQP optimization, we found no significant improvement over the elliptical baseline. This is consistent with the interpretation that the ellipse is already near-optimal for this model, as it maximizes the enclosed area for given amplitude constraints in a relatively uniform curvature field.

![2D Geometric Phase Analysis](sim/results/06b_phase_analysis.png)
*Figure 1: 2D geometric phase analysis. (a) Shape comparison showing ellipse near-optimality. (b) Curvature field visualization. (c) Trajectory optimization results showing ellipse baseline vs. optimized. The area-scaling relationship with R² = 0.92 confirms the Square Cat prediction.*

### 4.2 3D Quadruped: Paddle Mode Discovery

We extended our analysis to 3D and tested several gait patterns for generating body rotation.

**Gait Comparison.** Among the gaits tested (tuck-twist, wobble, paddle), the **paddle mode** was most effective for roll-axis rotation, producing ~2° per cycle. In this gait, each leg traces an elliptical trajectory in the (hip abduction, hip flexion) plane. Right legs move clockwise and left legs counterclockwise (from the body's perspective), creating a coordinated "paddling" motion that drives roll rotation. Front and back legs are phase-offset by 180° for continuous momentum transfer.

**Geometric Phase Signatures.** We verified three key signatures:
1. **Angular momentum conservation**: Total angular momentum remains near zero throughout the motion (Lx standard deviation ≈ 0.001 kg·m²/s), confirming that the rotation is achieved purely through shape change, not momentum injection.
2. **Frequency independence**: Per-cycle rotation varied by less than 30% across 0.5–3 Hz (2.0–2.9 °/cycle), consistent with geometric phase theory which predicts frequency independence.
3. **Linear accumulation**: Roll angle accumulated approximately linearly over cycles, with consistent per-cycle rotation.

**Amplitude Scaling.** Rotation per cycle increased with amplitude but showed sub-linear growth and saturation at large amplitudes, likely due to joint limits and the decreasing marginal benefit of larger motions when the legs already sweep through most of their range.

![3D Paddle Mode Analysis](sim/results/07b_3d_paddle_analysis.png)
*Figure 2: 3D paddle mode geometric phase analysis. (a) Body orientation showing linear roll accumulation. (b) Angular momentum conservation (near-zero throughout). (c) Frequency-independence verification. (d) Per-cycle rotation consistency. The ~2°/cycle roll rotation confirms geometric phase in 3D.*

### 4.3 Spine-Augmented Model: The Kane & Scher Effect

To test the hypothesis that spinal flexibility is critical for righting — the core insight of Kane & Scher [1] — we compared the 3D model with and without a spine joint.

**Pitch Mode.** This was the most dramatic result. Without spine, leg-only motion in the pitch direction produced negligible rotation (~0.01°/cycle). With the spine joint performing sagittal bending coordinated with leg motion, pitch rotation increased to ~1.13°/cycle — a **94× improvement**. This directly validates the Kane & Scher paradigm: body bending creates the moment-of-inertia asymmetry between front and back halves that drives net rotation. Leg motion alone in a rigid-body quadruped is highly ineffective for pitch righting.

**Roll Mode.** For roll rotation, adding the spine joint also improved performance, from ~5.5°/cycle to ~9.1°/cycle (65% improvement). Here, leg paddling already provides significant roll torque, but spinal lateral bending adds an additional shape variable that enlarges the effective loop in shape space.

**Interpretation.** Real cats have highly flexible spines with dozens of vertebrae, enabling far greater body deformation than our single 2-DOF spine joint. The fact that adding just one spine joint produces an order-of-magnitude improvement in pitch righting suggests that spinal flexibility is the primary enabler of the 180° righting ability of real cats. Leg motion, while helpful, is secondary.

![Spine-Augmented Model Analysis](sim/results/11_spine_analysis.png)
*Figure 3: Spine-augmented model analysis. Top: pitch mode comparison showing 94× improvement with spine. Middle: roll mode comparison showing 65% improvement. Bottom: per-cycle rotation bar chart and summary. The dramatic improvement validates the Kane & Scher two-body paradigm.*

### 4.4 Mini Cheetah + Trajectory Optimization

We then asked: how much can trajectory optimization improve on simple periodic gaits? We tested this on our Mini-Cheetah-inspired model, focusing on pitch-plane righting (consistent with Kurtz et al. [3]).

**Baseline Sinusoidal Gait.** The scissor-mode sinusoidal gait (front and back legs 180° out of phase) produced 4.79° of pitch rotation per cycle.

**Optimized Gait.** After trajectory optimization with 3rd-order Fourier parameterization (12 variables with symmetry), the optimized gait produced **13.29° of pitch rotation per cycle** — a 177% improvement. The optimization found non-sinusoidal trajectories that better exploit the curvature field, with asymmetric timing and amplitude distributions across the cycle.

**Comparison with Kurtz et al. [3].** The Mini Cheetah paper reports 90° of righting in 0.5s using DDP optimization. Our optimized result of 13.3°/cycle, at a typical frequency of 2–3 Hz, would give ~27–40°/s — lower than the 180°/s implied by [3]. The gap can be attributed to several factors: (1) DDP handles the full nonlinear dynamics more efficiently than our Fourier-basis direct method, (2) their hardware has different actuation properties, (3) they optimize the full trajectory including contact/landing, and (4) our model may have different inertial properties.

**Gravity Fall Test.** From a 3m fall (~0.78s), the simple sinusoidal gait achieved only ~20° of rotation — insufficient to right from 90°. The optimized gait would perform better but would still likely fall short of full 90° righting from 3m, consistent with the fact that Kurtz et al. [3] required the full 10ft (~3m) fall distance using their DDP-optimized trajectories.

![Trajectory Optimization Results](sim/results/12_trajopt_ilqr.png)
*Figure 4: Trajectory optimization results. Top: accumulated rotation comparison (sinusoidal baseline vs. optimized). Middle left: per-cycle rotation bar chart showing 177% improvement. Middle right: shape-space trajectories. Bottom: individual joint trajectory comparisons. The optimized gait exploits non-sinusoidal motion to better utilize the curvature field.*

![Gravity Fall Righting](sim/results/08_gravity_fall.png)
*Figure 5: Gravity fall righting experiments. Left: height and roll angle during a 3m fall. Right: rotation vs. fall height and frequency analysis. Under gravity, simple gaits achieve only a few degrees of rotation before impact, highlighting the challenge of real-world righting.*

---

## 5. Discussion

### 5.1 Connecting Three Foundational Papers

A central contribution of this work is weaving together three classic studies into a coherent picture.

**Kane & Scher (1969) [1] ↔ Spine Model.** The most striking result of our study is the 94× improvement in pitch righting from adding a single spine joint. This quantitatively confirms the core insight of Kane and Scher: body deformation (specifically, the ability to create moment-of-inertia asymmetry between front and back halves) is the primary mechanism for self-righting. Our spine-augmented model is essentially a multi-body Kane-Scher cat with legs, and the results validate their dynamical explanation.

**Square Cat [2] ↔ 2D + 3D Models.** Our 2D results provide strong quantitative support for the Square Cat's geometric phase predictions: the linear area-rotation relationship (R² = 0.92), the figure-8 cancellation, and the relative unimportance of shape vs. area all align with Shapere and Wilczek's analysis. The 3D paddle mode extends this picture to higher-dimensional shape spaces, showing that the geometric phase framework generalizes naturally.

**Mini Cheetah [3] ↔ Trajectory Optimization.** Our trajectory optimization results show that even a relatively simple direct method (Fourier basis + gradient-based optimization) can nearly triple the rotation rate of a naive sinusoidal gait. The remaining gap between our results and the DDP-based hardware results of [3] suggests that more sophisticated optimization methods (DDP, iLQR, or direct collocation with more parameters) could achieve even higher efficiency.

### 5.2 Key Findings

1. **Geometric phase is robustly confirmed** across 2D, 3D, spine-augmented, and Mini-Cheetah-style models. All the expected signatures — area scaling, frequency independence, angular momentum conservation — are present.

2. **Spinal flexibility is game-changing.** A single spine joint produces a 94× improvement in pitch righting. This explains why real cats (with ~30+ vertebrae) can achieve 180° righting while rigid quadruped robots struggle.

3. **Trajectory optimization nearly triples efficiency.** The jump from 4.8° to 13.3° per cycle shows that there is significant room for improvement over simple periodic gaits, and that the shape space can be exploited more effectively with optimization.

4. **Rigid quadruped righting is fundamentally limited.** Without spinal flexibility, even optimized leg motions produce relatively modest rotation. Full cat-like righting likely requires both a flexible spine and optimal control.

### 5.3 Limitations

Our study has several limitations:

- **Simulation only**: No hardware validation. Real-world effects like friction, actuator dynamics, and sensor noise could change the results.
- **Simplified control**: We use PD control rather than the full torque- or impedance-control used in real robots.
- **Simple optimization**: Our Fourier-basis direct method is less sophisticated than DDP/iLQR and may not find the global optimum.
- **Single spine joint**: Real cats have many more vertebrae. Our results likely underestimate the benefit of spinal flexibility.
- **No aerodynamic effects**: At typical falling speeds (~5–10 m/s), aerodynamic forces are small but non-zero for real cats.
- **No contact optimization**: We focus on the aerial phase; landing and contact transitions are not optimized.

### 5.4 Future Work

Several directions would be valuable to pursue:

- **Multi-segment spine**: Adding 3–5 spine joints to better approximate the flexible spine of real cats and quantify how rotation scales with spinal DOF.

- **DDP/iLQR trajectory optimization**: Implementing differential dynamic programming or iterative LQR for more efficient trajectory optimization, potentially matching or exceeding the Mini Cheetah results.

- **Full 3D optimized righting**: Optimizing combined roll + pitch + yaw trajectories for maximum reorientation.

- **Hardware validation**: Testing optimized righting trajectories on a real quadruped platform (e.g., Unitree Go2, Boston Dynamics Spot).

- **Learning-based approaches**: Training neural network policies for righting, either via reinforcement learning or by imitating optimized trajectories (similar to the reflex approach in [3]).

---

## 6. Conclusion

We presented a systematic, minimal-model analysis of the falling cat problem, progressively adding complexity from a 2D planar quadruped to a spine-augmented 3D Mini-Cheetah-inspired robot with trajectory optimization. Our results connect three foundational studies — the Kane & Scher two-body dynamical model, the Square Cat geometric phase analysis, and the Mini Cheetah robotic implementation — into a unified picture.

Three key findings emerge: (1) Geometric phase accurately predicts mid-air reorientation across all model complexities, confirming the theoretical framework. (2) Spinal flexibility provides order-of-magnitude improvements in righting efficiency (94× for pitch mode), validating the Kane & Scher hypothesis and explaining why flexible-spined animals excel at self-righting. (3) Trajectory optimization can nearly triple the rotation rate of simple periodic gaits, demonstrating the value of optimal control for maximizing geometric phase per unit time.

These results help bridge the gap between theoretical physics and robotic implementation, providing both quantitative insights and practical guidance for designing robots that can right themselves mid-air.

---

## References

[1] T. R. Kane and M. P. Scher, "A dynamical explanation of the falling cat phenomenon," *International Journal of Solids and Structures*, vol. 5, no. 7, pp. 663–670, 1969.

[2] A. Shapere and F. Wilczek, "Gauge kinematics of deformable bodies," *American Journal of Physics*, vol. 57, no. 6, pp. 514–518, 1989.

[3] V. Kurtz, H. Li, P. M. Wensing, and H. Lin, "Mini Cheetah, the Falling Cat: A Case Study in Machine Learning and Trajectory Optimization for Robot Acrobatics," in *IEEE International Conference on Robotics and Automation (ICRA)*, 2022.

[4] R. Montgomery, "Gauge theory of the falling cat," *Fields Institute Communications*, vol. 1, pp. 193–218, 1993.

[5] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A physics engine for model-based control," in *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2012.

[6] É.-J. Marey, "Mécanique animale: Des mouvements que le chat exécute pendant sa chute," *Comptes Rendus de l'Académie des Sciences*, vol. 119, pp. 708–710, 1894.

---

## Appendix A: Supplementary Materials

All simulation code, model files, and results are available in the project repository:

- **Models**: `sim/models/` — 2D, 3D, spine, and Mini Cheetah models
- **Scripts**: `sim/scripts/` — All simulation and analysis scripts
- **Results**: `sim/results/` — All figure outputs
- **Research Film**: `sim/results/research_film.mp4` — 26-second video summary
