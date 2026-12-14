"""
12_trajopt_ilqr.py - Falling Cat Trajectory Optimization (Direct Method + Fourier)

Uses Mini Cheetah model (zero gravity), pitch-axis righting.
Fourier series parameterization of 4 hip-flexion joint trajectories,
optimized via SLSQP to maximize net rotation per cycle.

Reference: Mini Cheetah, the Falling Cat (Kurtz et al. 2022)
"""

import mujoco
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "mini_cheetah.xml")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================
# Configuration
# ============================================================
T_PERIOD = 1.0          # Cycle period [s]
N_HARMONICS = 3         # Number of Fourier harmonics per joint
PD_KP = 500.0           # PD proportional gain
PD_KD = 10.0            # PD derivative gain
CTRL_LIMIT = 20.0       # Control torque limit (matches XML ctrlrange)

# 4 key joints (hip flexion)
JOINT_NAMES = ['FR_hip_flex', 'FL_hip_flex', 'BR_hip_flex', 'BL_hip_flex']
N_JOINTS = len(JOINT_NAMES)

# Joint angle limits (from XML)
JOINT_LIMITS = {
    'FR_hip_flex': (-2.0, 0.5),
    'FL_hip_flex': (-2.0, 0.5),
    'BR_hip_flex': (-0.5, 2.0),
    'BL_hip_flex': (-0.5, 2.0),
}

# Base (neutral) pose for each hip flexion joint
BASE_POSE = {
    'FR_hip_flex': -0.3,
    'FL_hip_flex': -0.3,
    'BR_hip_flex':  0.3,
    'BL_hip_flex':  0.3,
}

# Knee ratio: knee follows hip with this ratio (amplifies geometric phase)
KNEE_RATIO = 0.6
KNEE_BASE = -1.2


def quat_to_pitch(quat):
    """Extract pitch angle from quaternion (y-axis rotation)."""
    w, x, y, z = quat
    sin_pitch = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    return np.arcsin(sin_pitch)


def compute_pitch_from_rotation_matrix(data):
    """
    Compute pitch angle from the rotation matrix.
    More robust for tracking large rotations when combined with unwrap.
    """
    # Get trunk orientation matrix (body 1 is trunk)
    mat = data.xmat[1].reshape(3, 3)
    # Pitch = arcsin(-R[2,0])
    sin_pitch = np.clip(-mat[2, 0], -1.0, 1.0)
    return np.arcsin(sin_pitch)


class FourierTrajectory:
    """
    Fourier series parameterization of joint trajectories.

    Each joint trajectory: q_j(t) = q0_j + sum_{n=1}^{N} [a_{jn} * sin(2*pi*n*t/T)
                                                  + b_{jn} * cos(2*pi*n*t/T)]

    Uses LEFT-RIGHT SYMMETRY to reduce parameters:
      FR = FL (front legs identical)
      BR = BL (back legs identical)
    
    Parameter vector x layout (12 params for 3 harmonics):
      Front pair: [a1, b1, a2, b2, a3, b3]
      Back pair:  [a1, b1, a2, b2, a3, b3]
    Total: 2 * 2 * N_harmonics = 12 parameters (for N=3)
    """

    def __init__(self, n_harmonics=3):
        self.n_harmonics = n_harmonics

    @property
    def n_params(self):
        """Front pair + back pair, each with 2*N harmonics."""
        return 2 * 2 * self.n_harmonics

    def get_joint_angles(self, x, t, period=T_PERIOD):
        """
        Compute target angles for all 4 joints at time(s) t.

        Args:
            x: parameter vector, shape (n_params,)
               [front_a1, front_b1, ..., front_aN, front_bN,
                back_a1, back_b1, ..., back_aN, back_bN]
            t: scalar or array of times
            period: cycle duration

        Returns:
            dict {joint_name: angle(s)}, angles same shape as t
        """
        t = np.asarray(t, dtype=float)
        nh = self.n_harmonics

        # Front legs (FR, FL) - params 0 to 2*N-1
        front_q = np.full_like(t, BASE_POSE['FR_hip_flex'], dtype=float)
        for n in range(1, nh + 1):
            a_n = x[2 * (n - 1)]
            b_n = x[2 * (n - 1) + 1]
            phase = 2 * np.pi * n * t / period
            front_q += a_n * np.sin(phase) + b_n * np.cos(phase)

        # Back legs (BR, BL) - params 2*N to 4*N-1
        back_q = np.full_like(t, BASE_POSE['BR_hip_flex'], dtype=float)
        for n in range(1, nh + 1):
            idx = 2 * nh + 2 * (n - 1)
            a_n = x[idx]
            b_n = x[idx + 1]
            phase = 2 * np.pi * n * t / period
            back_q += a_n * np.sin(phase) + b_n * np.cos(phase)

        return {
            'FR_hip_flex': front_q,
            'FL_hip_flex': front_q,   # left-right symmetry
            'BR_hip_flex': back_q,
            'BL_hip_flex': back_q,    # left-right symmetry
        }


def find_joint_indices(model):
    """Find qpos/qvel/ctrl indices for all joints."""
    qpos_idx = {}
    qvel_idx = {}
    ctrl_idx = {}

    all_joints = JOINT_NAMES + [
        'FR_hip_abd', 'FR_knee', 'FL_hip_abd', 'FL_knee',
        'BR_hip_abd', 'BR_knee', 'BL_hip_abd', 'BL_knee'
    ]

    for jname in all_joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        qpos_idx[jname] = model.jnt_qposadr[jid]
        qvel_idx[jname] = model.jnt_dofadr[jid]

    for jname in all_joints:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jname)
        ctrl_idx[jname] = aid

    return qpos_idx, qvel_idx, ctrl_idx


def simulate_trajectory(x, traj_param, record=False):
    """
    Run one cycle of simulation, return net pitch rotation.

    Args:
        x: Fourier parameter vector
        traj_param: FourierTrajectory instance
        record: whether to record full trajectory

    Returns:
        If record=False: (delta_pitch_rad, max_angle_viol, max_ctrl_viol)
        If record=True: dict with full recording
    """
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    # Zero gravity
    model.opt.gravity[:] = [0, 0, 0]

    dt = model.opt.timestep
    n_steps = int(T_PERIOD / dt)

    qpos_idx, qvel_idx, ctrl_idx = find_joint_indices(model)

    # Initial state: trunk at origin, pitch=0
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 1.0   # z height
    data.qpos[3] = 1.0   # quat w=1 (no rotation)

    # Set initial joint angles from trajectory at t=0
    angles_0 = traj_param.get_joint_angles(x, 0.0)
    for jname in JOINT_NAMES:
        data.qpos[qpos_idx[jname]] = angles_0[jname]

    # Set other joints to defaults
    other_joints = ['FR_hip_abd', 'FR_knee', 'FL_hip_abd', 'FL_knee',
                    'BR_hip_abd', 'BR_knee', 'BL_hip_abd', 'BL_knee']
    other_defaults = {
        'FR_hip_abd': 0.0, 'FR_knee': KNEE_BASE,
        'FL_hip_abd': 0.0, 'FL_knee': KNEE_BASE,
        'BR_hip_abd': 0.0, 'BR_knee': KNEE_BASE,
        'BL_hip_abd': 0.0, 'BL_knee': KNEE_BASE,
    }
    for jname in other_joints:
        data.qpos[qpos_idx[jname]] = other_defaults[jname]

    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)

    # Record arrays
    if record:
        rec = {
            't': np.zeros(n_steps),
            'pitch': np.zeros(n_steps),
            'ctrl_mag': np.zeros(n_steps),
        }
        for jname in JOINT_NAMES:
            rec[jname + '_target'] = np.zeros(n_steps)
            rec[jname + '_actual'] = np.zeros(n_steps)

    max_angle_violation = 0.0
    max_ctrl_violation = 0.0

    # Knee mapping: which hip corresponds to which knee
    knee_map = {
        'FR_knee': 'FR_hip_flex',
        'FL_knee': 'FL_hip_flex',
        'BR_knee': 'BR_hip_flex',
        'BL_knee': 'BL_hip_flex',
    }

    for step in range(n_steps):
        t = step * dt

        # Compute target hip angles
        targets = traj_param.get_joint_angles(x, t)

        # PD control for 4 hip flexion joints
        for jname in JOINT_NAMES:
            pos = data.qpos[qpos_idx[jname]]
            vel = data.qvel[qvel_idx[jname]]
            target = targets[jname]
            torque = PD_KP * (target - pos) - PD_KD * vel
            torque = np.clip(torque, -CTRL_LIMIT, CTRL_LIMIT)
            data.ctrl[ctrl_idx[jname]] = torque

        # Knee joints follow hip with fixed ratio (tuck-spread effect)
        for knee_name, hip_name in knee_map.items():
            hip_target = targets[hip_name]
            hip_base = BASE_POSE[hip_name]
            # Knee bends when hip flexes (changes leg length -> inertia change)
            knee_target = KNEE_BASE - KNEE_RATIO * (hip_target - hip_base)

            pos = data.qpos[qpos_idx[knee_name]]
            vel = data.qvel[qvel_idx[knee_name]]
            torque = PD_KP * 0.8 * (knee_target - pos) - PD_KD * 0.8 * vel
            torque = np.clip(torque, -CTRL_LIMIT, CTRL_LIMIT)
            data.ctrl[ctrl_idx[knee_name]] = torque

        # Hip abduction: keep at 0
        for abd_name in ['FR_hip_abd', 'FL_hip_abd', 'BR_hip_abd', 'BL_hip_abd']:
            pos = data.qpos[qpos_idx[abd_name]]
            vel = data.qvel[qvel_idx[abd_name]]
            torque = PD_KP * 0.5 * (0.0 - pos) - PD_KD * 0.5 * vel
            torque = np.clip(torque, -CTRL_LIMIT, CTRL_LIMIT)
            data.ctrl[ctrl_idx[abd_name]] = torque

        # Check joint angle limits for hip flex joints
        for jname in JOINT_NAMES:
            pos = data.qpos[qpos_idx[jname]]
            lo, hi = JOINT_LIMITS[jname]
            if pos < lo:
                max_angle_violation = max(max_angle_violation, lo - pos)
            elif pos > hi:
                max_angle_violation = max(max_angle_violation, pos - hi)

        # Check control limits
        for c in data.ctrl:
            if abs(c) > CTRL_LIMIT:
                max_ctrl_violation = max(max_ctrl_violation, abs(c) - CTRL_LIMIT)

        mujoco.mj_step(model, data)

        if record:
            rec['t'][step] = t
            rec['pitch'][step] = compute_pitch_from_rotation_matrix(data)
            rec['ctrl_mag'][step] = np.linalg.norm(data.ctrl)
            for jname in JOINT_NAMES:
                rec[jname + '_target'][step] = targets[jname]
                rec[jname + '_actual'][step] = data.qpos[qpos_idx[jname]]

    # Compute net rotation using unwrap for accuracy
    if record:
        pitch_unwrapped = np.unwrap(rec['pitch'])
        delta_pitch = pitch_unwrapped[-1] - pitch_unwrapped[0]
        rec['delta_pitch'] = delta_pitch
        rec['pitch_unwrapped'] = pitch_unwrapped
        rec['max_angle_violation'] = max_angle_violation
        rec['max_ctrl_violation'] = max_ctrl_violation
        rec['n_steps'] = n_steps
        rec['dt'] = dt
        return rec

    # For non-record mode, we need to compute delta_pitch
    # Re-run with a quick pitch tracking
    # Actually, let's just compute from first and last step using a running unwrap
    # Simpler: do a separate short computation
    # To save time, let's approximate with just the end points
    # But we need the full history for unwrap...
    # We'll store pitch history internally when not recording too
    # For efficiency, let's compute from final quaternion using the sign of rotation
    # Actually, for optimization we just need the magnitude, 
    # but direction matters too (we want consistent direction)
    # Let's use a quick method: track pitch sign via angular velocity integration
    
    # Better approach: use the full simulation and just track cumulative
    # We already ran the simulation, let's compute delta properly
    # Since we don't have the full history here, let's use an alternative:
    # Use the quaternion and check the rotation amount via angle-axis
    quat = data.qpos[3:7]
    w, x, y, z = quat
    # Angle of rotation about y-axis from initial identity
    # For small angles this is fine, for larger we need to track
    # Let's compute from the y-component of the angle-axis representation
    angle = 2 * np.arccos(np.clip(w, -1, 1))
    # Determine sign: if y > 0, positive rotation about y
    # Actually the sign of the y-component of the rotation axis
    sin_half = np.sqrt(x*x + y*y + z*z)
    if sin_half < 1e-10:
        delta_pitch = 0.0
    else:
        # axis_y = y / sin_half
        # total_angle = angle * sign(axis_y)
        # But this is total rotation about arbitrary axis, not just pitch
        # For accuracy, let's just return the arcsin-based pitch
        delta_pitch = quat_to_pitch(quat)
        # Note: this is limited to [-pi/2, pi/2]
        # For optimization with small per-cycle rotation, this is fine
    
    return delta_pitch, max_angle_violation, max_ctrl_violation


def simulate_with_pitch_history(x, traj_param):
    """Run simulation and return full pitch history for accurate unwrapping."""
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    model.opt.gravity[:] = [0, 0, 0]

    dt = model.opt.timestep
    n_steps = int(T_PERIOD / dt)

    qpos_idx, qvel_idx, ctrl_idx = find_joint_indices(model)

    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 1.0
    data.qpos[3] = 1.0

    angles_0 = traj_param.get_joint_angles(x, 0.0)
    for jname in JOINT_NAMES:
        data.qpos[qpos_idx[jname]] = angles_0[jname]

    other_defaults = {
        'FR_hip_abd': 0.0, 'FR_knee': KNEE_BASE,
        'FL_hip_abd': 0.0, 'FL_knee': KNEE_BASE,
        'BR_hip_abd': 0.0, 'BR_knee': KNEE_BASE,
        'BL_hip_abd': 0.0, 'BL_knee': KNEE_BASE,
    }
    for jname, val in other_defaults.items():
        data.qpos[qpos_idx[jname]] = val

    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)

    pitch_hist = np.zeros(n_steps)
    max_angle_viol = 0.0
    max_ctrl_viol = 0.0

    knee_map = {
        'FR_knee': 'FR_hip_flex', 'FL_knee': 'FL_hip_flex',
        'BR_knee': 'BR_hip_flex', 'BL_knee': 'BL_hip_flex',
    }

    for step in range(n_steps):
        t = step * dt
        targets = traj_param.get_joint_angles(x, t)

        # Hip flex PD control
        for jname in JOINT_NAMES:
            pos = data.qpos[qpos_idx[jname]]
            vel = data.qvel[qvel_idx[jname]]
            torque = PD_KP * (targets[jname] - pos) - PD_KD * vel
            torque = np.clip(torque, -CTRL_LIMIT, CTRL_LIMIT)
            data.ctrl[ctrl_idx[jname]] = torque

        # Knee following
        for knee_name, hip_name in knee_map.items():
            hip_dev = targets[hip_name] - BASE_POSE[hip_name]
            knee_target = KNEE_BASE - KNEE_RATIO * hip_dev
            pos = data.qpos[qpos_idx[knee_name]]
            vel = data.qvel[qvel_idx[knee_name]]
            torque = PD_KP * 0.8 * (knee_target - pos) - PD_KD * 0.8 * vel
            torque = np.clip(torque, -CTRL_LIMIT, CTRL_LIMIT)
            data.ctrl[ctrl_idx[knee_name]] = torque

        # Abduction hold
        for abd_name in ['FR_hip_abd', 'FL_hip_abd', 'BR_hip_abd', 'BL_hip_abd']:
            pos = data.qpos[qpos_idx[abd_name]]
            vel = data.qvel[qvel_idx[abd_name]]
            torque = PD_KP * 0.5 * (0.0 - pos) - PD_KD * 0.5 * vel
            torque = np.clip(torque, -CTRL_LIMIT, CTRL_LIMIT)
            data.ctrl[ctrl_idx[abd_name]] = torque

        # Check limits
        for jname in JOINT_NAMES:
            pos = data.qpos[qpos_idx[jname]]
            lo, hi = JOINT_LIMITS[jname]
            if pos < lo:
                max_angle_viol = max(max_angle_viol, lo - pos)
            elif pos > hi:
                max_angle_viol = max(max_angle_viol, pos - hi)

        for c in data.ctrl:
            if abs(c) > CTRL_LIMIT:
                max_ctrl_viol = max(max_ctrl_viol, abs(c) - CTRL_LIMIT)

        mujoco.mj_step(model, data)
        pitch_hist[step] = compute_pitch_from_rotation_matrix(data)

    pitch_unwrapped = np.unwrap(pitch_hist)
    delta_pitch = pitch_unwrapped[-1] - pitch_unwrapped[0]

    return delta_pitch, max_angle_viol, max_ctrl_viol


def objective(x, traj_param):
    """
    Objective: minimize -delta_pitch (i.e., maximize positive pitch rotation).
    Uses full pitch history with unwrap for accuracy.
    
    Note: We maximize the signed rotation (not absolute value) to avoid the
    non-smoothness of abs() which degrades finite-difference gradient estimates.
    The scissor gait pattern produces rotation in a consistent direction.
    """
    delta_pitch, angle_viol, ctrl_viol = simulate_with_pitch_history(x, traj_param)

    # Primary objective: maximize |pitch rotation|
    # We minimize delta_pitch, which makes it more negative (baseline scissor gait
    # produces negative pitch rotation). This avoids the non-smooth abs() function
    # that would degrade finite-difference gradient estimates.
    obj = delta_pitch

    # Soft constraint penalties (quadratic)
    penalty = 80.0 * angle_viol**2 + 20.0 * ctrl_viol**2

    return obj + penalty


def constraint_angle(x, traj_param):
    """Inequality constraint: angle violation <= 0 (i.e., return >= 0 when feasible)."""
    _, angle_viol, _ = simulate_with_pitch_history(x, traj_param)
    return -angle_viol  # SLSQP requires constraint >= 0


def create_sine_baseline(traj_param, amp=0.7):
    """
    Create parameter vector for simple sine scissor gait.
    Front legs positive sin, back legs negative sin (scissor mode).
    
    Parameter layout: [front_a1, front_b1, front_a2, front_b2, front_a3, front_b3,
                       back_a1, back_b1, back_a2, back_b2, back_a3, back_b3]
    """
    x = np.zeros(traj_param.n_params)
    nh = traj_param.n_harmonics

    # Front: 1st harmonic sine
    x[0] = amp   # front_a1

    # Back: 1st harmonic negative sine (anti-phase = scissor)
    x[2 * nh + 0] = -amp   # back_a1

    return x


if __name__ == "__main__":
    print("=" * 70)
    print("Falling Cat Trajectory Optimization - Direct Method + Fourier")
    print("Mini Cheetah Model | Zero Gravity | Pitch Axis")
    print("=" * 70)

    # ============================================================
    # Initialization
    # ============================================================
    traj_param = FourierTrajectory(n_harmonics=N_HARMONICS)
    n_params = traj_param.n_params

    print(f"\nConfiguration:")
    print(f"  Joints: {N_JOINTS} ({', '.join(JOINT_NAMES)})")
    print(f"  Symmetry: left-right symmetric (FR=FL, BR=BL)")
    print(f"  Harmonics: {N_HARMONICS} per pair")
    print(f"  Design variables: {n_params}")
    print(f"  Period: {T_PERIOD}s")
    print(f"  PD gains: Kp={PD_KP}, Kd={PD_KD}")
    print(f"  Knee follow ratio: {KNEE_RATIO}")

    # ============================================================
    # Baseline: simple sine (scissor) trajectory
    # ============================================================
    print(f"\n{'='*70}")
    print("Baseline: Simple Sine (Scissor) Trajectory")
    print("=" * 70)

    # Baseline amplitude: safely within 1st harmonic bound
    # 1st harmonic bound = 0.8 * min_range = 0.8 * 0.8 = 0.64
    # Use 0.55 to leave margin for PD tracking overshoot
    amp_baseline = 0.55
    x_sine = create_sine_baseline(traj_param, amp=amp_baseline)

    t0 = time.time()
    rec_sine = simulate_trajectory(x_sine, traj_param, record=True)
    t_sine = time.time() - t0

    delta_sine = np.degrees(rec_sine['delta_pitch'])
    print(f"\n  Sine trajectory result:")
    print(f"    Pitch rotation per cycle: {delta_sine:+.3f} deg")
    print(f"    Max angle violation: {rec_sine['max_angle_violation']:.6f} rad")
    print(f"    Max torque violation: {rec_sine['max_ctrl_violation']:.6f}")
    print(f"    Simulation time: {t_sine:.3f}s")

    # ============================================================
    # Optimization
    # ============================================================
    print(f"\n{'='*70}")
    print("Trajectory Optimization (trust-constr)")
    print("=" * 70)

    # Initial guess: sine baseline + small higher-harmonic perturbations
    x0 = x_sine.copy()
    nh = traj_param.n_harmonics
    # Add 2nd and 3rd harmonic seeds to give optimizer room to shape the trajectory
    # Front pair: small positive 2nd harmonic
    x0[2] = 0.08   # front_a2
    x0[3] = 0.04   # front_b2
    x0[4] = 0.02   # front_a3
    x0[5] = 0.01   # front_b3
    # Back pair: small negative 2nd harmonic (anti-phase pattern)
    x0[2*nh + 2] = -0.08   # back_a2
    x0[2*nh + 3] = -0.04   # back_b2
    x0[2*nh + 4] = -0.02   # back_a3
    x0[2*nh + 5] = -0.01   # back_b3

    # Variable bounds: per-harmonic amplitude limits
    # Higher harmonics get smaller bounds
    bounds = []
    harmonic_scales = [0.85, 0.45, 0.25]  # scale factor for each harmonic order

    # Front pair bounds
    front_range = min(
        abs(JOINT_LIMITS['FR_hip_flex'][1] - BASE_POSE['FR_hip_flex']),
        abs(JOINT_LIMITS['FR_hip_flex'][0] - BASE_POSE['FR_hip_flex'])
    )
    for n in range(N_HARMONICS):
        hm_amp = front_range * harmonic_scales[n]
        bounds.append((-hm_amp, hm_amp))  # front a_n
        bounds.append((-hm_amp, hm_amp))  # front b_n

    # Back pair bounds
    back_range = min(
        abs(JOINT_LIMITS['BR_hip_flex'][1] - BASE_POSE['BR_hip_flex']),
        abs(JOINT_LIMITS['BR_hip_flex'][0] - BASE_POSE['BR_hip_flex'])
    )
    for n in range(N_HARMONICS):
        hm_amp = back_range * harmonic_scales[n]
        bounds.append((-hm_amp, hm_amp))  # back a_n
        bounds.append((-hm_amp, hm_amp))  # back b_n

    print(f"\n  Initial rotation: {abs(delta_sine):.3f} deg/cycle")
    print(f"  Method: trust-constr (scipy.optimize.minimize)")
    print(f"  Starting optimization...")
    print()

    t_opt_start = time.time()

    result = minimize(
        lambda x: objective(x, traj_param),
        x0,
        method='trust-constr',
        bounds=bounds,
        options={
            'maxiter': 80,
            'gtol': 1e-3,
            'xtol': 1e-5,
            'disp': True,
            'verbose': 1,
        }
    )

    t_opt = time.time() - t_opt_start

    print(f"\n  Optimization complete:")
    print(f"    Success: {result.success}")
    print(f"    Iterations: {result.nit}")
    print(f"    Function evaluations: {result.nfev}")
    print(f"    Optimization time: {t_opt:.1f}s")
    print(f"    Message: {result.message}")

    x_opt = result.x

    # ============================================================
    # Detailed evaluation of optimized result
    # ============================================================
    print(f"\n{'='*70}")
    print("Detailed Evaluation of Optimized Trajectory")
    print("=" * 70)

    rec_opt = simulate_trajectory(x_opt, traj_param, record=True)
    delta_opt = np.degrees(rec_opt['delta_pitch'])

    print(f"\n  Optimized trajectory result:")
    print(f"    Pitch rotation per cycle: {delta_opt:+.3f} deg")
    print(f"    Max angle violation: {rec_opt['max_angle_violation']:.6f} rad")
    print(f"    Max torque violation: {rec_opt['max_ctrl_violation']:.6f}")

    improvement = (abs(delta_opt) - abs(delta_sine)) / abs(delta_sine) * 100
    print(f"\n  Comparison:")
    print(f"    Sine baseline:  {abs(delta_sine):.3f} deg/cycle")
    print(f"    Optimized:      {abs(delta_opt):.3f} deg/cycle")
    print(f"    Improvement:    {improvement:+.2f}%")

    # ============================================================
    # Plotting
    # ============================================================
    print(f"\n{'='*70}")
    print("Generating Result Plots")
    print("=" * 70)

    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(4, 3, hspace=0.4, wspace=0.3)

    t_axis = rec_sine['t']

    # --- Row 1: Rotation comparison ---

    # 1. Cumulative pitch rotation
    ax = fig.add_subplot(gs[0, 0])
    pitch_sine_deg = np.degrees(rec_sine['pitch_unwrapped'] - rec_sine['pitch_unwrapped'][0])
    pitch_opt_deg = np.degrees(rec_opt['pitch_unwrapped'] - rec_opt['pitch_unwrapped'][0])
    ax.plot(t_axis, pitch_sine_deg, 'b-', lw=2,
            label=f'Sine baseline ({abs(delta_sine):.2f} deg)')
    ax.plot(t_axis, pitch_opt_deg, 'r-', lw=2,
            label=f'Optimized ({abs(delta_opt):.2f} deg)')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Cumulative pitch rotation [deg]')
    ax.set_title('Pitch Rotation per Cycle')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', ls=':', alpha=0.5)

    # 2. Bar comparison
    ax = fig.add_subplot(gs[0, 1])
    methods = ['Sine\nBaseline', 'Optimized\nTrajectory']
    values = [abs(delta_sine), abs(delta_opt)]
    colors = ['steelblue', 'coral']
    bars = ax.bar(methods, values, color=colors, alpha=0.8, width=0.5)
    ax.set_ylabel('Net pitch rotation [deg/cycle]')
    ax.set_title('Rotation per Cycle Comparison')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f'{val:.2f} deg', ha='center', va='bottom', fontweight='bold', fontsize=10)

    # 3. Summary text box
    ax = fig.add_subplot(gs[0, 2])
    ax.axis('off')
    summary_text = (
        f"Optimization Summary\n\n"
        f"Method: trust-constr direct method\n"
        f"Parameterization: {N_HARMONICS}-harmonic Fourier x 2 pairs\n"
        f"  (left-right symmetric: FR=FL, BR=BL)\n"
        f"Design variables: {n_params}\n"
        f"Iterations: {result.nit}\n"
        f"Opt time: {t_opt:.1f}s\n\n"
        f"Sine baseline: {abs(delta_sine):.3f} deg/cycle\n"
        f"Optimized: {abs(delta_opt):.3f} deg/cycle\n"
        f"Improvement: {improvement:+.1f}%\n\n"
        f"Model: Mini Cheetah (zero g)\n"
        f"Period: {T_PERIOD}s\n"
        f"PD: Kp={PD_KP}, Kd={PD_KD}\n"
        f"Knee follow ratio: {KNEE_RATIO}"
    )
    ax.text(0.05, 0.95, summary_text, fontsize=10, va='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8),
            linespacing=1.5, family='monospace')

    # --- Rows 2-3: 4 joint trajectories ---

    joint_colors = {
        'FR_hip_flex': '#e67e22', 'FL_hip_flex': '#f39c12',
        'BR_hip_flex': '#8e44ad', 'BL_hip_flex': '#9b59b6'
    }
    joint_labels = {
        'FR_hip_flex': 'FR hip flex', 'FL_hip_flex': 'FL hip flex',
        'BR_hip_flex': 'BR hip flex', 'BL_hip_flex': 'BL hip flex'
    }

    for idx, jname in enumerate(JOINT_NAMES):
        row = 1 + idx // 2
        col = idx % 2

        ax = fig.add_subplot(gs[row, col])

        ax.plot(t_axis, np.degrees(rec_sine[jname + '_target']),
                'b--', lw=1.5, alpha=0.7, label='Sine target')
        ax.plot(t_axis, np.degrees(rec_opt[jname + '_target']),
                'r-', lw=2, label='Optimized target')

        # Joint limits
        lo, hi = JOINT_LIMITS[jname]
        ax.axhline(y=np.degrees(lo), color='red', ls=':', alpha=0.5, label='Joint limit')
        ax.axhline(y=np.degrees(hi), color='red', ls=':', alpha=0.5)

        # Base pose
        ax.axhline(y=np.degrees(BASE_POSE[jname]), color='gray', ls='--', alpha=0.4, label='Base pose')

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Joint angle [deg]')
        ax.set_title(f'{joint_labels[jname]} trajectory')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # --- Row 4: shape space + tracking error + Fourier coefficients ---

    # 10. Shape space: front vs back (average)
    ax = fig.add_subplot(gs[3, 0])
    front_sine = (rec_sine['FR_hip_flex_target'] + rec_sine['FL_hip_flex_target']) / 2
    back_sine = (rec_sine['BR_hip_flex_target'] + rec_sine['BL_hip_flex_target']) / 2
    front_opt = (rec_opt['FR_hip_flex_target'] + rec_opt['FL_hip_flex_target']) / 2
    back_opt = (rec_opt['BR_hip_flex_target'] + rec_opt['BL_hip_flex_target']) / 2

    ax.plot(front_sine, back_sine, 'b-', lw=2, label='Sine')
    ax.plot(front_opt, back_opt, 'r-', lw=2, label='Optimized')
    ax.set_xlabel('Front hip flex (avg) [rad]')
    ax.set_ylabel('Back hip flex (avg) [rad]')
    ax.set_title('Shape Space Trajectory (one cycle)')
    ax.set_aspect('equal')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 11. Joint tracking error (optimized trajectory)
    ax = fig.add_subplot(gs[3, 1])
    for jname in ['FR_hip_flex', 'BR_hip_flex']:
        error = rec_opt[jname + '_target'] - rec_opt[jname + '_actual']
        ax.plot(t_axis, np.degrees(error), lw=1.2, label=joint_labels[jname])
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Tracking error [deg]')
    ax.set_title('Joint Tracking Error (optimized)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', ls=':', alpha=0.5)

    # 12. Fourier coefficients comparison (front vs back pair)
    ax = fig.add_subplot(gs[3, 2])

    nh = N_HARMONICS
    coeff_names = []
    front_sine_vals = []
    front_opt_vals = []
    back_sine_vals = []
    back_opt_vals = []
    for n in range(1, nh + 1):
        coeff_names.append(f'F_a{n}')
        front_sine_vals.append(x_sine[2*(n-1)])
        front_opt_vals.append(x_opt[2*(n-1)])
        coeff_names.append(f'F_b{n}')
        front_sine_vals.append(x_sine[2*(n-1)+1])
        front_opt_vals.append(x_opt[2*(n-1)+1])
        coeff_names.append(f'B_a{n}')
        back_sine_vals.append(x_sine[2*nh + 2*(n-1)])
        back_opt_vals.append(x_opt[2*nh + 2*(n-1)])
        coeff_names.append(f'B_b{n}')
        back_sine_vals.append(x_sine[2*nh + 2*(n-1)+1])
        back_opt_vals.append(x_opt[2*nh + 2*(n-1)+1])

    x_pos = np.arange(len(coeff_names))
    w = 0.35
    # Combine front and back into one bar chart
    all_sine = front_sine_vals + back_sine_vals
    all_opt = front_opt_vals + back_opt_vals
    ax.bar(x_pos - w/2, all_sine, w, label='Sine baseline', color='steelblue', alpha=0.8)
    ax.bar(x_pos + w/2, all_opt, w, label='Optimized', color='coral', alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(coeff_names, fontsize=8)
    ax.set_ylabel('Coefficient value')
    ax.set_title('Fourier Coefficients (F=front, B=back)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0, color='black', lw=0.5)

    # Save
    output_path = os.path.join(RESULTS_DIR, "12_trajopt_ilqr.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n  Result figure saved: {output_path}")

    # ============================================================
    # Final summary
    # ============================================================
    print(f"\n{'='*70}")
    print("FINAL RESULT SUMMARY")
    print("=" * 70)
    print(f"""
  Model: Mini Cheetah (zero gravity, pitch axis)
  Parameterization: {N_HARMONICS}-harmonic Fourier x 2 pairs (L-R symmetric) = {n_params} variables
  Optimizer: trust-constr (scipy.optimize.minimize)
  Period: {T_PERIOD}s
  Knee follow ratio: {KNEE_RATIO}

  [Comparison]
    Sine baseline:  {abs(delta_sine):.3f} deg / cycle
    Optimized:      {abs(delta_opt):.3f} deg / cycle
    Improvement:    {improvement:+.2f}%

  [Optimization Details]
    Iterations: {result.nit}
    Function evals: {result.nfev}
    Opt time: {t_opt:.1f}s
    Success: {result.success}

  [Constraint Satisfaction]
    Max angle violation:  {rec_opt['max_angle_violation']:.6f} rad
    Max torque violation: {rec_opt['max_ctrl_violation']:.6f}
    """)
    print("=" * 70)
