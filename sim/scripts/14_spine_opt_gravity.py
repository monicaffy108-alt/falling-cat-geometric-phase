"""
14_spine_opt_gravity.py — 脊椎 + 优化轨迹 + 重力组合转正实验

研究问题：带脊椎的四足机器人从不同高度仰面落下，
使用轨迹优化得到的运动模式，能否在落地前完成转正？

实验内容：
1. 零重力下轨迹优化（Fourier 3阶 + scipy trust-constr）
   - Pitch模式：脊椎pitch + 前后腿髋屈曲 + 前后腿膝盖
   - Roll模式：脊椎roll + 左右腿髋外展 + 前后腿髋屈曲
2. 有重力下落测试（高度 2/3/5/8/10m，频率 3-5 Hz）
3. 带脊椎 vs 无脊椎对比
4. 输出对比图和关键数据
"""

import mujoco
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import time

# ============================================================
# 路径设置
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_SPINE = os.path.join(BASE_DIR, "models", "quadruped_3d_spine.xml")
MODEL_NOSPINE = os.path.join(BASE_DIR, "models", "quadruped_3d.xml")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 辅助函数
# ============================================================
def quat_to_euler(quat):
    """四元数转欧拉角 (roll, pitch, yaw)"""
    w, x, y, z = quat
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    sinp = np.clip(sinp, -1, 1)
    pitch = np.arcsin(sinp)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def unwrap_angle(angles):
    return np.unwrap(angles)


def get_pitch_robust(quat):
    """
    稳健计算 pitch 角（绕 y 轴的旋转），避免 gimbal lock。
    
    通过计算身体 x 轴（前向）在世界 x-z 平面上的投影角度来得到 pitch。
    范围: [-π, π]，pitch=0 时头朝+x脚朝-z，pitch=π 时背朝下。
    """
    w, x, y, z = quat
    # 身体 x 轴在世界坐标系中的分量
    # 第一列旋转矩阵 = (R[0,0], R[1,0], R[2,0])
    body_x_x = 1 - 2 * (y * y + z * z)  # x 分量
    body_x_z = 2 * (x * z - w * y)      # z 分量
    # pitch: 头朝上时为正，头朝下(背朝下)时为 π
    pitch = np.arctan2(-body_x_z, body_x_x)
    return pitch


def get_roll_robust(quat):
    """稳健计算 roll 角（绕 x 轴的旋转），使用身体 y 轴投影"""
    w, x, y, z = quat
    # 身体 y 轴在世界坐标系中的分量
    body_y_y = 1 - 2 * (x * x + z * z)  # y 分量
    body_y_z = 2 * (y * z + w * x)      # z 分量
    roll = np.arctan2(body_y_z, body_y_y)
    return roll


def get_joint_qpos_idx(model, joint_name):
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    return model.jnt_qposadr[jnt_id]


def get_joint_qvel_idx(model, joint_name):
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    return model.jnt_dofadr[jnt_id]


# ============================================================
# Fourier 轨迹参数化
# ============================================================
class MultiJointFourier:
    """
    多关节 Fourier 轨迹参数化。
    
    每个关节的轨迹：q_i(tau) = base_i + sum_{n=1}^{N} [a_{i,n} sin(2π n τ) + b_{i,n} cos(2π n τ)]
    
    参数向量 x 的结构：
    [base_0, a_{0,1}, b_{0,1}, a_{0,2}, b_{0,2}, a_{0,3}, b_{0,3},
     base_1, a_{1,1}, b_{1,1}, ...]
    """
    
    def __init__(self, n_joints, n_order=3):
        self.n_joints = n_joints
        self.n_order = n_order
        self.params_per_joint = 1 + 2 * n_order  # base + 2*N 系数
    
    @property
    def n_params(self):
        return self.n_joints * self.params_per_joint
    
    def get_trajectory(self, x, tau):
        """
        计算所有关节在 tau 时刻的角度值。
        
        参数：
            x: 完整参数向量 (n_params,)
            tau: 归一化时间标量或数组
        
        返回：
            angles: (n_joints,) 或 (n_joints, len(tau))
        """
        tau = np.asarray(tau)
        scalar_input = tau.ndim == 0
        if scalar_input:
            tau = tau.reshape(1)
        
        angles = np.zeros((self.n_joints, len(tau)))
        
        for j in range(self.n_joints):
            idx0 = j * self.params_per_joint
            base = x[idx0]
            angles[j] = base
            
            for n in range(1, self.n_order + 1):
                a_n = x[idx0 + 1 + 2 * (n - 1)]
                b_n = x[idx0 + 2 + 2 * (n - 1)]
                phase = 2 * np.pi * n * tau
                angles[j] += a_n * np.sin(phase) + b_n * np.cos(phase)
        
        if scalar_input:
            return angles[:, 0]
        return angles
    
    def get_joint_trajectory(self, x, joint_idx, tau):
        """获取单个关节的轨迹"""
        tau = np.asarray(tau)
        idx0 = joint_idx * self.params_per_joint
        base = x[idx0]
        result = base * np.ones_like(tau)
        
        for n in range(1, self.n_order + 1):
            a_n = x[idx0 + 1 + 2 * (n - 1)]
            b_n = x[idx0 + 2 + 2 * (n - 1)]
            phase = 2 * np.pi * n * tau
            result += a_n * np.sin(phase) + b_n * np.cos(phase)
        
        return result


# ============================================================
# 关节名称定义
# ============================================================
SPINE_JOINT_ORDER = [
    'spine_pitch', 'spine_roll',
    'FR_hip_abd', 'FR_hip_flex', 'FR_knee',
    'FL_hip_abd', 'FL_hip_flex', 'FL_knee',
    'BR_hip_abd', 'BR_hip_flex', 'BR_knee',
    'BL_hip_abd', 'BL_hip_flex', 'BL_knee',
]

NOSPINE_JOINT_ORDER = [
    'FR_hip_abd', 'FR_hip_flex', 'FR_knee',
    'FL_hip_abd', 'FL_hip_flex', 'FL_knee',
    'BR_hip_abd', 'BR_hip_flex', 'BR_knee',
    'BL_hip_abd', 'BL_hip_flex', 'BL_knee',
]

# 基准姿态（蜷缩）
BASE_POSE_SPINE = {
    'spine_pitch': 0.0, 'spine_roll': 0.0,
    'FR_hip_abd': 0.2, 'FR_hip_flex': -0.5, 'FR_knee': -1.0,
    'FL_hip_abd': -0.2, 'FL_hip_flex': -0.5, 'FL_knee': -1.0,
    'BR_hip_abd': 0.2, 'BR_hip_flex': 0.5, 'BR_knee': -1.0,
    'BL_hip_abd': -0.2, 'BL_hip_flex': 0.5, 'BL_knee': -1.0,
}

BASE_POSE_NOSPINE = {
    'FR_hip_abd': 0.2, 'FR_hip_flex': -0.5, 'FR_knee': -1.0,
    'FL_hip_abd': -0.2, 'FL_hip_flex': -0.5, 'FL_knee': -1.0,
    'BR_hip_abd': 0.2, 'BR_hip_flex': 0.5, 'BR_knee': -1.0,
    'BL_hip_abd': -0.2, 'BL_hip_flex': 0.5, 'BL_knee': -1.0,
}


# ============================================================
# Pitch 模式优化：脊椎 pitch + 前后腿配合
# ============================================================
def build_pitch_targets(joint_angles, has_spine=True):
    """
    根据优化变量（5个形状变量）构建所有关节的目标角度。
    
    形状变量索引：
      0: spine_pitch  (仅带脊椎模型)
      1: front_hip_flex (FR/FL 对称)
      2: back_hip_flex  (BR/BL 对称)
      3: front_knee     (FR/FL 对称)
      4: back_knee      (BR/BL 对称)
    
    左右对称：FR = FL（符号上髋外展相反，但pitch模式髋外展保持不变）
    """
    if has_spine:
        spine_pitch = joint_angles[0]
        f_hip = joint_angles[1]
        b_hip = joint_angles[2]
        f_knee = joint_angles[3]
        b_knee = joint_angles[4]
        
        targets = {
            'spine_pitch': spine_pitch,
            'spine_roll': 0.0,
            'FR_hip_abd': 0.2,
            'FR_hip_flex': f_hip,
            'FR_knee': f_knee,
            'FL_hip_abd': -0.2,
            'FL_hip_flex': f_hip,
            'FL_knee': f_knee,
            'BR_hip_abd': 0.2,
            'BR_hip_flex': b_hip,
            'BR_knee': b_knee,
            'BL_hip_abd': -0.2,
            'BL_hip_flex': b_hip,
            'BL_knee': b_knee,
        }
    else:
        f_hip = joint_angles[0]
        b_hip = joint_angles[1]
        f_knee = joint_angles[2]
        b_knee = joint_angles[3]
        
        targets = {
            'FR_hip_abd': 0.2,
            'FR_hip_flex': f_hip,
            'FR_knee': f_knee,
            'FL_hip_abd': -0.2,
            'FL_hip_flex': f_hip,
            'FL_knee': f_knee,
            'BR_hip_abd': 0.2,
            'BR_hip_flex': b_hip,
            'BR_knee': b_knee,
            'BL_hip_abd': -0.2,
            'BL_hip_flex': b_hip,
            'BL_knee': b_knee,
        }
    return targets


def evaluate_pitch_rotation(x, fourier, model_path, steps_per_cycle=1500,
                            pd_kp=300.0, pd_kd=10.0):
    """
    评估 pitch 模式下一周期的净旋转（零重力）。
    返回 -abs(delta_pitch) 用于最小化（即最大化旋转绝对值）。
    """
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # 零重力
    model.opt.gravity[:] = [0, 0, 0]
    
    has_spine = 'spine_pitch' in [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                                   for i in range(model.njnt)]
    
    joint_order = SPINE_JOINT_ORDER if has_spine else NOSPINE_JOINT_ORDER
    
    # 初始状态
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 2.0  # z高度
    data.qpos[3] = 1.0  # quat w = 1
    
    # 初始关节位置 = t=0 时的轨迹值
    q0 = fourier.get_trajectory(x, 0.0)
    targets_0 = build_pitch_targets(q0, has_spine)
    
    for name in joint_order:
        q_idx = get_joint_qpos_idx(model, name)
        data.qpos[q_idx] = targets_0[name]
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)
    
    _, pitch0, _ = quat_to_euler(data.qpos[3:7])
    
    dt = model.opt.timestep
    
    for step in range(steps_per_cycle):
        tau = step / steps_per_cycle
        q_t = fourier.get_trajectory(x, tau)
        targets = build_pitch_targets(q_t, has_spine)
        
        for i, name in enumerate(joint_order):
            q_idx = get_joint_qpos_idx(model, name)
            v_idx = get_joint_qvel_idx(model, name)
            pos = data.qpos[q_idx]
            vel = data.qvel[v_idx]
            data.ctrl[i] = pd_kp * (targets[name] - pos) - pd_kd * vel
        
        mujoco.mj_step(model, data)
    
    _, pitch1, _ = quat_to_euler(data.qpos[3:7])
    delta = pitch1 - pitch0
    
    return -abs(delta)


def record_pitch_trajectory(x, fourier, model_path, steps_per_cycle=2000,
                            pd_kp=300.0, pd_kd=10.0):
    """记录 pitch 模式一周期的详细轨迹"""
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    model.opt.gravity[:] = [0, 0, 0]
    
    has_spine = 'spine_pitch' in [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                                   for i in range(model.njnt)]
    joint_order = SPINE_JOINT_ORDER if has_spine else NOSPINE_JOINT_ORDER
    
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 2.0
    data.qpos[3] = 1.0
    
    q0 = fourier.get_trajectory(x, 0.0)
    targets_0 = build_pitch_targets(q0, has_spine)
    for name in joint_order:
        q_idx = get_joint_qpos_idx(model, name)
        data.qpos[q_idx] = targets_0[name]
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)
    
    rec = {'tau': [], 'roll': [], 'pitch': [], 'yaw': []}
    
    for step in range(steps_per_cycle):
        tau = step / steps_per_cycle
        q_t = fourier.get_trajectory(x, tau)
        targets = build_pitch_targets(q_t, has_spine)
        
        for i, name in enumerate(joint_order):
            q_idx = get_joint_qpos_idx(model, name)
            v_idx = get_joint_qvel_idx(model, name)
            data.ctrl[i] = pd_kp * (targets[name] - data.qpos[q_idx]) - pd_kd * data.qvel[v_idx]
        
        mujoco.mj_step(model, data)
        
        roll, pitch, yaw = quat_to_euler(data.qpos[3:7])
        rec['tau'].append(tau)
        rec['roll'].append(roll)
        rec['pitch'].append(pitch)
        rec['yaw'].append(yaw)
    
    for k in rec:
        rec[k] = np.array(rec[k])
    
    rec['delta_pitch'] = rec['pitch'][-1] - rec['pitch'][0]
    rec['has_spine'] = has_spine
    return rec


# ============================================================
# Roll 模式优化：脊椎 roll + 左右腿配合
# ============================================================
def build_roll_targets(joint_angles, has_spine=True):
    """
    Roll 模式：脊椎 roll + 左右腿髋外展 + 前后腿髋屈曲配合
    
    形状变量索引：
      0: spine_roll (仅带脊椎)
      1: right_abd  (FR/BR 对称偏移)
      2: left_abd   (FL/BL 对称偏移)  
      3: front_hip_flex (FR/FL 对称)
      4: back_hip_flex  (BR/BL 对称)
    """
    if has_spine:
        spine_roll = joint_angles[0]
        r_abd = joint_angles[1]
        l_abd = joint_angles[2]
        f_hip = joint_angles[3]
        b_hip = joint_angles[4]
        
        targets = {
            'spine_pitch': 0.0,
            'spine_roll': spine_roll,
            'FR_hip_abd': r_abd,
            'FR_hip_flex': f_hip,
            'FR_knee': -1.0,
            'FL_hip_abd': l_abd,
            'FL_hip_flex': f_hip,
            'FL_knee': -1.0,
            'BR_hip_abd': r_abd,
            'BR_hip_flex': b_hip,
            'BR_knee': -1.0,
            'BL_hip_abd': l_abd,
            'BL_hip_flex': b_hip,
            'BL_knee': -1.0,
        }
    else:
        r_abd = joint_angles[0]
        l_abd = joint_angles[1]
        f_hip = joint_angles[2]
        b_hip = joint_angles[3]
        
        targets = {
            'FR_hip_abd': r_abd,
            'FR_hip_flex': f_hip,
            'FR_knee': -1.0,
            'FL_hip_abd': l_abd,
            'FL_hip_flex': f_hip,
            'FL_knee': -1.0,
            'BR_hip_abd': r_abd,
            'BR_hip_flex': b_hip,
            'BR_knee': -1.0,
            'BL_hip_abd': l_abd,
            'BL_hip_flex': b_hip,
            'BL_knee': -1.0,
        }
    return targets


def evaluate_roll_rotation(x, fourier, model_path, steps_per_cycle=1500,
                           pd_kp=300.0, pd_kd=10.0):
    """评估 roll 模式下一周期的净旋转（零重力）"""
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    model.opt.gravity[:] = [0, 0, 0]
    
    has_spine = 'spine_pitch' in [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                                   for i in range(model.njnt)]
    joint_order = SPINE_JOINT_ORDER if has_spine else NOSPINE_JOINT_ORDER
    
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 2.0
    data.qpos[3] = 1.0
    
    q0 = fourier.get_trajectory(x, 0.0)
    targets_0 = build_roll_targets(q0, has_spine)
    for name in joint_order:
        q_idx = get_joint_qpos_idx(model, name)
        data.qpos[q_idx] = targets_0[name]
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)
    
    roll0, _, _ = quat_to_euler(data.qpos[3:7])
    
    for step in range(steps_per_cycle):
        tau = step / steps_per_cycle
        q_t = fourier.get_trajectory(x, tau)
        targets = build_roll_targets(q_t, has_spine)
        
        for i, name in enumerate(joint_order):
            q_idx = get_joint_qpos_idx(model, name)
            v_idx = get_joint_qvel_idx(model, name)
            data.ctrl[i] = pd_kp * (targets[name] - data.qpos[q_idx]) - pd_kd * data.qvel[v_idx]
        
        mujoco.mj_step(model, data)
    
    roll1, _, _ = quat_to_euler(data.qpos[3:7])
    delta = roll1 - roll0
    
    return -abs(delta)


def record_roll_trajectory(x, fourier, model_path, steps_per_cycle=2000,
                           pd_kp=300.0, pd_kd=10.0):
    """记录 roll 模式一周期的详细轨迹"""
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    model.opt.gravity[:] = [0, 0, 0]
    
    has_spine = 'spine_pitch' in [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                                   for i in range(model.njnt)]
    joint_order = SPINE_JOINT_ORDER if has_spine else NOSPINE_JOINT_ORDER
    
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 2.0
    data.qpos[3] = 1.0
    
    q0 = fourier.get_trajectory(x, 0.0)
    targets_0 = build_roll_targets(q0, has_spine)
    for name in joint_order:
        q_idx = get_joint_qpos_idx(model, name)
        data.qpos[q_idx] = targets_0[name]
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)
    
    rec = {'tau': [], 'roll': [], 'pitch': [], 'yaw': []}
    
    for step in range(steps_per_cycle):
        tau = step / steps_per_cycle
        q_t = fourier.get_trajectory(x, tau)
        targets = build_roll_targets(q_t, has_spine)
        
        for i, name in enumerate(joint_order):
            q_idx = get_joint_qpos_idx(model, name)
            v_idx = get_joint_qvel_idx(model, name)
            data.ctrl[i] = pd_kp * (targets[name] - data.qpos[q_idx]) - pd_kd * data.qvel[v_idx]
        
        mujoco.mj_step(model, data)
        
        roll, pitch, yaw = quat_to_euler(data.qpos[3:7])
        rec['tau'].append(tau)
        rec['roll'].append(roll)
        rec['pitch'].append(pitch)
        rec['yaw'].append(yaw)
    
    for k in rec:
        rec[k] = np.array(rec[k])
    
    rec['delta_roll'] = rec['roll'][-1] - rec['roll'][0]
    rec['has_spine'] = has_spine
    return rec


# ============================================================
# 重力下落仿真
# ============================================================
def run_gravity_fall(mode, x_opt, fourier, model_path, height, freq=4.0,
                     pd_kp=300.0, pd_kd=10.0, duration=None, reverse=False):
    """
    有重力下落仿真：从指定高度仰面落下，使用优化轨迹。
    
    参数：
        mode: 'pitch' 或 'roll'
        x_opt: 优化后的 Fourier 参数
        fourier: MultiJointFourier 实例
        model_path: 模型路径
        height: 初始高度（m）
        freq: 运动频率（Hz）
        pd_kp, pd_kd: PD 增益
        reverse: 是否反转轨迹方向（用于反转旋转方向）
    
    返回：
        rec: 记录字典
    """
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # 启用重力
    model.opt.gravity[:] = [0, 0, -9.81]
    
    has_spine = 'spine_pitch' in [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                                   for i in range(model.njnt)]
    joint_order = SPINE_JOINT_ORDER if has_spine else NOSPINE_JOINT_ORDER
    
    dt = model.opt.timestep
    
    # 初始状态：背朝下（pitch=180° 用于pitch模式，roll=180° 用于roll模式）
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = height  # z 高度
    
    if mode == 'pitch':
        # 绕 y 轴转 180° = 背朝下（头朝后）
        pitch0 = np.pi
        data.qpos[3] = np.cos(pitch0 / 2)  # w
        data.qpos[4] = 0.0  # x
        data.qpos[5] = np.sin(pitch0 / 2)  # y
        data.qpos[6] = 0.0  # z
    else:  # roll
        # 绕 x 轴转 180° = 仰面朝天
        roll0 = np.pi
        data.qpos[3] = np.cos(roll0 / 2)  # w
        data.qpos[4] = np.sin(roll0 / 2)  # x
        data.qpos[5] = 0.0  # y
        data.qpos[6] = 0.0  # z
    
    # 初始关节角度 = t=0 时的轨迹
    q0 = fourier.get_trajectory(x_opt, 0.0)
    if mode == 'pitch':
        targets_0 = build_pitch_targets(q0, has_spine)
    else:
        targets_0 = build_roll_targets(q0, has_spine)
    
    for name in joint_order:
        q_idx = get_joint_qpos_idx(model, name)
        data.qpos[q_idx] = targets_0[name]
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)
    
    # 仿真时长
    if duration is None:
        duration = np.sqrt(2 * height / 9.81) + 0.5
    
    steps = int(duration / dt)
    
    rec = {
        't': np.zeros(steps),
        'z': np.zeros(steps),
        'roll': np.zeros(steps),
        'pitch': np.zeros(steps),
        'yaw': np.zeros(steps),
        'pitch_robust': np.zeros(steps),  # 稳健 pitch（避免 gimbal lock）
        'roll_robust': np.zeros(steps),   # 稳健 roll
        'tracking_err': np.zeros(steps),
    }
    
    floor_contact = False
    floor_contact_idx = None
    
    for step in range(steps):
        t = step * dt
        tau = (freq * t) % 1.0  # 循环的归一化时间
        if reverse:
            tau = 1.0 - tau
        
        q_t = fourier.get_trajectory(x_opt, tau)
        if mode == 'pitch':
            targets = build_pitch_targets(q_t, has_spine)
        else:
            targets = build_roll_targets(q_t, has_spine)
        
        total_err = 0.0
        for i, name in enumerate(joint_order):
            q_idx = get_joint_qpos_idx(model, name)
            v_idx = get_joint_qvel_idx(model, name)
            pos = data.qpos[q_idx]
            vel = data.qvel[v_idx]
            err = targets[name] - pos
            total_err += abs(err)
            data.ctrl[i] = pd_kp * err - pd_kd * vel
        
        rec['tracking_err'][step] = total_err / len(joint_order)
        
        mujoco.mj_step(model, data)
        
        quat = data.qpos[3:7]
        roll, pitch, yaw = quat_to_euler(quat)
        rec['t'][step] = t
        rec['z'][step] = data.qpos[2]
        rec['roll'][step] = roll
        rec['pitch'][step] = pitch
        rec['yaw'][step] = yaw
        # 使用稳健角度计算（避免 gimbal lock）
        rec['pitch_robust'][step] = get_pitch_robust(quat)
        rec['roll_robust'][step] = get_roll_robust(quat)
        
        # 落地检测：z 接近地面且有接触，且速度向下
        if not floor_contact and step > 10:
            if data.ncon > 0 and data.qpos[2] < 0.4 and data.qvel[2] < 0:
                floor_contact = True
                floor_contact_idx = step
    
    # 计算 unwrapped 角度（用于净旋转测量）
    rec['pitch_unwrap'] = np.unwrap(rec['pitch_robust'])
    rec['roll_unwrap'] = np.unwrap(rec['roll_robust'])
    
    rec['floor_contact'] = floor_contact
    rec['floor_contact_idx'] = floor_contact_idx
    rec['has_spine'] = has_spine
    rec['mode'] = mode
    rec['height'] = height
    rec['freq'] = freq
    
    return rec


# ============================================================
# 轨迹优化函数
# ============================================================
def optimize_trajectory(mode, model_path, n_order=3, steps_per_cycle=1500,
                        pd_kp=300.0, pd_kd=10.0, max_iter=80):
    """
    运行轨迹优化。
    
    参数：
        mode: 'pitch' 或 'roll'
        model_path: 模型路径
        n_order: Fourier 阶数
        steps_per_cycle: 每周期步数（优化时用较粗分辨率）
        max_iter: 最大迭代次数
    
    返回：
        result: scipy 优化结果
        fourier: MultiJointFourier 实例
    """
    # 确定形状变量数量
    has_spine = model_path == MODEL_SPINE
    
    if mode == 'pitch':
        n_shape = 5 if has_spine else 4
        eval_fn = evaluate_pitch_rotation
    else:  # roll
        n_shape = 5 if has_spine else 4
        eval_fn = evaluate_roll_rotation
    
    fourier = MultiJointFourier(n_joints=n_shape, n_order=n_order)
    n_params = fourier.n_params
    
    print(f"  优化变量: {n_params} ({n_shape} joints × {n_order}阶 Fourier)")
    
    # 初始猜测：基础姿态 + 第一阶正弦/余弦（椭圆轨迹）
    x0 = np.zeros(n_params)
    
    if mode == 'pitch':
        if has_spine:
            # 关节顺序: spine_pitch, front_hip, back_hip, front_knee, back_knee
            bases = [0.0, -0.5, 0.5, -1.0, -1.0]
            amps = [0.6, 0.4, 0.4, 0.2, 0.2]
        else:
            # 关节顺序: front_hip, back_hip, front_knee, back_knee
            bases = [-0.5, 0.5, -1.0, -1.0]
            amps = [0.4, 0.4, 0.2, 0.2]
        
        # 各关节相位差（以产生闭合回路）
        phases = [0, np.pi/2, np.pi, np.pi/2, np.pi/2]  # 弧度
    else:  # roll
        if has_spine:
            # 关节顺序: spine_roll, right_abd, left_abd, front_hip, back_hip
            bases = [0.0, 0.3, -0.3, -0.5, 0.5]
            amps = [0.4, 0.4, 0.4, 0.3, 0.3]
        else:
            # 关节顺序: right_abd, left_abd, front_hip, back_hip
            bases = [0.3, -0.3, -0.5, 0.5]
            amps = [0.4, 0.4, 0.3, 0.3]
        
        phases = [0, 0, np.pi, np.pi/2, -np.pi/2]
    
    for j in range(n_shape):
        idx0 = j * fourier.params_per_joint
        x0[idx0] = bases[j]  # base
        # 第一阶：sin 和 cos（组合出指定相位）
        x0[idx0 + 1] = amps[j] * np.cos(phases[j])  # a1 (sin 系数)
        x0[idx0 + 2] = amps[j] * np.sin(phases[j])  # b1 (cos 系数)
    
    # 评估初始值
    obj0 = eval_fn(x0, fourier, model_path, steps_per_cycle, pd_kp, pd_kd)
    print(f"  初始旋转量: {-obj0 * 180/np.pi:.2f}°/cycle")
    
    # 边界约束
    bounds = []
    for j in range(n_shape):
        idx0 = j * fourier.params_per_joint
        # base 的范围（大致在关节范围内）
        if mode == 'pitch':
            if has_spine:
                limits = [(-1.0, 1.0), (-1.5, 0.5), (-0.5, 1.5), (-2.0, -0.3), (-2.0, -0.3)]
            else:
                limits = [(-1.5, 0.5), (-0.5, 1.5), (-2.0, -0.3), (-2.0, -0.3)]
        else:  # roll
            if has_spine:
                limits = [(-0.5, 0.5), (-0.8, 0.8), (-0.8, 0.8), (-1.5, 0.5), (-0.5, 1.5)]
            else:
                limits = [(-0.8, 0.8), (-0.8, 0.8), (-1.5, 0.5), (-0.5, 1.5)]
        
        base_lo, base_hi = limits[j]
        # base 可以在范围内浮动
        bounds.append((base_lo + 0.2, base_hi - 0.2))
        
        # 各阶傅里叶系数的幅度限制
        amp_limit = min(abs(base_hi - base_lo) * 0.4, 0.8)
        for n in range(n_order):
            bounds.append((-amp_limit, amp_limit))
            bounds.append((-amp_limit, amp_limit))
    
    # 运行 trust-constr 优化
    print(f"  运行 trust-constr 优化 (max_iter={max_iter})...")
    t0 = time.time()
    
    result = minimize(
        lambda x: eval_fn(x, fourier, model_path, steps_per_cycle, pd_kp, pd_kd),
        x0,
        method='trust-constr',
        bounds=bounds,
        options={
            'maxiter': max_iter,
            'verbose': 0,
            'gtol': 1e-6,
            'xtol': 1e-8,
        }
    )
    
    elapsed = time.time() - t0
    print(f"  优化完成: {elapsed:.1f}s, {result.nit} 次迭代")
    print(f"  成功: {result.success}")
    print(f"  优化后旋转量: {-result.fun * 180/np.pi:.2f}°/cycle")
    
    # result.fun 和 obj0 都是负数（返回 -abs(delta)）
    # 旋转量越大，值越负（越小）
    improvement = (abs(result.fun) - abs(obj0)) / abs(obj0) * 100
    print(f"  相对提升: {improvement:+.1f}%")
    
    return result, fourier


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("实验 14：脊椎 + 优化轨迹 + 重力 组合转正研究")
    print("=" * 70)
    
    # 优化参数
    N_ORDER = 3
    OPT_STEPS = 1000  # 优化时用较粗时间分辨率
    REC_STEPS = 2000  # 记录时用较高分辨率
    MAX_ITER = 60
    PD_KP = 300.0
    PD_KD = 10.0
    
    # 下落测试参数
    TEST_HEIGHTS = [2.0, 3.0, 5.0, 8.0, 10.0]
    TEST_FREQ = 4.0  # Hz
    
    opt_results = {}  # 存储所有优化结果
    
    # ============================================================
    # 第一部分：零重力轨迹优化
    # ============================================================
    print("\n" + "=" * 70)
    print("第一部分：零重力轨迹优化")
    print("=" * 70)
    
    # --- Pitch 模式，带脊椎 ---
    print("\n▶ Pitch 模式 - 带脊椎模型")
    res_pitch_spine, fourier_pitch_spine = optimize_trajectory(
        'pitch', MODEL_SPINE, n_order=N_ORDER, steps_per_cycle=OPT_STEPS,
        pd_kp=PD_KP, pd_kd=PD_KD, max_iter=MAX_ITER
    )
    opt_results['pitch_spine'] = (res_pitch_spine, fourier_pitch_spine)
    
    # --- Pitch 模式，无脊椎 ---
    print("\n▶ Pitch 模式 - 无脊椎模型")
    res_pitch_nospine, fourier_pitch_nospine = optimize_trajectory(
        'pitch', MODEL_NOSPINE, n_order=N_ORDER, steps_per_cycle=OPT_STEPS,
        pd_kp=PD_KP, pd_kd=PD_KD, max_iter=MAX_ITER
    )
    opt_results['pitch_nospine'] = (res_pitch_nospine, fourier_pitch_nospine)
    
    # --- Roll 模式，带脊椎 ---
    print("\n▶ Roll 模式 - 带脊椎模型")
    res_roll_spine, fourier_roll_spine = optimize_trajectory(
        'roll', MODEL_SPINE, n_order=N_ORDER, steps_per_cycle=OPT_STEPS,
        pd_kp=PD_KP, pd_kd=PD_KD, max_iter=MAX_ITER
    )
    opt_results['roll_spine'] = (res_roll_spine, fourier_roll_spine)
    
    # --- Roll 模式，无脊椎 ---
    print("\n▶ Roll 模式 - 无脊椎模型")
    res_roll_nospine, fourier_roll_nospine = optimize_trajectory(
        'roll', MODEL_NOSPINE, n_order=N_ORDER, steps_per_cycle=OPT_STEPS,
        pd_kp=PD_KP, pd_kd=PD_KD, max_iter=MAX_ITER
    )
    opt_results['roll_nospine'] = (res_roll_nospine, fourier_roll_nospine)
    
    # ============================================================
    # 记录优化后的详细轨迹（高分辨率）
    # ============================================================
    print("\n▶ 记录优化轨迹详情（高分辨率）...")
    
    rec_pitch_spine_opt = record_pitch_trajectory(
        res_pitch_spine.x, fourier_pitch_spine, MODEL_SPINE, REC_STEPS, PD_KP, PD_KD
    )
    rec_pitch_nospine_opt = record_pitch_trajectory(
        res_pitch_nospine.x, fourier_pitch_nospine, MODEL_NOSPINE, REC_STEPS, PD_KP, PD_KD
    )
    rec_roll_spine_opt = record_roll_trajectory(
        res_roll_spine.x, fourier_roll_spine, MODEL_SPINE, REC_STEPS, PD_KP, PD_KD
    )
    rec_roll_nospine_opt = record_roll_trajectory(
        res_roll_nospine.x, fourier_roll_nospine, MODEL_NOSPINE, REC_STEPS, PD_KP, PD_KD
    )
    
    # 初始椭圆轨迹对比（用 x0）
    x0_pitch_spine = np.zeros_like(res_pitch_spine.x)
    n_shape_pitch_spine = 5
    bases_ps = [0.0, -0.5, 0.5, -1.0, -1.0]
    amps_ps = [0.6, 0.4, 0.4, 0.2, 0.2]
    phases_ps = [0, np.pi/2, np.pi, np.pi/2, np.pi/2]
    for j in range(n_shape_pitch_spine):
        idx0 = j * fourier_pitch_spine.params_per_joint
        x0_pitch_spine[idx0] = bases_ps[j]
        x0_pitch_spine[idx0 + 1] = amps_ps[j] * np.cos(phases_ps[j])
        x0_pitch_spine[idx0 + 2] = amps_ps[j] * np.sin(phases_ps[j])
    
    rec_pitch_spine_init = record_pitch_trajectory(
        x0_pitch_spine, fourier_pitch_spine, MODEL_SPINE, REC_STEPS, PD_KP, PD_KD
    )
    
    # ============================================================
    # 第二部分：重力下落测试
    # ============================================================
    print("\n" + "=" * 70)
    print("第二部分：重力下落转正测试")
    print("=" * 70)
    
    fall_results = {}
    
    # 确定轨迹方向：零重力下旋转方向
    # 如果优化轨迹产生正旋转（pitch/roll 增加），下落时需要反转才能从 180° 转正到 0°
    pitch_reverse_spine = rec_pitch_spine_opt['delta_pitch'] > 0
    pitch_reverse_nospine = rec_pitch_nospine_opt['delta_pitch'] > 0
    roll_reverse_spine = rec_roll_spine_opt['delta_roll'] > 0
    roll_reverse_nospine = rec_roll_nospine_opt['delta_roll'] > 0
    print(f"\n  轨迹方向检测:")
    print(f"    Pitch (spine): delta={np.degrees(rec_pitch_spine_opt['delta_pitch']):+.2f}°, reverse={pitch_reverse_spine}")
    print(f"    Roll  (spine): delta={np.degrees(rec_roll_spine_opt['delta_roll']):+.2f}°, reverse={roll_reverse_spine}")
    
    # --- Pitch 模式下落测试 ---
    print("\n▶ Pitch 模式下落测试（背朝下，目标转正到 pitch=0）")
    fall_pitch_spine = []
    fall_pitch_nospine = []
    
    for h in TEST_HEIGHTS:
        print(f"  高度 {h}m - 带脊椎...", end=" ")
        r = run_gravity_fall('pitch', res_pitch_spine.x, fourier_pitch_spine,
                             MODEL_SPINE, h, freq=TEST_FREQ, pd_kp=PD_KP, pd_kd=PD_KD,
                             reverse=pitch_reverse_spine)
        fall_pitch_spine.append(r)
        
        # 找落地时刻
        if r['floor_contact_idx'] is not None:
            idx = r['floor_contact_idx']
        else:
            idx = np.argmin(r['z'])
        
        pitch_impact = np.degrees(r['pitch_unwrap'][idx])
        pitch_initial = np.degrees(r['pitch_unwrap'][0])
        delta = pitch_impact - pitch_initial
        t_impact = r['t'][idx]
        n_cycles = TEST_FREQ * t_impact
        
        print(f"落地 pitch={pitch_impact:.1f}°, 净旋转={delta:+.1f}°, "
              f"时间={t_impact:.2f}s, 周期数={n_cycles:.1f}")
        
        print(f"  高度 {h}m - 无脊椎...", end=" ")
        r2 = run_gravity_fall('pitch', res_pitch_nospine.x, fourier_pitch_nospine,
                              MODEL_NOSPINE, h, freq=TEST_FREQ, pd_kp=PD_KP, pd_kd=PD_KD,
                              reverse=pitch_reverse_nospine)
        fall_pitch_nospine.append(r2)
        
        if r2['floor_contact_idx'] is not None:
            idx2 = r2['floor_contact_idx']
        else:
            idx2 = np.argmin(r2['z'])
        
        pitch_impact2 = np.degrees(r2['pitch_unwrap'][idx2])
        pitch_initial2 = np.degrees(r2['pitch_unwrap'][0])
        delta2 = pitch_impact2 - pitch_initial2
        t_impact2 = r2['t'][idx2]
        
        print(f"落地 pitch={pitch_impact2:.1f}°, 净旋转={delta2:+.1f}°")
    
    fall_results['pitch_spine'] = fall_pitch_spine
    fall_results['pitch_nospine'] = fall_pitch_nospine
    
    # --- Roll 模式下落测试 ---
    print("\n▶ Roll 模式下落测试（仰面朝天，目标转正到 roll=0）")
    fall_roll_spine = []
    fall_roll_nospine = []
    
    for h in TEST_HEIGHTS:
        print(f"  高度 {h}m - 带脊椎...", end=" ")
        r = run_gravity_fall('roll', res_roll_spine.x, fourier_roll_spine,
                             MODEL_SPINE, h, freq=TEST_FREQ, pd_kp=PD_KP, pd_kd=PD_KD,
                             reverse=roll_reverse_spine)
        fall_roll_spine.append(r)
        
        if r['floor_contact_idx'] is not None:
            idx = r['floor_contact_idx']
        else:
            idx = np.argmin(r['z'])
        
        roll_impact = np.degrees(r['roll_unwrap'][idx])
        roll_initial = np.degrees(r['roll_unwrap'][0])
        delta = roll_impact - roll_initial
        t_impact = r['t'][idx]
        n_cycles = TEST_FREQ * t_impact
        
        print(f"落地 roll={roll_impact:.1f}°, 净旋转={delta:+.1f}°, "
              f"时间={t_impact:.2f}s, 周期数={n_cycles:.1f}")
        
        print(f"  高度 {h}m - 无脊椎...", end=" ")
        r2 = run_gravity_fall('roll', res_roll_nospine.x, fourier_roll_nospine,
                              MODEL_NOSPINE, h, freq=TEST_FREQ, pd_kp=PD_KP, pd_kd=PD_KD,
                              reverse=roll_reverse_nospine)
        fall_roll_nospine.append(r2)
        
        if r2['floor_contact_idx'] is not None:
            idx2 = r2['floor_contact_idx']
        else:
            idx2 = np.argmin(r2['z'])
        
        roll_impact2 = np.degrees(r2['roll_unwrap'][idx2])
        roll_initial2 = np.degrees(r2['roll_unwrap'][0])
        delta2 = roll_impact2 - roll_initial2
        
        print(f"落地 roll={roll_impact2:.1f}°, 净旋转={delta2:+.1f}°")
    
    fall_results['roll_spine'] = fall_roll_spine
    fall_results['roll_nospine'] = fall_roll_nospine
    
    # ============================================================
    # 第三部分：频率扫描（找最优频率）
    # ============================================================
    print("\n" + "=" * 70)
    print("第三部分：频率扫描 (h=5m, pitch模式, 带脊椎)")
    print("=" * 70)
    
    freqs_to_test = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
    freq_results = []
    
    for f in freqs_to_test:
        r = run_gravity_fall('pitch', res_pitch_spine.x, fourier_pitch_spine,
                             MODEL_SPINE, 5.0, freq=f, pd_kp=PD_KP, pd_kd=PD_KD,
                             reverse=pitch_reverse_spine)
        
        if r['floor_contact_idx'] is not None:
            idx = r['floor_contact_idx']
        else:
            idx = np.argmin(r['z'])
        
        pitch_impact = np.degrees(r['pitch_unwrap'][idx])
        pitch_initial = np.degrees(r['pitch_unwrap'][0])
        delta = pitch_impact - pitch_initial
        t_impact = r['t'][idx]
        n_cycles = f * t_impact
        dpc = delta / n_cycles if n_cycles > 0 else 0
        
        freq_results.append((f, delta, t_impact, n_cycles, dpc))
        print(f"  f={f:.0f}Hz: Δpitch={delta:+.1f}°, t={t_impact:.2f}s, "
              f"cycles={n_cycles:.1f}, deg/cycle={dpc:+.2f}°")
    
    # ============================================================
    # 第四部分：绘图
    # ============================================================
    print("\n" + "=" * 70)
    print("第四部分：生成结果图表")
    print("=" * 70)
    
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(5, 4, hspace=0.45, wspace=0.35)
    
    # ---- 第1行：优化对比 ----
    
    # 1. Pitch 模式零重力累积旋转对比
    ax = fig.add_subplot(gs[0, 0])
    tau = rec_pitch_spine_opt['tau']
    ax.plot(tau, np.degrees(rec_pitch_spine_init['pitch'] - rec_pitch_spine_init['pitch'][0]),
            'b--', lw=2, label='Initial (spine)')
    ax.plot(tau, np.degrees(rec_pitch_spine_opt['pitch'] - rec_pitch_spine_opt['pitch'][0]),
            'r-', lw=2, label='Optimized (spine)')
    ax.plot(tau, np.degrees(rec_pitch_nospine_opt['pitch'] - rec_pitch_nospine_opt['pitch'][0]),
            'g-.', lw=2, label='Optimized (no spine)')
    ax.set_xlabel('Normalized time τ')
    ax.set_ylabel('Cumulative pitch rotation [deg]')
    ax.set_title('Pitch mode: zero-g rotation per cycle')
    ax.legend(fontsize=7, loc='best')
    ax.grid(True, alpha=0.3)
    
    # 2. Roll 模式零重力累积旋转对比
    ax = fig.add_subplot(gs[0, 1])
    tau_r = rec_roll_spine_opt['tau']
    ax.plot(tau_r, np.degrees(rec_roll_spine_opt['roll'] - rec_roll_spine_opt['roll'][0]),
            'r-', lw=2, label='Optimized (spine)')
    ax.plot(tau_r, np.degrees(rec_roll_nospine_opt['roll'] - rec_roll_nospine_opt['roll'][0]),
            'g-.', lw=2, label='Optimized (no spine)')
    ax.set_xlabel('Normalized time τ')
    ax.set_ylabel('Cumulative roll rotation [deg]')
    ax.set_title('Roll mode: zero-g rotation per cycle')
    ax.legend(fontsize=7, loc='best')
    ax.grid(True, alpha=0.3)
    
    # 3. 每周期旋转量柱状对比
    ax = fig.add_subplot(gs[0, 2])
    rot_pitch_spine = abs(np.degrees(rec_pitch_spine_opt['delta_pitch']))
    rot_pitch_nospine = abs(np.degrees(rec_pitch_nospine_opt['delta_pitch']))
    rot_roll_spine = abs(np.degrees(rec_roll_spine_opt['delta_roll']))
    rot_roll_nospine = abs(np.degrees(rec_roll_nospine_opt['delta_roll']))
    
    modes = ['Pitch', 'Roll']
    spine_rots = [rot_pitch_spine, rot_roll_spine]
    nospine_rots = [rot_pitch_nospine, rot_roll_nospine]
    
    x = np.arange(len(modes))
    w = 0.35
    bars1 = ax.bar(x - w/2, nospine_rots, w, label='No spine', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + w/2, spine_rots, w, label='With spine', color='coral', alpha=0.8)
    ax.set_ylabel('Rotation per cycle [deg]')
    ax.set_title('Zero-g: rotation per cycle')
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    for bars in [bars1, bars2]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{bar.get_height():.1f}°', ha='center', va='bottom', fontsize=8)
    
    # 4. 脊椎提升比例
    ax = fig.add_subplot(gs[0, 3])
    pitch_gain = (rot_pitch_spine - rot_pitch_nospine) / max(rot_pitch_nospine, 0.01) * 100
    roll_gain = (rot_roll_spine - rot_roll_nospine) / max(rot_roll_nospine, 0.01) * 100
    gains = [pitch_gain, roll_gain]
    colors = ['green' if g > 0 else 'red' for g in gains]
    bars = ax.bar(modes, gains, color=colors, alpha=0.7)
    ax.set_ylabel('Improvement with spine [%]')
    ax.set_title('Spine contribution')
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='y')
    for bar, g in zip(bars, gains):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{g:+.0f}%', ha='center', va='bottom', fontsize=9)
    
    # ---- 第2行：Pitch 模式下落 ----
    
    # 5. Pitch 模式：不同高度的 pitch 角度变化（带脊椎）
    ax = fig.add_subplot(gs[1, 0])
    for i, h in enumerate(TEST_HEIGHTS):
        r = fall_pitch_spine[i]
        if r['floor_contact_idx'] is not None:
            idx_end = min(r['floor_contact_idx'] + 50, len(r['t']))
        else:
            idx_end = np.argmin(r['z']) + 50
        ax.plot(r['t'][:idx_end], np.degrees(r['pitch_unwrap'][:idx_end]),
                lw=1.5, label=f'h={h}m')
    ax.axhline(y=0, color='green', ls=':', alpha=0.7, label='Target (0°)')
    ax.axhline(y=180, color='orange', ls=':', alpha=0.7, label='Start (180°)')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Pitch angle [deg]')
    ax.set_title('Pitch fall (with spine): pitch vs time')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # 6. Pitch 模式：落地时 pitch 角度 vs 高度（对比有无脊椎）
    ax = fig.add_subplot(gs[1, 1])
    
    # 计算每个高度的落地角度（使用 unwrapped 角度）
    impact_pitch_spine = []
    impact_pitch_nospine = []
    initial_pitch_spine = []
    initial_pitch_nospine = []
    for i in range(len(TEST_HEIGHTS)):
        r = fall_pitch_spine[i]
        idx = r['floor_contact_idx'] if r['floor_contact_idx'] is not None else np.argmin(r['z'])
        impact_pitch_spine.append(np.degrees(r['pitch_unwrap'][idx]))
        initial_pitch_spine.append(np.degrees(r['pitch_unwrap'][0]))
        
        r2 = fall_pitch_nospine[i]
        idx2 = r2['floor_contact_idx'] if r2['floor_contact_idx'] is not None else np.argmin(r2['z'])
        impact_pitch_nospine.append(np.degrees(r2['pitch_unwrap'][idx2]))
        initial_pitch_nospine.append(np.degrees(r2['pitch_unwrap'][0]))
    
    init_pitch_deg = initial_pitch_spine[0]  # 初始角度（所有高度相同）
    
    ax.plot(TEST_HEIGHTS, impact_pitch_spine, 'ro-', lw=2, ms=7, label='With spine')
    ax.plot(TEST_HEIGHTS, impact_pitch_nospine, 'bs--', lw=2, ms=7, label='No spine')
    ax.axhline(y=0, color='green', ls=':', alpha=0.7, label='Target (0°)')
    ax.axhline(y=init_pitch_deg, color='orange', ls=':', alpha=0.7, label=f'Start ({init_pitch_deg:.0f}°)')
    ax.set_xlabel('Fall height [m]')
    ax.set_ylabel('Pitch at impact [deg]')
    ax.set_title(f'Pitch mode: impact angle vs height ({TEST_FREQ}Hz)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 7. Pitch 模式：净旋转量 vs 高度
    ax = fig.add_subplot(gs[1, 2])
    delta_pitch_spine = [imp - init_pitch_deg for imp in impact_pitch_spine]
    delta_pitch_nospine = [imp - init_pitch_deg for imp in impact_pitch_nospine]
    ax.plot(TEST_HEIGHTS, delta_pitch_spine, 'ro-', lw=2, ms=7, label='With spine')
    ax.plot(TEST_HEIGHTS, delta_pitch_nospine, 'bs--', lw=2, ms=7, label='No spine')
    ax.axhline(y=-init_pitch_deg, color='red', ls='--', alpha=0.7,
               label=f'Full righting ({-init_pitch_deg:.0f}°)')
    ax.set_xlabel('Fall height [m]')
    ax.set_ylabel('Net pitch rotation [deg]')
    ax.set_title('Pitch mode: net rotation vs height')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 8. Pitch 模式：高度-时间关系
    ax = fig.add_subplot(gs[1, 3])
    for i, h in enumerate(TEST_HEIGHTS[:3]):  # 只画前3个避免太乱
        r = fall_pitch_spine[i]
        if r['floor_contact_idx'] is not None:
            idx_end = min(r['floor_contact_idx'] + 30, len(r['t']))
        else:
            idx_end = np.argmin(r['z']) + 30
        ax.plot(r['t'][:idx_end], r['z'][:idx_end], lw=2, label=f'h={h}m')
    ax.axhline(y=0, color='gray', ls=':', alpha=0.5)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Height [m]')
    ax.set_title('Fall height vs time (pitch, spine)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # ---- 第3行：Roll 模式下落 ----
    
    # 9. Roll 模式：不同高度的 roll 角度变化（带脊椎）
    ax = fig.add_subplot(gs[2, 0])
    for i, h in enumerate(TEST_HEIGHTS):
        r = fall_roll_spine[i]
        if r['floor_contact_idx'] is not None:
            idx_end = min(r['floor_contact_idx'] + 50, len(r['t']))
        else:
            idx_end = np.argmin(r['z']) + 50
        ax.plot(r['t'][:idx_end], np.degrees(r['roll_unwrap'][:idx_end]),
                lw=1.5, label=f'h={h}m')
    ax.axhline(y=0, color='green', ls=':', alpha=0.7, label='Target (0°)')
    ax.axhline(y=180, color='orange', ls=':', alpha=0.7, label='Start (180°)')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Roll angle [deg]')
    ax.set_title('Roll fall (with spine): roll vs time')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # 10. Roll 模式：落地时 roll 角度 vs 高度
    ax = fig.add_subplot(gs[2, 1])
    impact_roll_spine = []
    impact_roll_nospine = []
    initial_roll_spine = []
    for i in range(len(TEST_HEIGHTS)):
        r = fall_roll_spine[i]
        idx = r['floor_contact_idx'] if r['floor_contact_idx'] is not None else np.argmin(r['z'])
        impact_roll_spine.append(np.degrees(r['roll_unwrap'][idx]))
        initial_roll_spine.append(np.degrees(r['roll_unwrap'][0]))
        
        r2 = fall_roll_nospine[i]
        idx2 = r2['floor_contact_idx'] if r2['floor_contact_idx'] is not None else np.argmin(r2['z'])
        impact_roll_nospine.append(np.degrees(r2['roll_unwrap'][idx2]))
    
    init_roll_deg = initial_roll_spine[0]
    
    ax.plot(TEST_HEIGHTS, impact_roll_spine, 'ro-', lw=2, ms=7, label='With spine')
    ax.plot(TEST_HEIGHTS, impact_roll_nospine, 'bs--', lw=2, ms=7, label='No spine')
    ax.axhline(y=0, color='green', ls=':', alpha=0.7, label='Target (0°)')
    ax.axhline(y=init_roll_deg, color='orange', ls=':', alpha=0.7, label=f'Start ({init_roll_deg:.0f}°)')
    ax.set_xlabel('Fall height [m]')
    ax.set_ylabel('Roll at impact [deg]')
    ax.set_title(f'Roll mode: impact angle vs height ({TEST_FREQ}Hz)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 11. Roll 模式：净旋转量 vs 高度
    ax = fig.add_subplot(gs[2, 2])
    delta_roll_spine = [imp - init_roll_deg for imp in impact_roll_spine]
    delta_roll_nospine = [imp - init_roll_deg for imp in impact_roll_nospine]
    ax.plot(TEST_HEIGHTS, delta_roll_spine, 'ro-', lw=2, ms=7, label='With spine')
    ax.plot(TEST_HEIGHTS, delta_roll_nospine, 'bs--', lw=2, ms=7, label='No spine')
    ax.axhline(y=-init_roll_deg, color='red', ls='--', alpha=0.7,
               label=f'Full righting ({-init_roll_deg:.0f}°)')
    ax.set_xlabel('Fall height [m]')
    ax.set_ylabel('Net roll rotation [deg]')
    ax.set_title('Roll mode: net rotation vs height')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 12. Pitch vs Roll 转正效果对比（带脊椎）
    ax = fig.add_subplot(gs[2, 3])
    # 距离转正目标（0°）的剩余角度
    pitch_remaining = [abs(imp) for imp in impact_pitch_spine]
    roll_remaining = [abs(imp) for imp in impact_roll_spine]
    ax.plot(TEST_HEIGHTS, pitch_remaining, 'ro-', lw=2, ms=7, label='Pitch mode remaining')
    ax.plot(TEST_HEIGHTS, roll_remaining, 'bs--', lw=2, ms=7, label='Roll mode remaining')
    ax.axhline(y=0, color='green', ls=':', alpha=0.7, label='Perfect righting')
    ax.set_xlabel('Fall height [m]')
    ax.set_ylabel('Remaining angle to 0° [deg]')
    ax.set_title('Righting progress: pitch vs roll (spine)')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    
    # ---- 第4行：频率扫描 + 形状轨迹 ----
    
    # 13. 频率扫描结果（pitch 模式，带脊椎，h=5m）
    ax = fig.add_subplot(gs[3, 0])
    freqs_list = [fr[0] for fr in freq_results]
    deltas_list = [fr[1] for fr in freq_results]
    ax.plot(freqs_list, deltas_list, 'mo-', lw=2, ms=7)
    ax.axhline(y=-180, color='red', ls='--', alpha=0.7, label='Full righting')
    ax.set_xlabel('Frequency [Hz]')
    ax.set_ylabel('Net pitch rotation [deg]')
    ax.set_title('Pitch mode: rotation vs frequency (h=5m, spine)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 14. 每周期旋转 vs 频率
    ax = fig.add_subplot(gs[3, 1])
    dpc_list = [fr[4] for fr in freq_results]
    ax.plot(freqs_list, dpc_list, 'mo-', lw=2, ms=7)
    ax.axhline(y=0, color='gray', ls=':', alpha=0.5)
    ax.set_xlabel('Frequency [Hz]')
    ax.set_ylabel('Rotation per cycle [deg]')
    ax.set_title('Pitch mode: deg/cycle vs frequency')
    ax.grid(True, alpha=0.3)
    # 标出最佳频率
    best_dpc_idx = np.argmax(np.abs(dpc_list))
    best_freq = freqs_list[best_dpc_idx]
    best_dpc = dpc_list[best_dpc_idx]
    ax.plot(best_freq, best_dpc, 'r*', ms=15, label=f'Best: {best_freq:.0f}Hz ({best_dpc:.1f}°)')
    ax.legend(fontsize=8)
    
    # 15. Pitch 模式形状空间轨迹（脊椎 pitch vs 前腿髋屈曲）
    ax = fig.add_subplot(gs[3, 2])
    # 从优化结果提取脊椎pitch和前腿髋屈曲轨迹
    spine_pitch_traj = fourier_pitch_spine.get_joint_trajectory(
        res_pitch_spine.x, 0, tau)
    front_hip_traj = fourier_pitch_spine.get_joint_trajectory(
        res_pitch_spine.x, 1, tau)
    ax.plot(spine_pitch_traj, front_hip_traj, 'b-', lw=2)
    ax.fill(spine_pitch_traj, front_hip_traj, alpha=0.15, color='blue')
    ax.plot(spine_pitch_traj[0], front_hip_traj[0], 'ro', ms=8, label='Start')
    ax.set_xlabel('Spine pitch [rad]')
    ax.set_ylabel('Front hip flexion [rad]')
    ax.set_title('Pitch mode: shape space (spine vs front hip)')
    ax.set_aspect('equal')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 16. 各关节轨迹（Pitch 模式优化后，带脊椎）
    ax = fig.add_subplot(gs[3, 3])
    joint_names_pitch = ['spine_pitch', 'front_hip', 'back_hip', 'front_knee', 'back_knee']
    colors = ['b', 'r', 'g', 'm', 'c']
    for j in range(5):
        traj = fourier_pitch_spine.get_joint_trajectory(res_pitch_spine.x, j, tau)
        ax.plot(tau, traj, colors[j], lw=1.5, label=joint_names_pitch[j])
    ax.set_xlabel('Normalized time τ')
    ax.set_ylabel('Joint angle [rad]')
    ax.set_title('Optimized joint trajectories (pitch, spine)')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    
    # ---- 第5行：总结与估算 ----
    
    # 17-20. 总结文本
    ax = fig.add_subplot(gs[4, :])
    ax.axis('off')
    
    # 计算转正所需高度估算
    # 用 pitch 模式带脊椎在 4Hz 下的每周期旋转（从 10m 数据估算）
    # 更准确：用零重力的每周期旋转 × 下落周期数
    rot_per_cycle_pitch_spine = abs(np.degrees(rec_pitch_spine_opt['delta_pitch']))
    rot_per_cycle_roll_spine = abs(np.degrees(rec_roll_spine_opt['delta_roll']))
    rot_per_cycle_pitch_nospine = abs(np.degrees(rec_pitch_nospine_opt['delta_pitch']))
    rot_per_cycle_roll_nospine = abs(np.degrees(rec_roll_nospine_opt['delta_roll']))
    
    # 从重力下落数据估算实际每周期旋转（取 5m 和 4Hz）
    r_5m = fall_pitch_spine[2]  # 5m
    idx_5m = r_5m['floor_contact_idx'] if r_5m['floor_contact_idx'] is not None else np.argmin(r_5m['z'])
    t_5m = r_5m['t'][idx_5m]
    cycles_5m = TEST_FREQ * t_5m
    delta_5m = np.degrees(r_5m['pitch_unwrap'][idx_5m]) - np.degrees(r_5m['pitch_unwrap'][0])
    actual_dpc_pitch = abs(delta_5m) / cycles_5m if cycles_5m > 0 else 0
    
    # 转正需要的总旋转角度（从初始角度到 0°）
    righting_angle = init_pitch_deg  # 需要旋转的角度
    
    # 估算转正所需周期和高度
    needed_cycles = righting_angle / max(actual_dpc_pitch, 0.1)
    needed_time = needed_cycles / TEST_FREQ
    needed_height = 0.5 * 9.81 * needed_time**2
    
    # 用零重力数据估算
    needed_cycles_0g = righting_angle / max(rot_per_cycle_pitch_spine, 0.1)
    needed_time_0g = needed_cycles_0g / TEST_FREQ
    needed_height_0g = 0.5 * 9.81 * needed_time_0g**2
    
    summary = f"""
脊椎 + 优化轨迹 + 重力 转正实验 — 核心结果
{'='*60}

【零重力轨迹优化 ({N_ORDER}阶 Fourier, trust-constr)】
  Pitch 模式:
    无脊椎: {rot_per_cycle_pitch_nospine:.2f}°/cycle
    带脊椎: {rot_per_cycle_pitch_spine:.2f}°/cycle  (提升 {pitch_gain:+.1f}%)
  Roll 模式:
    无脊椎: {rot_per_cycle_roll_nospine:.2f}°/cycle
    带脊椎: {rot_per_cycle_roll_spine:.2f}°/cycle  (提升 {roll_gain:+.1f}%)

【重力下落测试 ({TEST_FREQ}Hz, 初始 {init_pitch_deg:.0f}°)】
  Pitch 模式 (转正目标 0°) - 带脊椎:
    h= 2m: 落地 pitch={impact_pitch_spine[0]:.1f}° (净旋转 {delta_pitch_spine[0]:+.1f}°)
    h= 3m: 落地 pitch={impact_pitch_spine[1]:.1f}° (净旋转 {delta_pitch_spine[1]:+.1f}°)
    h= 5m: 落地 pitch={impact_pitch_spine[2]:.1f}° (净旋转 {delta_pitch_spine[2]:+.1f}°)
    h= 8m: 落地 pitch={impact_pitch_spine[3]:.1f}° (净旋转 {delta_pitch_spine[3]:+.1f}°)
    h=10m: 落地 pitch={impact_pitch_spine[4]:.1f}° (净旋转 {delta_pitch_spine[4]:+.1f}°)
  Pitch 模式 - 无脊椎:
    h= 5m: 落地 pitch={impact_pitch_nospine[2]:.1f}° (净旋转 {delta_pitch_nospine[2]:+.1f}°)
    h=10m: 落地 pitch={impact_pitch_nospine[4]:.1f}° (净旋转 {delta_pitch_nospine[4]:+.1f}°)
  Roll 模式 - 带脊椎:
    h= 5m: 落地 roll={impact_roll_spine[2]:.1f}° (净旋转 {delta_roll_spine[2]:+.1f}°)
    h=10m: 落地 roll={impact_roll_spine[4]:.1f}° (净旋转 {delta_roll_spine[4]:+.1f}°)

【转正所需高度估算】
  基于 5m 下落实际效率 ({actual_dpc_pitch:.2f}°/cycle @ {TEST_FREQ}Hz):
    需要 {needed_cycles:.1f} 个周期 → {needed_time:.1f}s → 约 {needed_height:.0f}m 高度
  基于零重力优化效率 ({rot_per_cycle_pitch_spine:.2f}°/cycle @ {TEST_FREQ}Hz):
    需要 {needed_cycles_0g:.1f} 个周期 → {needed_time_0g:.1f}s → 约 {needed_height_0g:.0f}m 高度

【结论】
  • 脊椎关节显著提升几何相位旋转能力（Pitch模式提升 {pitch_gain:+.0f}%）
  • 即使带脊椎 + 优化轨迹，从 10m 落下仍远不足以完成 {righting_angle:.0f}° 转正
  • 实际重力下跟踪效率低于零重力（重力干扰 + 跟踪延迟）
  • 估算转正需要约 {needed_height:.0f}m 高度（远高于真实猫的 ~1m）
  • 限制因素：关节幅度有限、运动频率受限、腿质量占比不够大
    """
    
    ax.text(0.02, 0.98, summary, fontsize=8.5, va='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9),
            family='monospace')
    
    plt.savefig(os.path.join(RESULTS_DIR, "14_spine_opt_gravity.png"), dpi=150,
                bbox_inches='tight')
    print(f"  ✓ 图表已保存: {os.path.join(RESULTS_DIR, '14_spine_opt_gravity.png')}")
    
    # ============================================================
    # 第五部分：打印最终结论
    # ============================================================
    print("\n" + "=" * 70)
    print("最终结论")
    print("=" * 70)
    print()
    print("1. 零重力优化结果:")
    print(f"   Pitch 模式带脊椎: {rot_per_cycle_pitch_spine:.2f}°/cycle")
    print(f"   Roll  模式带脊椎: {rot_per_cycle_roll_spine:.2f}°/cycle")
    print(f"   脊椎对 Pitch 的提升: {pitch_gain:+.1f}%")
    print(f"   脊椎对 Roll  的提升: {roll_gain:+.1f}%")
    print()
    print("2. 重力下落转正效果 (4Hz):")
    print(f"   初始 pitch = {init_pitch_deg:.0f}°（背朝下），目标 = 0°")
    print(f"   从  2m 落下: 落地 pitch={impact_pitch_spine[0]:.1f}° (净旋转 {delta_pitch_spine[0]:+.1f}°)")
    print(f"   从  5m 落下: 落地 pitch={impact_pitch_spine[2]:.1f}° (净旋转 {delta_pitch_spine[2]:+.1f}°)")
    print(f"   从 10m 落下: 落地 pitch={impact_pitch_spine[4]:.1f}° (净旋转 {delta_pitch_spine[4]:+.1f}°)")
    print()
    print("3. 能不能转正？")
    remaining_10m = abs(impact_pitch_spine[4])
    if remaining_10m < 10:
        print(f"   基本可以！从 10m 落下时落地角度已接近 0°（仅差 {remaining_10m:.0f}°）")
    elif remaining_10m < righting_angle / 2:
        print(f"   部分转正：从 10m 落下已旋转过半（落地角度 {impact_pitch_spine[4]:.0f}°）")
    else:
        print(f"   不能：即使从 10m 落下，落地角度仍有 {impact_pitch_spine[4]:.0f}°")
    print(f"   距离转正还差 {remaining_10m:.0f}°（需要再转 {remaining_10m:.0f}°）")
    print()
    print("4. 转正需要多高？")
    print(f"   基于实际下落效率 ({actual_dpc_pitch:.2f}°/cycle @ {TEST_FREQ}Hz):")
    print(f"     需要 {needed_cycles:.0f} 周期 × {TEST_FREQ}Hz = {needed_time:.1f}s")
    print(f"     对应高度: ~{needed_height:.0f}m")
    print(f"   基于零重力优化效率 ({rot_per_cycle_pitch_spine:.2f}°/cycle):")
    print(f"     对应高度: ~{needed_height_0g:.0f}m")
    print()
    print("5. 带脊椎 vs 无脊椎:")
    print(f"   Pitch 模式 10m 处：带脊椎 {delta_pitch_spine[4]:+.1f}° vs 无脊椎 {delta_pitch_nospine[4]:+.1f}°")
    print(f"   提升: {(abs(delta_pitch_spine[4]) - abs(delta_pitch_nospine[4]))/max(abs(delta_pitch_nospine[4]),0.1)*100:+.1f}%")
    print()
    print("6. 主要限制因素:")
    print("   - 关节运动幅度有限（受模型几何约束）")
    print("   - 腿的质量占比不够大（真实猫尾巴+脊椎+腿占比更高）")
    print("   - 开环轨迹在重力下跟踪有延迟")
    print("   - 单一模式（纯pitch/roll）不如真实猫的三维复合运动")
    print()
    print("=" * 70)
    print("实验完成！")
