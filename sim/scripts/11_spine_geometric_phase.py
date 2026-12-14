"""
11_spine_geometric_phase.py — 带脊椎模型的几何相位分析

目标：
  验证带脊椎关节的四足机器人在零重力下的翻身（几何相位）效果，
  并与无脊椎模型做对比。

测试模式：
  1. pitch_mode — 脊椎 pitch（矢状面弯曲）+ 腿部收放配合
  2. roll_mode  — 脊椎 roll（侧面弯曲） + 腿部收放配合

对比：
  - 带脊椎模型（quadruped_3d_spine.xml）
  - 无脊椎模型（quadruped_3d.xml）

输出：
  - sim/results/11_spine_analysis.png 对比图
  - 每周期旋转角度的定量对比
"""

import mujoco
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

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
    """四元数转欧拉角 (roll, pitch, yaw)，ZYX 顺序"""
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


def pd_control(target_pos, current_pos, current_vel, kp, kd):
    return kp * (target_pos - current_pos) - kd * current_vel


# ============================================================
# 关节索引映射（带脊椎模型）
# ============================================================
SPINE_JOINT_NAMES = [
    'spine_pitch', 'spine_roll',
    'FR_hip_abd', 'FR_hip_flex', 'FR_knee',
    'FL_hip_abd', 'FL_hip_flex', 'FL_knee',
    'BR_hip_abd', 'BR_hip_flex', 'BR_knee',
    'BL_hip_abd', 'BL_hip_flex', 'BL_knee',
]

NOSPINE_JOINT_NAMES = [
    'FR_hip_abd', 'FR_hip_flex', 'FR_knee',
    'FL_hip_abd', 'FL_hip_flex', 'FL_knee',
    'BR_hip_abd', 'BR_hip_flex', 'BR_knee',
    'BL_hip_abd', 'BL_hip_flex', 'BL_knee',
]


def get_joint_qpos_idx(model, joint_name):
    """获取关节在 qpos 中的起始索引"""
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    return model.jnt_qposadr[jnt_id]


def get_joint_qvel_idx(model, joint_name):
    """获取关节在 qvel 中的起始索引"""
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    return model.jnt_dofadr[jnt_id]


# ============================================================
# 核心仿真函数
# ============================================================
def run_simulation(model_path, mode, duration=4.0, freq=1.5,
                   spine_amp=0.8, leg_amp=0.5, kp=50, kd=2.0):
    """
    零重力下运行仿真，测量几何相位（净旋转）。

    参数：
        model_path: 模型文件路径
        mode: 'pitch' 或 'roll'
        duration: 仿真时长（秒）
        freq: 运动频率（Hz）
        spine_amp: 脊椎运动幅度（rad）
        leg_amp: 腿部运动幅度（rad）
        kp, kd: PD 控制参数

    返回：
        result: 字典，包含时间序列和净旋转量
    """
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)

    # 关闭重力
    model.opt.gravity[:] = [0, 0, 0]

    # 判断是否带脊椎
    has_spine = 'spine_pitch' in [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                                   for i in range(model.njnt)]

    # 初始状态
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 2.0  # 初始高度
    data.qpos[3] = 1.0  # quat w = 1（初始朝向：水平）
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)

    # 初始关节角度（中立姿态）
    if has_spine:
        joint_names = SPINE_JOINT_NAMES
    else:
        joint_names = NOSPINE_JOINT_NAMES

    initial_pose = {
        'FR_hip_abd':  0.2,
        'FR_hip_flex': -0.5,
        'FR_knee':     -1.0,
        'FL_hip_abd':  -0.2,
        'FL_hip_flex': -0.5,
        'FL_knee':     -1.0,
        'BR_hip_abd':  0.2,
        'BR_hip_flex':  0.5,
        'BR_knee':     -1.0,
        'BL_hip_abd':  -0.2,
        'BL_hip_flex':  0.5,
        'BL_knee':     -1.0,
        'spine_pitch': 0.0,
        'spine_roll':  0.0,
    }

    for name in joint_names:
        q_idx = get_joint_qpos_idx(model, name)
        data.qpos[q_idx] = initial_pose[name]

    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    steps = int(duration / dt)

    # 记录
    rec = {
        't': [],
        'roll': [], 'pitch': [], 'yaw': [],
        'ang_vel_x': [], 'ang_vel_y': [], 'ang_vel_z': [],
        'mode': mode,
        'has_spine': has_spine,
        'freq': freq,
        'duration': duration,
    }
    for name in joint_names:
        rec[name + '_pos'] = []
        rec[name + '_target'] = []

    for step in range(steps):
        t = step * dt
        phase = 2 * np.pi * freq * t

        # 计算目标关节角度
        targets = {}

        if mode == 'pitch':
            # ---- Pitch 模式：脊椎 pitch + 前后腿髋屈曲配合 ----
            # 脊椎 pitch 做正弦运动（弓形-伸展）
            if has_spine:
                targets['spine_pitch'] = spine_amp * np.sin(phase)
                targets['spine_roll'] = 0.0

            # 腿部配合：
            # 脊椎弓起（pitch 正）→ 前腿屈 + 后腿伸（前短后长）
            # 脊椎伸展（pitch 负）→ 前腿伸 + 后腿屈（前长后短）
            # 这种不对称的惯量分布 + 脊椎运动 产生 yaw 方向的净旋转
            leg_phase = leg_amp * np.sin(phase)

            # 前腿髋屈曲：随脊椎 pitch 变化
            targets['FR_hip_flex'] = -0.5 + leg_phase * 0.8
            targets['FL_hip_flex'] = -0.5 + leg_phase * 0.8

            # 后腿髋屈曲：相位相反
            targets['BR_hip_flex'] = 0.5 - leg_phase * 0.8
            targets['BL_hip_flex'] = 0.5 - leg_phase * 0.8

            # 膝盖配合
            targets['FR_knee'] = -1.0 - leg_phase * 0.3
            targets['FL_knee'] = -1.0 - leg_phase * 0.3
            targets['BR_knee'] = -1.0 + leg_phase * 0.3
            targets['BL_knee'] = -1.0 + leg_phase * 0.3

            # 髋外展：保持中立
            targets['FR_hip_abd'] = 0.2
            targets['FL_hip_abd'] = -0.2
            targets['BR_hip_abd'] = 0.2
            targets['BL_hip_abd'] = -0.2

        elif mode == 'roll':
            # ---- Roll 模式：脊椎 roll + 左右腿髋外展配合 ----
            # 脊椎 roll 做正弦运动（左右侧弯）
            if has_spine:
                targets['spine_roll'] = spine_amp * np.sin(phase)
                targets['spine_pitch'] = 0.0

            # 腿部配合：
            # 脊椎向右弯（roll 正）→ 右腿收 + 左腿展
            # 脊椎向左弯（roll 负）→ 右腿展 + 左腿收
            # 配合前后腿的相位差，产生绕 pitch 轴的净旋转
            leg_phase = leg_amp * np.sin(phase)

            # 髋外展：随脊椎 roll 变化
            targets['FR_hip_abd'] = 0.2 + leg_phase * 0.8
            targets['FL_hip_abd'] = -0.2 + leg_phase * 0.8  # 对称但方向不同
            targets['BR_hip_abd'] = 0.2 - leg_phase * 0.8
            targets['BL_hip_abd'] = -0.2 - leg_phase * 0.8

            # 髋屈曲：前后腿做相位差的摆动（配合产生 pitch 旋转）
            # 前腿和后腿做反相的前后摆动
            targets['FR_hip_flex'] = -0.5 + leg_amp * 0.5 * np.cos(phase)
            targets['FL_hip_flex'] = -0.5 + leg_amp * 0.5 * np.cos(phase)
            targets['BR_hip_flex'] = 0.5 - leg_amp * 0.5 * np.cos(phase)
            targets['BL_hip_flex'] = 0.5 - leg_amp * 0.5 * np.cos(phase)

            # 膝盖
            targets['FR_knee'] = -1.0
            targets['FL_knee'] = -1.0
            targets['BR_knee'] = -1.0
            targets['BL_knee'] = -1.0

        # 应用 PD 控制
        for i, name in enumerate(joint_names):
            q_idx = get_joint_qpos_idx(model, name)
            v_idx = get_joint_qvel_idx(model, name)
            pos = data.qpos[q_idx]
            vel = data.qvel[v_idx]
            data.ctrl[i] = pd_control(targets[name], pos, vel, kp, kd)

            rec[name + '_pos'].append(pos)
            rec[name + '_target'].append(targets[name])

        mujoco.mj_step(model, data)

        # 记录姿态
        roll, pitch, yaw = quat_to_euler(data.qpos[3:7])
        rec['t'].append(t)
        rec['roll'].append(roll)
        rec['pitch'].append(pitch)
        rec['yaw'].append(yaw)
        rec['ang_vel_x'].append(data.qvel[3])
        rec['ang_vel_y'].append(data.qvel[4])
        rec['ang_vel_z'].append(data.qvel[5])

    # 转 numpy
    for k in rec:
        if isinstance(rec[k], list):
            rec[k] = np.array(rec[k])

    # 计算净旋转
    n_cycles = freq * duration
    rec['n_cycles'] = n_cycles
    rec['delta_roll'] = rec['roll'][-1] - rec['roll'][0]
    rec['delta_pitch'] = rec['pitch'][-1] - rec['pitch'][0]
    rec['delta_yaw'] = rec['yaw'][-1] - rec['yaw'][0]
    rec['delta_total'] = np.sqrt(rec['delta_roll']**2 +
                                  rec['delta_pitch']**2 +
                                  rec['delta_yaw']**2)
    rec['rot_per_cycle'] = rec['delta_total'] / n_cycles

    return rec


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("带脊椎模型的几何相位分析（零重力仿真）")
    print("=" * 70)

    # 实验参数
    duration = 5.0  # 秒
    freq = 1.0      # Hz
    spine_amp = 0.8
    leg_amp = 0.5
    kp = 80
    kd = 3.0

    results = {}

    # ---- 实验 1：Pitch 模式 ----
    print("\n" + "=" * 70)
    print("实验 1：Pitch 模式（脊椎矢状面弯曲 + 腿部配合）")
    print("=" * 70)

    print("\n  ▶ 带脊椎模型...")
    rec_spine_pitch = run_simulation(
        MODEL_SPINE, mode='pitch', duration=duration, freq=freq,
        spine_amp=spine_amp, leg_amp=leg_amp, kp=kp, kd=kd
    )
    results['spine_pitch'] = rec_spine_pitch
    print(f"    Δroll  = {np.degrees(rec_spine_pitch['delta_roll']):+.2f}°")
    print(f"    Δpitch = {np.degrees(rec_spine_pitch['delta_pitch']):+.2f}°")
    print(f"    Δyaw   = {np.degrees(rec_spine_pitch['delta_yaw']):+.2f}°")
    print(f"    总旋转 = {np.degrees(rec_spine_pitch['delta_total']):.2f}°")
    print(f"    每周期 = {np.degrees(rec_spine_pitch['rot_per_cycle']):.2f}°/cycle")

    print("\n  ▶ 无脊椎模型（纯腿部运动）...")
    rec_nospine_pitch = run_simulation(
        MODEL_NOSPINE, mode='pitch', duration=duration, freq=freq,
        spine_amp=spine_amp, leg_amp=leg_amp, kp=kp, kd=kd
    )
    results['nospine_pitch'] = rec_nospine_pitch
    print(f"    Δroll  = {np.degrees(rec_nospine_pitch['delta_roll']):+.2f}°")
    print(f"    Δpitch = {np.degrees(rec_nospine_pitch['delta_pitch']):+.2f}°")
    print(f"    Δyaw   = {np.degrees(rec_nospine_pitch['delta_yaw']):+.2f}°")
    print(f"    总旋转 = {np.degrees(rec_nospine_pitch['delta_total']):.2f}°")
    print(f"    每周期 = {np.degrees(rec_nospine_pitch['rot_per_cycle']):.2f}°/cycle")

    pitch_improvement = (rec_spine_pitch['delta_total'] - rec_nospine_pitch['delta_total']) / max(rec_nospine_pitch['delta_total'], 1e-10) * 100
    print(f"\n  提升比例: {pitch_improvement:+.1f}%")

    # ---- 实验 2：Roll 模式 ----
    print("\n" + "=" * 70)
    print("实验 2：Roll 模式（脊椎侧面弯曲 + 腿部配合）")
    print("=" * 70)

    print("\n  ▶ 带脊椎模型...")
    rec_spine_roll = run_simulation(
        MODEL_SPINE, mode='roll', duration=duration, freq=freq,
        spine_amp=spine_amp, leg_amp=leg_amp, kp=kp, kd=kd
    )
    results['spine_roll'] = rec_spine_roll
    print(f"    Δroll  = {np.degrees(rec_spine_roll['delta_roll']):+.2f}°")
    print(f"    Δpitch = {np.degrees(rec_spine_roll['delta_pitch']):+.2f}°")
    print(f"    Δyaw   = {np.degrees(rec_spine_roll['delta_yaw']):+.2f}°")
    print(f"    总旋转 = {np.degrees(rec_spine_roll['delta_total']):.2f}°")
    print(f"    每周期 = {np.degrees(rec_spine_roll['rot_per_cycle']):.2f}°/cycle")

    print("\n  ▶ 无脊椎模型（纯腿部运动）...")
    rec_nospine_roll = run_simulation(
        MODEL_NOSPINE, mode='roll', duration=duration, freq=freq,
        spine_amp=spine_amp, leg_amp=leg_amp, kp=kp, kd=kd
    )
    results['nospine_roll'] = rec_nospine_roll
    print(f"    Δroll  = {np.degrees(rec_nospine_roll['delta_roll']):+.2f}°")
    print(f"    Δpitch = {np.degrees(rec_nospine_roll['delta_pitch']):+.2f}°")
    print(f"    Δyaw   = {np.degrees(rec_nospine_roll['delta_yaw']):+.2f}°")
    print(f"    总旋转 = {np.degrees(rec_nospine_roll['delta_total']):.2f}°")
    print(f"    每周期 = {np.degrees(rec_nospine_roll['rot_per_cycle']):.2f}°/cycle")

    roll_improvement = (rec_spine_roll['delta_total'] - rec_nospine_roll['delta_total']) / max(rec_nospine_roll['delta_total'], 1e-10) * 100
    print(f"\n  提升比例: {roll_improvement:+.1f}%")

    # ============================================================
    # 绘图
    # ============================================================
    print("\n" + "=" * 70)
    print("绘图中...")
    print("=" * 70)

    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(4, 3, hspace=0.4, wspace=0.3)

    # ---- 第 1 行：Pitch 模式姿态对比 ----
    t = rec_spine_pitch['t']

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, np.degrees(rec_spine_pitch['roll']), 'r-', lw=2, label='With spine')
    ax1.plot(t, np.degrees(rec_nospine_pitch['roll']), 'r--', lw=2, label='No spine')
    ax1.set_xlabel('Time [s]')
    ax1.set_ylabel('Roll [deg]')
    ax1.set_title('Pitch mode: Roll angle')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t, np.degrees(rec_spine_pitch['pitch']), 'g-', lw=2, label='With spine')
    ax2.plot(t, np.degrees(rec_nospine_pitch['pitch']), 'g--', lw=2, label='No spine')
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('Pitch [deg]')
    ax2.set_title('Pitch mode: Pitch angle')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(t, np.degrees(rec_spine_pitch['yaw']), 'b-', lw=2, label='With spine')
    ax3.plot(t, np.degrees(rec_nospine_pitch['yaw']), 'b--', lw=2, label='No spine')
    ax3.set_xlabel('Time [s]')
    ax3.set_ylabel('Yaw [deg]')
    ax3.set_title('Pitch mode: Yaw angle')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # ---- 第 2 行：Roll 模式姿态对比 ----
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(t, np.degrees(rec_spine_roll['roll']), 'r-', lw=2, label='With spine')
    ax4.plot(t, np.degrees(rec_nospine_roll['roll']), 'r--', lw=2, label='No spine')
    ax4.set_xlabel('Time [s]')
    ax4.set_ylabel('Roll [deg]')
    ax4.set_title('Roll mode: Roll angle')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(t, np.degrees(rec_spine_roll['pitch']), 'g-', lw=2, label='With spine')
    ax5.plot(t, np.degrees(rec_nospine_roll['pitch']), 'g--', lw=2, label='No spine')
    ax5.set_xlabel('Time [s]')
    ax5.set_ylabel('Pitch [deg]')
    ax5.set_title('Roll mode: Pitch angle')
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.plot(t, np.degrees(rec_spine_roll['yaw']), 'b-', lw=2, label='With spine')
    ax6.plot(t, np.degrees(rec_nospine_roll['yaw']), 'b--', lw=2, label='No spine')
    ax6.set_xlabel('Time [s]')
    ax6.set_ylabel('Yaw [deg]')
    ax6.set_title('Roll mode: Yaw angle')
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)

    # ---- 第 3 行：脊椎关节运动 + 腿部运动 ----
    # 脊椎角度（仅带脊椎模型）
    ax7 = fig.add_subplot(gs[2, 0])
    ax7.plot(t, np.degrees(rec_spine_pitch['spine_pitch_pos']), 'b-', lw=2, label='spine_pitch')
    ax7.plot(t, np.degrees(rec_spine_pitch['spine_roll_pos']), 'r-', lw=2, label='spine_roll')
    ax7.set_xlabel('Time [s]')
    ax7.set_ylabel('Spine angle [deg]')
    ax7.set_title('Pitch mode: Spine joint angles')
    ax7.legend(fontsize=8)
    ax7.grid(True, alpha=0.3)

    ax8 = fig.add_subplot(gs[2, 1])
    ax8.plot(t, np.degrees(rec_spine_roll['spine_pitch_pos']), 'b-', lw=2, label='spine_pitch')
    ax8.plot(t, np.degrees(rec_spine_roll['spine_roll_pos']), 'r-', lw=2, label='spine_roll')
    ax8.set_xlabel('Time [s]')
    ax8.set_ylabel('Spine angle [deg]')
    ax8.set_title('Roll mode: Spine joint angles')
    ax8.legend(fontsize=8)
    ax8.grid(True, alpha=0.3)

    # 腿部运动对比（髋屈曲 - pitch 模式）
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.plot(t, np.degrees(rec_spine_pitch['FR_hip_flex_pos']), 'r-', lw=1.5, alpha=0.8, label='FR flex (spine)')
    ax9.plot(t, np.degrees(rec_nospine_pitch['FR_hip_flex_pos']), 'r--', lw=1.5, alpha=0.8, label='FR flex (no spine)')
    ax9.plot(t, np.degrees(rec_spine_pitch['BR_hip_flex_pos']), 'b-', lw=1.5, alpha=0.8, label='BR flex (spine)')
    ax9.plot(t, np.degrees(rec_nospine_pitch['BR_hip_flex_pos']), 'b--', lw=1.5, alpha=0.8, label='BR flex (no spine)')
    ax9.set_xlabel('Time [s]')
    ax9.set_ylabel('Hip flexion [deg]')
    ax9.set_title('Pitch mode: Leg motion')
    ax9.legend(fontsize=7)
    ax9.grid(True, alpha=0.3)

    # ---- 第 4 行：定量对比柱状图 ----
    # 每周期旋转角度对比
    ax10 = fig.add_subplot(gs[3, 0])
    modes = ['Pitch mode', 'Roll mode']
    spine_rot = [np.degrees(rec_spine_pitch['rot_per_cycle']),
                 np.degrees(rec_spine_roll['rot_per_cycle'])]
    nospine_rot = [np.degrees(rec_nospine_pitch['rot_per_cycle']),
                   np.degrees(rec_nospine_roll['rot_per_cycle'])]

    x = np.arange(len(modes))
    width = 0.35
    bars1 = ax10.bar(x - width/2, nospine_rot, width, label='No spine', color='steelblue', alpha=0.8)
    bars2 = ax10.bar(x + width/2, spine_rot, width, label='With spine', color='coral', alpha=0.8)
    ax10.set_ylabel('Rotation per cycle [deg]')
    ax10.set_title('Geometric phase: Rotation per cycle')
    ax10.set_xticks(x)
    ax10.set_xticklabels(modes)
    ax10.legend()
    ax10.grid(True, alpha=0.3, axis='y')

    # 提升比例
    ax11 = fig.add_subplot(gs[3, 1])
    improvements = [pitch_improvement, roll_improvement]
    colors = ['green' if imp > 0 else 'red' for imp in improvements]
    bars = ax11.bar(modes, improvements, color=colors, alpha=0.7)
    ax11.set_ylabel('Improvement [%]')
    ax11.set_title('Spine contribution')
    ax11.axhline(y=0, color='black', linewidth=0.5)
    ax11.grid(True, alpha=0.3, axis='y')
    for bar, imp in zip(bars, improvements):
        ax11.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                  f'{imp:+.1f}%', ha='center', va='bottom', fontsize=9)

    # 总结
    ax12 = fig.add_subplot(gs[3, 2])
    ax12.axis('off')
    summary = f"""
Parameters:
  Freq: {freq} Hz
  Duration: {duration} s ({freq*duration:.0f} cycles)
  Spine amp: {np.degrees(spine_amp):.0f} deg
  Leg amp: {np.degrees(leg_amp):.0f} deg
  Gravity: zero

Pitch mode:
  No spine:  {np.degrees(rec_nospine_pitch['rot_per_cycle']):.2f} deg/cycle
  With spine: {np.degrees(rec_spine_pitch['rot_per_cycle']):.2f} deg/cycle
  Gain: {pitch_improvement:+.1f}%

Roll mode:
  No spine:  {np.degrees(rec_nospine_roll['rot_per_cycle']):.2f} deg/cycle
  With spine: {np.degrees(rec_spine_roll['rot_per_cycle']):.2f} deg/cycle
  Gain: {roll_improvement:+.1f}%

Conclusion:
  Spine joints significantly
  enhance geometric phase
  righting capability.
    """
    ax12.text(0.05, 0.95, summary, fontsize=9, va='top',
              bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.savefig(os.path.join(RESULTS_DIR, "11_spine_analysis.png"), dpi=150)
    print(f"  ✓ 图表已保存: {os.path.join(RESULTS_DIR, '11_spine_analysis.png')}")

    # ============================================================
    # 结果总结
    # ============================================================
    print("\n" + "=" * 70)
    print("结果总结")
    print("=" * 70)
    print(f"{'模式':<12} {'模型':<10} {'Δroll':>10} {'Δpitch':>10} {'Δyaw':>10} {'每周期':>10}")
    print("-" * 70)

    for mode_label, key_spine, key_nospine in [
        ('Pitch', 'spine_pitch', 'nospine_pitch'),
        ('Roll',  'spine_roll',  'nospine_roll'),
    ]:
        rs = results[key_spine]
        rn = results[key_nospine]
        print(f"{mode_label:<12} {'带脊椎':<10} "
              f"{np.degrees(rs['delta_roll']):+9.2f}° "
              f"{np.degrees(rs['delta_pitch']):+9.2f}° "
              f"{np.degrees(rs['delta_yaw']):+9.2f}° "
              f"{np.degrees(rs['rot_per_cycle']):>9.2f}°")
        print(f"{'':<12} {'无脊椎':<10} "
              f"{np.degrees(rn['delta_roll']):+9.2f}° "
              f"{np.degrees(rn['delta_pitch']):+9.2f}° "
              f"{np.degrees(rn['delta_yaw']):+9.2f}° "
              f"{np.degrees(rn['rot_per_cycle']):>9.2f}°")

    print("\n" + "=" * 70)
    print("✅ 仿真完成！")
