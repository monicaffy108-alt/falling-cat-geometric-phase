"""
07_3d_righting.py — 3D 四足机器人翻身仿真

目标：验证 3D 空间中的几何相位——机器人通过腿部运动实现身体扭转（yaw）。

策略：
- 前腿和后腿做不对称的运动，产生绕 z 轴的旋转
- 类似于猫的"蜷缩-扭转-伸展"动作
- 前腿收 + 后腿展 → 前半身转得快 → 整体扭转
"""

import mujoco
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "quadruped_3d.xml")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def quat_to_euler(quat):
    """四元数转欧拉角 (roll, pitch, yaw)，ZYX 顺序"""
    w, x, y, z = quat
    
    # Roll (x-axis)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x*x + y*y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    
    # Pitch (y-axis)
    sinp = 2 * (w * y - z * x)
    sinp = np.clip(sinp, -1, 1)
    pitch = np.arcsin(sinp)
    
    # Yaw (z-axis)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y*y + z*z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    
    return roll, pitch, yaw


def pd_control(target_pos, current_pos, current_vel, kp, kd):
    return kp * (target_pos - current_pos) - kd * current_vel


def run_3d_righting(duration=3.0, gravity=False, mode='tuck_twist'):
    """
    3D 翻身仿真。
    
    mode:
      'tuck_twist' — 前腿收后腿伸，利用转动惯量差异产生扭转
      'paddle'    — 四肢做划桨状运动
      'wobble'    — 身体左右摆动
    """
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    
    if not gravity:
        model.opt.gravity[:] = [0, 0, 0]
    
    # 初始姿态：仰面朝天，pitch = -90°？
    # 不，做 3D yaw 翻身，初始姿态是身体水平，四脚朝上（roll = 180°）
    # 用四元数表示：绕 x 轴转 180°
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 2.0  # 高度
    
    # 初始朝向：仰面（roll = 180°，即绕 x 轴转 180°）
    # q = [cos(θ/2), sin(θ/2)*axis_x, sin(θ/2)*axis_y, sin(θ/2)*axis_z]
    roll0 = np.pi  # 180° 仰面
    data.qpos[3] = np.cos(roll0 / 2)    # w
    data.qpos[4] = np.sin(roll0 / 2)    # x
    data.qpos[5] = 0.0                   # y
    data.qpos[6] = 0.0                   # z
    
    # 初始关节角度
    # 前腿：稍微前伸
    # 后腿：稍微后伸
    initial_joints = {
        'FR_hip_abd':  0.3,
        'FR_hip_flex': -0.5,
        'FR_knee':     -1.2,
        'FL_hip_abd':  -0.3,
        'FL_hip_flex': -0.5,
        'FL_knee':     -1.2,
        'BR_hip_abd':  0.3,
        'BR_hip_flex':  0.5,
        'BR_knee':     -1.2,
        'BL_hip_abd':  -0.3,
        'BL_hip_flex':  0.5,
        'BL_knee':     -1.2,
    }
    
    joint_names = [
        'FR_hip_abd', 'FR_hip_flex', 'FR_knee',
        'FL_hip_abd', 'FL_hip_flex', 'FL_knee',
        'BR_hip_abd', 'BR_hip_flex', 'BR_knee',
        'BL_hip_abd', 'BL_hip_flex', 'BL_knee',
    ]
    
    for i, name in enumerate(joint_names):
        data.qpos[7 + i] = initial_joints[name]
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)
    
    # PD 参数
    kp = 50.0
    kd = 2.0
    
    dt = model.opt.timestep
    steps = int(duration / dt)
    
    rec = {
        't': [], 'roll': [], 'pitch': [], 'yaw': [],
        'z': [],
        'ang_vel_x': [], 'ang_vel_y': [], 'ang_vel_z': [],
    }
    for name in joint_names:
        rec[name + '_target'] = []
        rec[name + '_pos'] = []
    
    print(f"  仿真 {duration}s，共 {steps} 步...")
    
    for step in range(steps):
        t = step * dt
        
        # 目标关节角度（随时间变化）
        targets = {}
        
        if mode == 'tuck_twist':
            # 前腿收/放 + 后腿收/放，相位相反
            # 前腿收 → 前半身转动惯量小 → 转得快
            # 后腿伸 → 后半身转动惯量大 → 转得慢
            # 整体产生净扭转
            
            freq = 1.5  # Hz
            phase = 2 * np.pi * freq * t
            
            # 前腿：收放幅度大（髋外展变化）
            front_tuck = 0.5 * (1 + np.sin(phase))  # 0 ~ 1
            back_tuck = 0.5 * (1 - np.sin(phase))   # 1 ~ 0
            
            # 前腿髋外展：外展 → 内收（tuck）
            targets['FR_hip_abd'] = 0.6 * (1 - front_tuck)  # 0.6 → 0
            targets['FL_hip_abd'] = -0.6 * (1 - front_tuck)
            
            # 后腿髋外展：内收 → 外展（untuck）
            targets['BR_hip_abd'] = 0.2 + 0.5 * back_tuck   # 0.2 → 0.7
            targets['BL_hip_abd'] = -0.2 - 0.5 * back_tuck
            
            # 膝盖：收的时候弯曲更多
            targets['FR_knee'] = -0.8 - 0.8 * front_tuck
            targets['FL_knee'] = -0.8 - 0.8 * front_tuck
            targets['BR_knee'] = -0.8 - 0.8 * (1 - back_tuck)
            targets['BL_knee'] = -0.8 - 0.8 * (1 - back_tuck)
            
            # 髋屈曲：保持基本不变
            targets['FR_hip_flex'] = -0.5
            targets['FL_hip_flex'] = -0.5
            targets['BR_hip_flex'] =  0.5
            targets['BL_hip_flex'] =  0.5
            
            # 加上一点扭转分量：前后腿做相反的横向运动
            # 前腿右移 + 后腿左移 → 产生 yaw 力矩
            twist_amp = 0.2
            twist = twist_amp * np.sin(phase)
            
            # 这个通过髋屈曲的不对称来实现
            # 前右屈 + 前左伸 → 前半身向右偏
            # 后右伸 + 后左屈 → 后半身向左偏
            targets['FR_hip_flex'] += twist * 0.5
            targets['FL_hip_flex'] -= twist * 0.5
            targets['BR_hip_flex'] -= twist * 0.5
            targets['BL_hip_flex'] += twist * 0.5
        
        elif mode == 'paddle':
            # 划桨式：四肢做圆周运动
            freq = 2.0
            phase = 2 * np.pi * freq * t
            
            # 右腿顺时针，左腿逆时针
            targets['FR_hip_abd'] = 0.4 * np.sin(phase)
            targets['FR_hip_flex'] = -0.5 + 0.3 * np.cos(phase)
            targets['FL_hip_abd'] = -0.4 * np.sin(phase)
            targets['FL_hip_flex'] = -0.5 + 0.3 * np.cos(phase + np.pi)
            targets['BR_hip_abd'] = 0.4 * np.sin(phase + np.pi)
            targets['BR_hip_flex'] =  0.5 + 0.3 * np.cos(phase + np.pi)
            targets['BL_hip_abd'] = -0.4 * np.sin(phase + np.pi)
            targets['BL_hip_flex'] =  0.5 + 0.3 * np.cos(phase)
            
            targets['FR_knee'] = -1.0
            targets['FL_knee'] = -1.0
            targets['BR_knee'] = -1.0
            targets['BL_knee'] = -1.0
        
        elif mode == 'wobble':
            # 左右摇摆：身体侧倾，利用角动量
            freq = 1.0
            phase = 2 * np.pi * freq * t
            
            # 所有腿的髋外展同步摆动
            abd = 0.5 * np.sin(phase)
            targets['FR_hip_abd'] =  abd + 0.2
            targets['FL_hip_abd'] = -abd - 0.2
            targets['BR_hip_abd'] =  abd + 0.2
            targets['BL_hip_abd'] = -abd - 0.2
            
            targets['FR_hip_flex'] = -0.5
            targets['FL_hip_flex'] = -0.5
            targets['BR_hip_flex'] =  0.5
            targets['BL_hip_flex'] =  0.5
            targets['FR_knee'] = -1.2
            targets['FL_knee'] = -1.2
            targets['BR_knee'] = -1.2
            targets['BL_knee'] = -1.2
        
        # 计算 PD 控制力矩
        for i, name in enumerate(joint_names):
            pos = data.qpos[7 + i]
            vel = data.qvel[6 + i]
            data.ctrl[i] = pd_control(targets[name], pos, vel, kp, kd)
            
            rec[name + '_target'].append(targets[name])
            rec[name + '_pos'].append(pos)
        
        mujoco.mj_step(model, data)
        
        # 记录
        roll, pitch, yaw = quat_to_euler(data.qpos[3:7])
        rec['t'].append(t)
        rec['roll'].append(roll)
        rec['pitch'].append(pitch)
        rec['yaw'].append(yaw)
        rec['z'].append(data.qpos[2])
        
        # 角速度
        rec['ang_vel_x'].append(data.qvel[3])
        rec['ang_vel_y'].append(data.qvel[4])
        rec['ang_vel_z'].append(data.qvel[5])
    
    # 转 numpy
    for k in rec:
        rec[k] = np.array(rec[k])
    
    rec['mode'] = mode
    return rec


if __name__ == "__main__":
    print("=" * 60)
    print("3D 四足翻身仿真")
    print("=" * 60)
    
    # 测试三种模式
    modes = ['tuck_twist', 'paddle', 'wobble']
    results = {}
    
    for mode in modes:
        print(f"\n▶ 模式: {mode}")
        rec = run_3d_righting(duration=4.0, gravity=False, mode=mode)
        results[mode] = rec
        
        roll_change = np.degrees(rec['roll'][-1] - rec['roll'][0])
        pitch_change = np.degrees(rec['pitch'][-1] - rec['pitch'][0])
        yaw_change = np.degrees(rec['yaw'][-1] - rec['yaw'][0])
        
        print(f"  Δroll  = {roll_change:+.2f}°")
        print(f"  Δpitch = {pitch_change:+.2f}°")
        print(f"  Δyaw   = {yaw_change:+.2f}°")
        print(f"  总旋转: {np.sqrt(roll_change**2 + pitch_change**2 + yaw_change**2):.2f}°")
    
    # 绘图
    print("\n▶ 绘图...")
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    for idx, mode in enumerate(modes):
        rec = results[mode]
        t = rec['t']
        
        # Roll, pitch, yaw
        ax = fig.add_subplot(gs[idx, 0])
        ax.plot(t, np.degrees(rec['roll']), 'r-', lw=2, label='Roll')
        ax.plot(t, np.degrees(rec['pitch']), 'g-', lw=2, label='Pitch')
        ax.plot(t, np.degrees(rec['yaw']), 'b-', lw=2, label='Yaw')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Angle [deg]')
        ax.set_title(f'{mode}: Orientation')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # 角速度
        ax = fig.add_subplot(gs[idx, 1])
        ax.plot(t, np.degrees(rec['ang_vel_x']), 'r-', lw=1.5, label='ω_x')
        ax.plot(t, np.degrees(rec['ang_vel_y']), 'g-', lw=1.5, label='ω_y')
        ax.plot(t, np.degrees(rec['ang_vel_z']), 'b-', lw=1.5, label='ω_z')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Angular velocity [deg/s]')
        ax.set_title(f'{mode}: Angular velocity')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='gray', ls=':', alpha=0.5)
        
        # 关节角度（髋外展）
        ax = fig.add_subplot(gs[idx, 2])
        ax.plot(t, np.degrees(rec['FR_hip_abd_pos']), 'r-', lw=1.5, label='FR abd')
        ax.plot(t, np.degrees(rec['FL_hip_abd_pos']), 'b--', lw=1.5, label='FL abd')
        ax.plot(t, np.degrees(rec['BR_hip_abd_pos']), 'm-', lw=1.5, label='BR abd')
        ax.plot(t, np.degrees(rec['BL_hip_abd_pos']), 'c--', lw=1.5, label='BL abd')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Hip abduction [deg]')
        ax.set_title(f'{mode}: Leg motion')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(RESULTS_DIR, "07_3d_righting.png"), dpi=150)
    print("  ✓ 图表已保存")
    
    # 总结
    print("\n" + "=" * 60)
    print("3D 翻身仿真结果总结")
    print("=" * 60)
    best_mode = None
    best_rot = 0
    for mode in modes:
        rec = results[mode]
        dr = np.degrees(rec['roll'][-1] - rec['roll'][0])
        dp = np.degrees(rec['pitch'][-1] - rec['pitch'][0])
        dy = np.degrees(rec['yaw'][-1] - rec['yaw'][0])
        total = np.sqrt(dr**2 + dp**2 + dy**2)
        print(f"  {mode:15s}: roll={dr:+7.2f}°  pitch={dp:+7.2f}°  yaw={dy:+7.2f}°  total={total:.2f}°")
        if total > best_rot:
            best_rot = total
            best_mode = mode
    
    print(f"\n  最佳模式: {best_mode} ({best_rot:.2f}°)")
