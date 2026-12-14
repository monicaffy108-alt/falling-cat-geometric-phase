"""
08_gravity_fall.py — 有重力的 3D 翻身仿真（修正版）

问题：从一定高度仰面落下，paddle 模式能否在落地前转正？
测试：不同高度、不同频率、参数优化
"""

import mujoco
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "quadruped_3d.xml")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def quat_to_euler(quat):
    w, x, y, z = quat
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x*x + y*y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = np.clip(2 * (w * y - z * x), -1, 1)
    pitch = np.arcsin(sinp)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y*y + z*z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def modify_leg_mass(model, scale):
    """通过修改 geom mass 来调整腿的质量"""
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
        if name and any(x in name for x in ['thigh', 'shin', 'hip_link', 'foot']):
            model.geom_mass[i] *= scale


def run_fall(height=3.0, freq=3.0, amp_abd=0.5, amp_flex=0.4,
             leg_mass_scale=1.0, control=True, duration=None):
    """
    从指定高度仰面落下，运行 paddle 模式控制
    
    关键：初始时身体仰面，腿在"上方"（重力方向的反方向）
    落下过程中腿做 paddle 运动，试图让身体翻滚转正
    """
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    
    # 启用重力
    model.opt.gravity[:] = [0, 0, -9.81]
    
    # 修改腿质量
    if leg_mass_scale != 1.0:
        modify_leg_mass(model, leg_mass_scale)
        mujoco.mj_setConst(model, data)  # 重新计算质量矩阵等
    
    dt = model.opt.timestep
    
    # 初始状态：仰面朝天（roll = 180°）
    # 注意：quat (w, x, y, z)，绕 x 轴转 180° = 仰面
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = height  # z 高度
    roll0 = np.pi
    data.qpos[3] = np.cos(roll0/2)  # w
    data.qpos[4] = np.sin(roll0/2)  # x
    data.qpos[5] = 0.0  # y
    data.qpos[6] = 0.0  # z
    
    joint_names = [
        'FR_hip_abd', 'FR_hip_flex', 'FR_knee',
        'FL_hip_abd', 'FL_hip_flex', 'FL_knee',
        'BR_hip_abd', 'BR_hip_flex', 'BR_knee',
        'BL_hip_abd', 'BL_hip_flex', 'BL_knee',
    ]
    
    # 初始关节角度（蜷缩姿态，减少空气阻力，也更像猫）
    initial = {
        'FR_hip_abd': 0.2, 'FR_hip_flex': -0.3, 'FR_knee': -0.8,
        'FL_hip_abd': -0.2, 'FL_hip_flex': -0.3, 'FL_knee': -0.8,
        'BR_hip_abd': 0.2, 'BR_hip_flex': 0.3, 'BR_knee': -0.8,
        'BL_hip_abd': -0.2, 'BL_hip_flex': 0.3, 'BL_knee': -0.8,
    }
    for i, name in enumerate(joint_names):
        data.qpos[7+i] = initial[name]
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)
    
    # PD 增益——重力下需要足够的力矩跟踪
    kp, kd = 200.0, 5.0
    
    # 模拟时长：如果没指定，就估算下落时间 + 0.5s 缓冲
    if duration is None:
        duration = np.sqrt(2 * height / 9.81) + 0.5
    
    steps = int(duration / dt)
    
    rec = {
        't': np.zeros(steps),
        'z': np.zeros(steps),
        'roll': np.zeros(steps),
        'pitch': np.zeros(steps),
        'yaw': np.zeros(steps),
        'tracking_error': np.zeros(steps),
        'FR_abd_cmd': np.zeros(steps),
        'FR_abd_actual': np.zeros(steps),
    }
    
    floor_contact = False
    floor_contact_time = None
    
    for step in range(steps):
        t = step * dt
        
        if control:
            phase = 2 * np.pi * freq * t
            
            targets = {}
            # Paddle 模式
            targets['FR_hip_abd'] = amp_abd * np.sin(phase) + 0.2
            targets['FR_hip_flex'] = -0.3 + amp_flex * np.cos(phase)
            
            targets['FL_hip_abd'] = -amp_abd * np.sin(phase) - 0.2
            targets['FL_hip_flex'] = -0.3 + amp_flex * np.cos(phase + np.pi)
            
            targets['BR_hip_abd'] = amp_abd * np.sin(phase + np.pi) + 0.2
            targets['BR_hip_flex'] = 0.3 + amp_flex * np.cos(phase + np.pi)
            
            targets['BL_hip_abd'] = -amp_abd * np.sin(phase + np.pi) - 0.2
            targets['BL_hip_flex'] = 0.3 + amp_flex * np.cos(phase)
            
            targets['FR_knee'] = -0.8
            targets['FL_knee'] = -0.8
            targets['BR_knee'] = -0.8
            targets['BL_knee'] = -0.8
            
            # PD 控制
            total_err = 0
            for i, name in enumerate(joint_names):
                pos = data.qpos[7+i]
                vel = data.qvel[6+i]
                err = targets[name] - pos
                total_err += abs(err)
                data.ctrl[i] = kp * err - kd * vel
            
            rec['tracking_error'][step] = total_err / len(joint_names)
            rec['FR_abd_cmd'][step] = targets['FR_hip_abd']
        else:
            rec['tracking_error'][step] = 0
            rec['FR_abd_cmd'][step] = initial['FR_hip_abd']
        
        mujoco.mj_step(model, data)
        
        roll, pitch, yaw = quat_to_euler(data.qpos[3:7])
        
        rec['t'][step] = t
        rec['z'][step] = data.qpos[2]
        rec['roll'][step] = roll
        rec['pitch'][step] = pitch
        rec['yaw'][step] = yaw
        rec['FR_abd_actual'][step] = data.qpos[7+0]
        
        # 检测地面接触（只检测第一次接触）
        if not floor_contact and data.ncon > 0:
            # 简单判断：z 高度接近 0 且速度向下
            if data.qpos[2] < 0.5 and data.qvel[2] < 0:
                floor_contact = True
                floor_contact_time = t
    
    rec['floor_contact'] = floor_contact
    rec['floor_contact_time'] = floor_contact_time
    
    return rec


def unwrap_angle(angles):
    return np.unwrap(angles)


if __name__ == "__main__":
    print("=" * 70)
    print("3D 重力下落翻身仿真（修正版）")
    print("=" * 70)
    
    # ---- 实验 1：先验证控制器跟踪效果 ----
    print("\n▶ 实验 0：验证控制器跟踪（零重力）...")
    model0 = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data0 = mujoco.MjData(model0)
    model0.opt.gravity[:] = [0, 0, 0]
    data0.qpos[2] = 2.0
    data0.qpos[3] = 1.0  # 不旋转
    # 初始化关节
    joint_names_all = [
        'FR_hip_abd', 'FR_hip_flex', 'FR_knee',
        'FL_hip_abd', 'FL_hip_flex', 'FL_knee',
        'BR_hip_abd', 'BR_hip_flex', 'BR_knee',
        'BL_hip_abd', 'BL_hip_flex', 'BL_knee',
    ]
    init0 = {
        'FR_hip_abd': 0.2, 'FR_hip_flex': -0.3, 'FR_knee': -0.8,
        'FL_hip_abd': -0.2, 'FL_hip_flex': -0.3, 'FL_knee': -0.8,
        'BR_hip_abd': 0.2, 'BR_hip_flex': 0.3, 'BR_knee': -0.8,
        'BL_hip_abd': -0.2, 'BL_hip_flex': 0.3, 'BL_knee': -0.8,
    }
    for i, name in enumerate(joint_names_all):
        data0.qpos[7+i] = init0[name]
    data0.qvel = np.zeros(model0.nv)
    mujoco.mj_forward(model0, data0)
    
    kp_test, kd_test = 200.0, 5.0
    freq_test = 3.0
    track_errors = []
    for step in range(int(2.0 / model0.opt.timestep)):
        t = step * model0.opt.timestep
        phase = 2 * np.pi * freq_test * t
        targets = {
            'FR_hip_abd': 0.5 * np.sin(phase) + 0.2,
            'FR_hip_flex': -0.3 + 0.4 * np.cos(phase),
            'FL_hip_abd': -0.5 * np.sin(phase) - 0.2,
            'FL_hip_flex': -0.3 + 0.4 * np.cos(phase + np.pi),
            'BR_hip_abd': 0.5 * np.sin(phase + np.pi) + 0.2,
            'BR_hip_flex': 0.3 + 0.4 * np.cos(phase + np.pi),
            'BL_hip_abd': -0.5 * np.sin(phase + np.pi) - 0.2,
            'BL_hip_flex': 0.3 + 0.4 * np.cos(phase),
            'FR_knee': -0.8, 'FL_knee': -0.8,
            'BR_knee': -0.8, 'BL_knee': -0.8,
        }
        total_err = 0
        for i, name in enumerate(joint_names_all):
            err = targets[name] - data0.qpos[7+i]
            total_err += abs(err)
            data0.ctrl[i] = kp_test * err - kd_test * data0.qvel[6+i]
        mujoco.mj_step(model0, data0)
        track_errors.append(total_err / len(joint_names_all))
    
    print(f"  平均跟踪误差: {np.mean(track_errors[-500:]):.4f} rad")
    print(f"  最大跟踪误差: {np.max(track_errors[-500:]):.4f} rad")
    
    # ---- 实验 1：基准对比 ----
    print("\n▶ 实验 1：有控制 vs 无控制（h=3m, f=3Hz）...")
    
    height = 3.0
    fall_theory = np.sqrt(2 * height / 9.81)
    print(f"  理论下落时间: {fall_theory:.3f}s")
    
    rec_ctrl = run_fall(height=height, freq=3.0, amp_abd=0.5, 
                         amp_flex=0.4, control=True)
    rec_free = run_fall(height=height, freq=3.0, amp_abd=0.5, 
                         amp_flex=0.4, control=False)
    
    roll_ctrl = unwrap_angle(rec_ctrl['roll'])
    roll_free = unwrap_angle(rec_free['roll'])
    
    # 找落地时刻（z 最小的时刻）
    idx_impact_ctrl = np.argmin(rec_ctrl['z'])
    idx_impact_free = np.argmin(rec_free['z'])
    
    t_impact_ctrl = rec_ctrl['t'][idx_impact_ctrl]
    t_impact_free = rec_free['t'][idx_impact_free]
    
    roll_impact_ctrl = np.degrees(roll_ctrl[idx_impact_ctrl])
    roll_impact_free = np.degrees(roll_free[idx_impact_free])
    roll_initial = np.degrees(roll_ctrl[0])
    
    print(f"  有控制落地时间: {t_impact_ctrl:.3f}s")
    print(f"  无控制落地时间: {t_impact_free:.3f}s")
    print(f"  初始 roll: {roll_initial:.1f}°")
    print(f"  落地时 roll（有控制）: {roll_impact_ctrl:.1f}°")
    print(f"  落地时 roll（无控制）: {roll_impact_free:.1f}°")
    print(f"  净旋转（有控制）: {roll_impact_ctrl - roll_initial:+.1f}°")
    print(f"  净旋转（无控制）: {roll_impact_free - roll_initial:+.1f}°")
    
    # ---- 实验 2：零重力下的基准 ----
    print("\n▶ 实验 2：零重力下 3Hz 基准...")
    rec_0g = run_fall(height=5.0, freq=3.0, amp_abd=0.5, amp_flex=0.4, 
                       control=True, duration=3.0)
    # 暂时用零重力模型单独跑
    print("  (已在实验0中验证跟踪)")
    
    # ---- 实验 3：高度扫描 ----
    print("\n▶ 实验 3：高度扫描（f=3Hz）...")
    heights = [2.0, 3.0, 5.0, 7.0, 10.0]
    results_h = []
    
    for h in heights:
        r = run_fall(height=h, freq=3.0, amp_abd=0.5, amp_flex=0.4, control=True)
        ru = unwrap_angle(r['roll'])
        idx = np.argmin(r['z'])
        t_imp = r['t'][idx]
        delta = np.degrees(ru[idx] - ru[0])
        n_cycles = 3.0 * t_imp
        results_h.append((h, t_imp, delta, delta/n_cycles if n_cycles > 0 else 0))
        print(f"  h={h:5.1f}m, t_impact={t_imp:.3f}s, Δroll={delta:+7.2f}°, "
              f"cycles={n_cycles:.1f}, deg/cycle={delta/n_cycles if n_cycles > 0 else 0:+.2f}°")
    
    # ---- 实验 4：频率扫描（h=5m） ----
    print("\n▶ 实验 4：频率扫描（h=5m）...")
    freqs = [1.0, 2.0, 3.0, 5.0, 7.0]
    results_f = []
    h_test = 5.0
    fall_t_test = np.sqrt(2 * h_test / 9.81)
    
    for f in freqs:
        r = run_fall(height=h_test, freq=f, amp_abd=0.5, amp_flex=0.4, control=True)
        ru = unwrap_angle(r['roll'])
        idx = np.argmin(r['z'])
        t_imp = r['t'][idx]
        delta = np.degrees(ru[idx] - ru[0])
        n = f * t_imp
        dpc = delta / n if n > 0 else 0
        results_f.append((f, delta, t_imp, n, dpc))
        print(f"  f={f:.0f}Hz, t={t_imp:.3f}s, Δroll={delta:+7.2f}°, "
              f"cycles={n:.1f}, deg/cycle={dpc:+.2f}°")
    
    # ---- 实验 5：幅度扫描 ----
    print("\n▶ 实验 5：幅度扫描（h=5m, f=3Hz）...")
    amps = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    results_a = []
    
    for a in amps:
        r = run_fall(height=h_test, freq=3.0, amp_abd=a, amp_flex=a*0.8, control=True)
        ru = unwrap_angle(r['roll'])
        idx = np.argmin(r['z'])
        t_imp = r['t'][idx]
        delta = np.degrees(ru[idx] - ru[0])
        n = 3.0 * t_imp
        dpc = delta / n if n > 0 else 0
        results_a.append((a, delta, dpc))
        print(f"  amp={a:.1f}: Δroll={delta:+7.2f}°, deg/cycle={dpc:+.2f}°")
    
    # ---- 绘图 ----
    print("\n▶ 绘图...")
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(4, 3, hspace=0.4, wspace=0.3)
    
    # 1. 下落高度对比
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(rec_ctrl['t'], rec_ctrl['z'], 'b-', lw=2, label='Controlled')
    ax.plot(rec_free['t'], rec_free['z'], 'r--', lw=2, label='Free fall')
    ax.axhline(y=0, color='gray', ls=':', alpha=0.5)
    ax.axvline(x=fall_theory, color='green', ls=':', alpha=0.5, label='Theory')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Height [m]')
    ax.set_title(f'Fall from {height}m')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(t_impact_ctrl, t_impact_free) * 1.1)
    
    # 2. Roll 变化
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(rec_ctrl['t'], np.degrees(roll_ctrl), 'b-', lw=2, label='Controlled')
    ax.plot(rec_free['t'], np.degrees(roll_free), 'r--', lw=2, label='Free fall')
    ax.axhline(y=0, color='green', ls=':', alpha=0.7, label='Upright')
    ax.axhline(y=180, color='orange', ls=':', alpha=0.7, label='Start')
    ax.axvline(x=t_impact_ctrl, color='red', ls='--', alpha=0.5, label='Impact')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Roll [deg]')
    ax.set_title('Roll angle during fall')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(t_impact_ctrl, t_impact_free) * 1.1)
    
    # 3. 跟踪误差（验证控制器工作）
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(rec_ctrl['t'], np.degrees(rec_ctrl['tracking_error']), 'm-', lw=1.5)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Mean tracking error [deg]')
    ax.set_title('Controller tracking error')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, t_impact_ctrl * 1.1)
    
    # 4. 高度扫描结果
    ax = fig.add_subplot(gs[1, 0])
    hs = [r[0] for r in results_h]
    drolls_h = [r[2] for r in results_h]
    ax.plot(hs, drolls_h, 'bo-', lw=2, ms=7)
    ax.axhline(y=-180, color='red', ls='--', alpha=0.7, label='Full righting (-180°)')
    ax.set_xlabel('Fall height [m]')
    ax.set_ylabel('Net roll rotation [deg]')
    ax.set_title('Rotation vs fall height (3Hz)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 5. 频率扫描（每周期旋转）
    ax = fig.add_subplot(gs[1, 1])
    fs = [r[0] for r in results_f]
    dpc_f = [r[4] for r in results_f]
    valid_dpc = [d for d in dpc_f if abs(d) > 0.1]  # 过滤掉接近0的
    if valid_dpc:
        ax.axhline(y=np.mean(valid_dpc), color='gray', ls='--', alpha=0.7,
                   label=f'Mean (valid): {np.mean(valid_dpc):.1f}°/cycle')
    ax.plot(fs, dpc_f, 'rs-', lw=2, ms=7)
    ax.set_xlabel('Frequency [Hz]')
    ax.set_ylabel('Rotation per cycle [deg]')
    ax.set_title('Rotation per cycle vs frequency')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 6. 幅度扫描
    ax = fig.add_subplot(gs[1, 2])
    amps_list = [r[0] for r in results_a]
    dpc_a = [r[2] for r in results_a]
    ax.plot(amps_list, dpc_a, 'go-', lw=2, ms=7)
    areas = np.pi * np.array(amps_list) * np.array(amps_list) * 0.8
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(amps_list[::2])
    ax2.set_xticklabels([f'{a:.2f}' for a in areas[::2]])
    ax2.set_xlabel('Approx area [rad²]')
    ax.set_xlabel('Amplitude [rad]')
    ax.set_ylabel('Rotation per cycle [deg]')
    ax.set_title('Rotation vs amplitude (3Hz, h=5m)')
    ax.grid(True, alpha=0.3)
    
    # 7. 总旋转 vs 频率
    ax = fig.add_subplot(gs[2, 0])
    drolls_f = [r[1] for r in results_f]
    bars = ax.bar([f'{f:.0f}Hz' for f in fs], drolls_f, alpha=0.7, color='steelblue')
    ax.axhline(y=-180, color='red', ls='--', alpha=0.7, label='Full righting')
    ax.set_xlabel('Frequency')
    ax.set_ylabel('Total rotation [deg]')
    ax.set_title(f'Total rotation from {h_test}m fall')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    # 在柱子上标数值
    for bar, val in zip(bars, drolls_f):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.1f}°',
                ha='center', va='bottom', fontsize=8)
    
    # 8. 命令 vs 实际关节位置（跟踪验证）
    ax = fig.add_subplot(gs[2, 1])
    t_end = min(t_impact_ctrl, 0.5)  # 前 0.5s
    idx_end = int(t_end / rec_ctrl['t'][1])
    ax.plot(rec_ctrl['t'][:idx_end], np.degrees(rec_ctrl['FR_abd_cmd'][:idx_end]), 
            'b--', lw=1.5, label='Commanded')
    ax.plot(rec_ctrl['t'][:idx_end], np.degrees(rec_ctrl['FR_abd_actual'][:idx_end]), 
            'r-', lw=1.5, label='Actual')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('FR hip abduction [deg]')
    ax.set_title('Joint tracking (first 0.5s)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 9. 形状空间轨迹
    ax = fig.add_subplot(gs[2, 2])
    t_cycle = np.linspace(0, 1/3.0, 100)
    phase = 2 * np.pi * 3.0 * t_cycle
    s_abd = 0.5 * np.sin(phase) + 0.2
    s_flex = -0.3 + 0.4 * np.cos(phase)
    ax.plot(s_abd, s_flex, 'b-', lw=2)
    ax.fill(s_abd, s_flex, alpha=0.15, color='blue')
    ax.plot(0.2, -0.3, 'ro', ms=8, label='Center')
    ax.set_xlabel('Hip abduction [rad]')
    ax.set_ylabel('Hip flexion [rad]')
    ax.set_title('Leg shape trajectory (one cycle)')
    ax.set_aspect('equal')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 10-12. 总结
    ax = fig.add_subplot(gs[3, :])
    ax.axis('off')
    
    # 找最大的每周期旋转（取绝对值）
    max_dpc = max(abs(r[4]) for r in results_f if abs(r[4]) > 0.1)
    best_freq = None
    for r in results_f:
        if abs(r[4]) == max_dpc:
            best_freq = r[0]
            break
    
    # 从 10m 落下的总旋转
    delta_10m = results_h[-1][2] if len(results_h) >= 5 else 0
    cycles_10m = results_h[-1][3] / (results_h[-1][2]/results_h[-1][2]) if results_h[-1][2] != 0 else 0
    
    summary = f"""
    Gravity Fall Righting Simulation — Key Findings
    
    Setup: 3D quadruped, upside-down (roll=180°), paddle gait control
    
    1. Baseline (h=3m, f=3Hz):
       • Free fall: {roll_impact_free - roll_initial:+.1f}° (essentially no rotation)
       • Paddle control: {roll_impact_ctrl - roll_initial:+.1f}° net rotation
       • Fall time: ~{t_impact_ctrl:.2f}s (theory: {fall_theory:.2f}s)
    
    2. Effect of height (3Hz):
       • 2m:  {results_h[0][2]:+.1f}° ({results_h[0][3]:+.1f}°/cycle)
       • 5m:  {results_h[2][2]:+.1f}° ({results_h[2][3]:+.1f}°/cycle)
       • 10m: {results_h[-1][2]:+.1f}° ({results_h[-1][3]:+.1f}°/cycle)
    
    3. Effect of frequency (h=5m):
       • Best: {best_freq:.0f}Hz gives {max_dpc:.1f}°/cycle
       • High freq (>5Hz): tracking degrades, rotation drops
    
    4. Can it right from 180°?
       • Current best: ~{max(abs(r[2]) for r in results_h):.0f}° from 10m
       • Need: 180° for full righting → NO, not even close
       • Would need ~{int(180/max_dpc)} cycles at best efficiency
       • At 3Hz that would take ~{180/max_dpc/3:.1f}s → from ~{0.5*9.81*(180/max_dpc/3)**2:.0f}m height!
    
    5. Interpretation:
       • Rigid quadruped with 12 DOF has limited control authority
       • Real cats have flexible spines (extra DOF) and much faster reflexes
       • Mini Cheetah paper reports successful righting with DDP optimization
       • Our open-loop paddle gait is suboptimal → trajectory optimization could help
    """
    
    ax.text(0.03, 0.5, summary, fontsize=9, va='center',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.savefig(os.path.join(RESULTS_DIR, "08_gravity_fall.png"), dpi=150)
    print("  ✓ 图表已保存")
    
    print("\n" + "=" * 70)
    print("重力下落仿真完成！")
    print("=" * 70)
    print(f"  • 从 3m 落下，3Hz paddle 只能转约 {abs(roll_impact_ctrl - roll_initial):.1f}°")
    print(f"  • 从 10m 落下也只能转 {max(abs(r[2]) for r in results_h):.0f}° 左右")
    print(f"  • 刚性四足的控制权限有限——真实猫的脊椎很重要")
    print(f"  • 接下来可以试试 Mini Cheetah 的优化轨迹！")
