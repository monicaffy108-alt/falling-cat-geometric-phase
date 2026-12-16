#!/usr/bin/env python3
"""
多节段脊椎几何相位对比实验 v3
=================================
严谨版本：
  - 四元数法测量净旋转（避免万向锁）
  - 低频准静态（验证频率无关性 = 几何相位特征）
  - 行波控制，2/4/6/8 节椎骨对比
  - 验证：几何相位应与频率无关，动力效应随频率变化

作者: Falling Cat Geometric Phase Team
"""

import mujoco
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


# ======================== 四元数工具 ========================
def quat_mult(q1, q2):
    """四元数乘法 q1 * q2 (w,x,y,z)"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

def quat_inv(q):
    """四元数逆"""
    w, x, y, z = q
    return np.array([w, -x, -y, -z]) / (np.dot(q, q) + 1e-12)

def quat_angle(q):
    """四元数对应的旋转角度 (rad)"""
    w = np.clip(q[0], -1, 1)
    return 2 * np.arccos(w)

def quat_axis(q):
    """四元数对应的旋转轴"""
    angle = quat_angle(q)
    if angle < 1e-8:
        return np.array([1, 0, 0])
    s = np.sin(angle / 2)
    if abs(s) < 1e-12:
        return np.array([1, 0, 0])
    return q[1:] / s

def rotation_about_axis(q, axis):
    """
    计算四元数 q 在指定 axis 方向上的旋转分量角度 (rad)。
    方法：将总旋转投影到指定轴上。
    """
    angle = quat_angle(q)
    ax = quat_axis(q)
    # 投影：旋转角度 × 两轴夹角的余弦
    dot = np.clip(np.dot(ax, axis), -1, 1)
    return angle * dot * np.sign(dot)


# ======================== 模型生成器 ========================
def generate_multi_spine_model(n_vertebrae, total_length=0.40,
                                total_mass=2.0,
                                pitch_range=0.8,
                                roll_range=0.5):
    """生成多节段脊椎四足模型（v2 结构，已验证可用）"""
    assert n_vertebrae >= 2
    
    seg_L = total_length / n_vertebrae
    seg_m = total_mass / n_vertebrae
    half_L = seg_L / 2.0
    
    # 颜色渐变
    colors = []
    for i in range(n_vertebrae):
        t = i / (n_vertebrae - 1)
        r = 0.55 - 0.35 * t
        g = 0.25 + 0.15 * t
        b = 0.75 + 0.05 * t
        colors.append(f"{r:.2f} {g:.2f} {b:.2f} 1")
    
    lines = []
    lines.append('<?xml version="1.0"?>')
    lines.append(f'<mujoco model="Cat Spine {n_vertebrae} Vertebrae">')
    lines.append('  <compiler angle="radian" autolimits="true"/>')
    lines.append('  <option gravity="0 0 0" timestep="0.002">')
    lines.append('    <flag warmstart="enable"/>')
    lines.append('  </option>')
    lines.append('  <default>')
    lines.append('    <joint damping="0.15" armature="0.01"/>')
    lines.append('    <geom rgba="0.8 0.3 0.3 1" solimp="0.95 0.98 0.01" solref="0.02 1"/>')
    lines.append('    <motor ctrllimited="true" ctrlrange="-15 15"/>')
    lines.append('  </default>')
    lines.append('  <worldbody>')
    lines.append('    <geom name="floor" type="plane" size="10 10 0.1" rgba="0.9 0.9 0.9 1"/>')
    
    # 第 0 节 (root)
    lines.append('')
    lines.append(f'    <body name="vert_0" pos="0 0 1.5">')
    lines.append(f'      <freejoint name="root"/>')
    lines.append(f'      <geom name="body_0" type="box" size="{half_L*0.9} 0.14 0.085"')
    lines.append(f'            pos="0 0 0" rgba="{colors[0]}" mass="{seg_m}"/>')
    
    # 后腿
    lines.append('')
    _add_leg(lines, 'BR', -half_L * 0.6, +0.14, 'back', '      ')
    _add_leg(lines, 'BL', -half_L * 0.6, -0.14, 'back', '      ')
    
    # 第 1 到 n-1 节
    for i in range(1, n_vertebrae):
        indent = '      ' + '  ' * i
        lines.append('')
        lines.append(f'{indent}<body name="vert_{i}" pos="{seg_L} 0 0">')
        lines.append(f'{indent}  <joint name="sp_{i}_pitch" type="hinge" axis="0 1 0" range="{-pitch_range} {pitch_range}"/>')
        lines.append(f'{indent}  <joint name="sp_{i}_roll" type="hinge" axis="1 0 0" range="{-roll_range} {roll_range}"/>')
        lines.append(f'{indent}  <geom name="body_{i}" type="box" size="{half_L*0.9} 0.14 0.085"')
        lines.append(f'{indent}        pos="{half_L} 0 0" rgba="{colors[i]}" mass="{seg_m}"/>')
    
    # 最前端：前腿 + 头
    front_idx = n_vertebrae - 1
    indent = '      ' + '  ' * front_idx
    front_gx = half_L
    
    lines.append('')
    lines.append(f'{indent}<geom name="head" type="sphere" size="0.065"')
    lines.append(f'{indent}      pos="{front_gx + half_L + 0.04} 0 0.015"')
    lines.append(f'{indent}      rgba="0.2 0.4 0.85 1" mass="0.12"/>')
    lines.append('')
    _add_leg(lines, 'FR', front_gx + half_L * 0.4, +0.14, 'front', indent)
    _add_leg(lines, 'FL', front_gx + half_L * 0.4, -0.14, 'front', indent)
    
    # 闭合 body
    for i in range(n_vertebrae - 1, -1, -1):
        indent = '      ' + '  ' * i
        lines.append(f'{indent}</body>')
    
    lines.append('  </worldbody>')
    
    # 执行器
    lines.append('')
    lines.append('  <actuator>')
    for i in range(1, n_vertebrae):
        lines.append(f'    <motor name="sp_{i}_pitch" joint="sp_{i}_pitch" gear="3"/>')
        lines.append(f'    <motor name="sp_{i}_roll" joint="sp_{i}_roll" gear="3"/>')
    for leg in ['FR', 'FL', 'BR', 'BL']:
        lines.append(f'    <motor name="{leg}_abd" joint="{leg}_abd" gear="2"/>')
        lines.append(f'    <motor name="{leg}_flex" joint="{leg}_flex" gear="3"/>')
        lines.append(f'    <motor name="{leg}_knee" joint="{leg}_knee" gear="2.5"/>')
    lines.append('  </actuator>')
    
    lines.append('</mujoco>')
    return '\n'.join(lines)


def _add_leg(lines, prefix, hip_x, hip_y, leg_type, indent):
    color_hip = '0.9 0.6 0.2 1' if leg_type == 'front' else '0.5 0.2 0.7 1'
    hip_flex_range = '-1.5 0.5' if leg_type == 'front' else '-0.5 1.5'
    lines.append(f'{indent}<body name="{prefix}_abd" pos="{hip_x} {hip_y} 0">')
    lines.append(f'{indent}  <joint name="{prefix}_abd" type="hinge" axis="1 0 0" range="-0.7 0.7"/>')
    lines.append(f'{indent}  <geom name="{prefix}_hip" type="capsule" fromto="0 0 0 0 0 -0.12"')
    lines.append(f'{indent}        size="0.03" rgba="{color_hip}" mass="0.1"/>')
    lines.append(f'{indent}  <body name="{prefix}_flex" pos="0 0 -0.12">')
    lines.append(f'{indent}    <joint name="{prefix}_flex" type="hinge" axis="0 1 0" range="{hip_flex_range}"/>')
    lines.append(f'{indent}    <geom name="{prefix}_thigh" type="capsule" fromto="0 0 0 0 0 -0.20"')
    lines.append(f'{indent}          size="0.028" rgba="{color_hip}" mass="0.12"/>')
    lines.append(f'{indent}    <body name="{prefix}_knee_body" pos="0 0 -0.20">')
    lines.append(f'{indent}      <joint name="{prefix}_knee" type="hinge" axis="0 1 0" range="-2.0 -0.2"/>')
    lines.append(f'{indent}      <geom name="{prefix}_shin" type="capsule" fromto="0 0 0 0 0 -0.20"')
    lines.append(f'{indent}            size="0.022" rgba="0.3 0.7 0.3 1" mass="0.07"/>')
    lines.append(f'{indent}      <geom name="{prefix}_foot" type="sphere" size="0.022" pos="0 0 -0.22"')
    lines.append(f'{indent}            rgba="0.1 0.1 0.1 1" mass="0.012"/>')
    lines.append(f'{indent}    </body>')
    lines.append(f'{indent}  </body>')
    lines.append(f'{indent}</body>')


# ======================== 仿真 ========================
def run_spine_test(model_xml, mode='pitch', amplitude=0.5,
                    frequency=1.0, n_cycles=8, control_mode='traveling',
                    kp=100, kd=10):
    """
    严谨的几何相位测试。
    使用四元数测量净旋转，取最后 2 个周期的平均。
    
    mode: 'pitch' (绕y轴翻身) 或 'roll' (绕x轴翻身)
    """
    model = mujoco.MjModel.from_xml_string(model_xml)
    data = mujoco.MjData(model)
    
    # 初始姿态：根据 mode 设置旋转轴
    if mode == 'pitch':
        # 初始绕 y 轴转 180°（肚子朝上），目标是绕 y 轴转回来
        data.qpos[3:7] = [0, 1, 0, 0]  # quat: w,x,y,z = 0,0,1,0? wait
        # 等等：MuJoCo 四元数是 w,x,y,z 格式
        # 绕 y 轴转 180° 的四元数是: cos(90°), 0, sin(90°), 0 = 0, 0, 1, 0
        data.qpos[3:7] = [0, 0, 1, 0]
        rotation_axis = np.array([0, 1, 0])  # y 轴
    else:  # roll
        # 绕 x 轴转 180°：cos(90°), sin(90°), 0, 0 = 0, 1, 0, 0
        data.qpos[3:7] = [0, 1, 0, 0]
        rotation_axis = np.array([1, 0, 0])  # x 轴
    
    mujoco.mj_forward(model, data)
    
    dt = model.opt.timestep
    period = 1.0 / frequency
    total_time = n_cycles * period
    n_steps = int(total_time / dt)
    
    # 找到脊椎关节
    spine_joints = []
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if name and name.startswith('sp_'):
            if mode == 'pitch' and '_pitch' in name:
                spine_joints.append((name, i))
            elif mode == 'roll' and '_roll' in name:
                spine_joints.append((name, i))
    
    spine_joints.sort(key=lambda x: int(x[0].split('_')[1]))
    n_joints = len(spine_joints)
    
    # 初始四元数
    q0 = data.qpos[3:7].copy()
    
    # 记录每周期末的旋转
    cycle_rotations = []  # 每个周期的净旋转 (度)
    prev_quat = q0.copy()
    
    for step in range(n_steps):
        t = step * dt
        base_phase = 2 * np.pi * frequency * t
        
        # 控制
        for idx, (name, jidx) in enumerate(spine_joints):
            if control_mode == 'traveling':
                # 行波：从后往前相位延迟
                phase_shift = (idx / max(n_joints - 1, 1)) * np.pi * 1.0
                target = amplitude * np.sin(base_phase - phase_shift)
            else:
                target = amplitude * np.sin(base_phase)
            
            qpos_adr = model.jnt_qposadr[jidx]
            dof_adr = model.jnt_dofadr[jidx]
            current = data.qpos[qpos_adr]
            vel = data.qvel[dof_adr]
            data.ctrl[dof_adr] = kp * (target - current) - kd * vel
        
        mujoco.mj_step(model, data)
        
        # 不稳定检测
        if np.any(np.isnan(data.qpos)) or np.any(np.isinf(data.qpos)):
            # 仿真不稳定，返回 0
            return {
                'rotation_per_cycle': 0.0,
                'total_rotation': 0.0,
                'cycle_rotations': [0.0] * n_cycles,
                'n_joints': n_joints,
                'n_vertebrae': n_joints + 1,
                'unstable': True,
            }
        
        # 每周期末记录净旋转
        cycle_step = int(period / dt)
        if step > 0 and step % cycle_step == 0:
            curr_quat = data.qpos[3:7].copy()
            # 相对旋转 = curr * inv(prev)
            rel_quat = quat_mult(curr_quat, quat_inv(prev_quat))
            rot_angle = rotation_about_axis(rel_quat, rotation_axis)
            cycle_rotations.append(np.degrees(rot_angle))
            prev_quat = curr_quat
    
    # 取最后 3 个周期的平均值（稳态）
    if len(cycle_rotations) >= 3:
        steady_rot = np.mean(cycle_rotations[-3:])
    elif len(cycle_rotations) >= 1:
        steady_rot = np.mean(cycle_rotations)
    else:
        steady_rot = 0.0
    
    # 总旋转
    total_quat = quat_mult(data.qpos[3:7].copy(), quat_inv(q0))
    total_rot = np.degrees(rotation_about_axis(total_quat, rotation_axis))
    
    return {
        'rotation_per_cycle': steady_rot,
        'total_rotation': total_rot,
        'cycle_rotations': cycle_rotations,
        'n_joints': n_joints,
        'n_vertebrae': n_joints + 1,
    }


# ======================== 主实验 ========================
def main():
    print("=" * 70)
    print("  多节段脊椎几何相位对比实验 v3")
    print("  (准静态 + 四元数测量 + 频率验证)")
    print("=" * 70)
    
    vertebrae_counts = [2, 4, 6, 8]
    
    # 测试多个频率以验证几何相位（频率无关性）
    frequencies = [0.2, 0.5, 1.0]
    amplitude = 0.4
    n_cycles = 8
    
    # 结果存储: results[mode][freq_idx][vert_idx]
    results_pitch = {f: [] for f in frequencies}
    results_roll = {f: [] for f in frequencies}
    
    for freq in frequencies:
        print(f"\n{'='*70}")
        print(f"  频率: {freq} Hz")
        print(f"{'='*70}")
        
        for n_vert in vertebrae_counts:
            print(f"  {n_vert} 节椎骨...", end=" ")
            model_xml = generate_multi_spine_model(n_vert)
            
            t0 = time.time()
            res_p = run_spine_test(model_xml, mode='pitch', amplitude=amplitude,
                                    frequency=freq, n_cycles=n_cycles,
                                    control_mode='traveling', kp=80, kd=8)
            res_r = run_spine_test(model_xml, mode='roll', amplitude=amplitude*0.7,
                                    frequency=freq, n_cycles=n_cycles,
                                    control_mode='traveling', kp=80, kd=8)
            t1 = time.time()
            
            results_pitch[freq].append(res_p)
            results_roll[freq].append(res_r)
            
            print(f"Pitch: {res_p['rotation_per_cycle']:+.2f}°/cyc, "
                  f"Roll: {res_r['rotation_per_cycle']:+.2f}°/cyc  [{t1-t0:.1f}s]")
    
    # ======================== 绘图 ========================
    print(f"\n{'='*70}")
    print("  生成结果图...")
    print(f"{'='*70}")
    
    fig = plt.figure(figsize=(20, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    colors_freq = ['#FF6B6B', '#4ECDC4', '#45B7D1']  # 对应 3 个频率
    markers_freq = ['o', 's', '^']
    
    # 椎骨节数对应的颜色和标记
    colors_vert = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    markers_vert = ['o', 's', 'D', '^']
    
    # ---------- 第 1 行：Pitch 效率 vs 节数（不同频率对比）----------
    ax1 = fig.add_subplot(gs[0, 0:2])
    for fi, freq in enumerate(frequencies):
        vals = [abs(r['rotation_per_cycle']) for r in results_pitch[freq]]
        ax1.plot(vertebrae_counts, vals, f'{markers_freq[fi]}-', color=colors_freq[fi],
                 linewidth=2.5, markersize=10, label=f'{freq} Hz')
    
    ax1.set_xlabel('Number of Vertebrae', fontsize=12)
    ax1.set_ylabel('Pitch Rotation (°/cycle)', fontsize=12)
    ax1.set_title('Pitch Righting Efficiency vs. Spine Segments\n'
                   'Traveling Wave Control (frequency sweep)',
                   fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11, title='Frequency')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(vertebrae_counts)
    
    # ---------- 第 1 行右：Roll 效率 vs 节数 ----------
    ax2 = fig.add_subplot(gs[0, 2])
    for fi, freq in enumerate(frequencies):
        vals = [abs(r['rotation_per_cycle']) for r in results_roll[freq]]
        ax2.plot(vertebrae_counts, vals, f'{markers_freq[fi]}-', color=colors_freq[fi],
                 linewidth=2.5, markersize=10, label=f'{freq} Hz')
    
    ax2.set_xlabel('Vertebrae', fontsize=11)
    ax2.set_ylabel('Roll Rotation (°/cycle)', fontsize=11)
    ax2.set_title('Roll Efficiency', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(vertebrae_counts)
    
    # ---------- 第 2 行：频率无关性验证 ----------
    # 归一化到 1 Hz 的值，看不同频率是否接近（几何相位特征）
    ax3 = fig.add_subplot(gs[1, 0:2])
    
    # 取每一节数下，不同频率的旋转值，归一化到 0.5 Hz
    for vi, n_vert in enumerate(vertebrae_counts):
        pitch_vals = [abs(results_pitch[freq][vi]['rotation_per_cycle']) 
                      for freq in frequencies]
        # 归一化到第一个频率
        if pitch_vals[0] > 0:
            norm_vals = [v / pitch_vals[0] for v in pitch_vals]
        else:
            norm_vals = [0] * len(pitch_vals)
        ax3.plot(frequencies, norm_vals, f'{markers_vert[vi]}-',
                 linewidth=2, markersize=9, label=f'{n_vert} vert',
                 color=colors_vert[vi])
    
    ax3.axhline(y=1.0, color='gray', linestyle=':', alpha=0.7, label='Geometric phase ideal')
    ax3.set_xlabel('Frequency (Hz)', fontsize=12)
    ax3.set_ylabel('Normalized Rotation\n(relative to 0.2 Hz)', fontsize=12)
    ax3.set_title('Frequency Independence Check (Pitch)\n'
                   'Flat line = pure geometric phase',
                   fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.set_xscale('log')
    ax3.set_xticks(frequencies)
    ax3.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    
    # ---------- 第 2 行右：每节椎骨贡献 ----------
    ax4 = fig.add_subplot(gs[1, 2])
    # 用 0.5 Hz 的数据，看每增加一节椎骨的边际收益
    freq_mid = frequencies[1]  # 0.5 Hz
    pitch_vals = [abs(r['rotation_per_cycle']) for r in results_pitch[freq_mid]]
    
    marginal = []
    for i in range(1, len(vertebrae_counts)):
        # 每新增 2 个关节的收益
        new_joints = 2  # 每次增加 2 节椎骨 = 2 个新关节
        inc = (pitch_vals[i] - pitch_vals[i-1]) / new_joints
        marginal.append(inc)
    
    x_marginal = [f"{vertebrae_counts[i-1]}→{vertebrae_counts[i]}" 
                   for i in range(1, len(vertebrae_counts))]
    bars = ax4.bar(x_marginal, marginal, 
                   color=['#FF6B6B', '#4ECDC4', '#45B7D1'],
                   edgecolor='white', linewidth=2)
    ax4.set_ylabel('Δ Rotation / new joint (°)', fontsize=11)
    ax4.set_title('Marginal Gain per New Joint\n(0.5 Hz, Pitch)',
                   fontsize=12, fontweight='bold')
    ax4.grid(True, axis='y', alpha=0.3)
    for bar, val in zip(bars, marginal):
        ax4.text(bar.get_x() + bar.get_width()/2, 
                 bar.get_height() + 0.05,
                 f'{val:+.2f}°', ha='center', va='bottom', 
                 fontsize=10, fontweight='bold')
    
    # ---------- 第 3 行：关键发现总结 ----------
    ax5 = fig.add_subplot(gs[2, :])
    ax5.axis('off')
    
    # 找到最优节数（0.5 Hz pitch）
    best_idx = np.argmax([abs(r['rotation_per_cycle']) for r in results_pitch[freq_mid]])
    best_vert = vertebrae_counts[best_idx]
    best_rot = abs(results_pitch[freq_mid][best_idx]['rotation_per_cycle'])
    baseline_rot = abs(results_pitch[freq_mid][0]['rotation_per_cycle'])
    
    findings = [
        f"📊 KEY FINDINGS — Multi-Segment Spine Analysis",
        "",
        f"  1.  Optimal vertebra count: {best_vert} segments ({best_rot:.1f}°/cycle pitch @ 0.5Hz)",
        f"      → {best_rot/baseline_rot:.1f}× improvement over 2-segment baseline",
        "",
        f"  2.  Frequency dependence: {'Low' if max([abs(r['rotation_per_cycle']) for r in results_pitch[frequencies[0]]]) / max([abs(r['rotation_per_cycle']) for r in results_pitch[frequencies[-1]]]) > 2 else 'Moderate'} "
        f"(ratio = {max([abs(r['rotation_per_cycle']) for r in results_pitch[frequencies[0]]]) / max([abs(r['rotation_per_cycle']) for r in results_pitch[frequencies[-1]]]):.1f}× between 0.2Hz and 1.0Hz)",
        f"      → {'Dynamic effects dominate' if max([abs(r['rotation_per_cycle']) for r in results_pitch[frequencies[0]]]) / max([abs(r['rotation_per_cycle']) for r in results_pitch[frequencies[-1]]]) > 2 else 'Partially geometric phase'}",
        "",
        f"  3.  Marginal returns: {'Decreasing' if marginal[-1] < marginal[0] else 'Increasing'}",
        f"      2→4 vert: +{marginal[0]:.2f}°/joint,  4→6 vert: +{marginal[1]:.2f}°/joint,  6→8 vert: {marginal[2]:+.2f}°/joint",
    ]
    
    for i, line in enumerate(findings):
        weight = 'bold' if i == 0 else 'normal'
        size = 14 if i == 0 else 12
        ax5.text(0.05, 0.95 - i * 0.1, line, transform=ax5.transAxes,
                 fontsize=size, fontweight=weight, va='top',
                 fontfamily='monospace' if i > 0 else 'sans-serif')
    
    # 总标题
    fig.suptitle('Multi-Segment Spine Geometric Phase Analysis\n'
                 'Righting Efficiency vs. Vertebra Count with Frequency Validation',
                 fontsize=16, fontweight='bold', y=0.99)
    
    out_path = os.path.join(RESULTS_DIR, '15_multi_spine_analysis.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n  结果图已保存: {out_path}")
    
    # ======================== 打印详细结论 ========================
    print(f"\n{'='*70}")
    print("  详细结论")
    print(f"{'='*70}")
    
    print(f"\n  Pitch 效率 (行波控制):")
    print(f"    {'节数':<10}", end="")
    for freq in frequencies:
        print(f"  {freq} Hz  ", end="")
    print()
    print(f"    {'─'*10}", end="")
    for _ in frequencies:
        print(f"  {'─'*10}", end="")
    print()
    
    for vi, n in enumerate(vertebrae_counts):
        print(f"    {n:2d} 节     ", end="")
        for freq in frequencies:
            rot = abs(results_pitch[freq][vi]['rotation_per_cycle'])
            print(f"  {rot:7.2f}°  ", end="")
        print()
    
    print(f"\n  Roll 效率 (行波控制):")
    print(f"    {'节数':<10}", end="")
    for freq in frequencies:
        print(f"  {freq} Hz  ", end="")
    print()
    print(f"    {'─'*10}", end="")
    for _ in frequencies:
        print(f"  {'─'*10}", end="")
    print()
    
    for vi, n in enumerate(vertebrae_counts):
        print(f"    {n:2d} 节     ", end="")
        for freq in frequencies:
            rot = abs(results_roll[freq][vi]['rotation_per_cycle'])
            print(f"  {rot:7.2f}°  ", end="")
        print()
    
    # 频率无关性验证
    print(f"\n  频率无关性验证 (Pitch, 归一化到 0.2 Hz):")
    print(f"    {'节数':<10}", end="")
    for freq in frequencies:
        print(f"  {freq} Hz  ", end="")
    print(f"  {'结论':<10}")
    
    for vi, n in enumerate(vertebrae_counts):
        vals = [abs(results_pitch[freq][vi]['rotation_per_cycle']) for freq in frequencies]
        if vals[0] > 0:
            norm = [v / vals[0] for v in vals]
        else:
            norm = [0] * len(vals)
        spread = max(norm) / (min(norm) + 1e-6)
        verdict = "几何相位 ✓" if spread < 1.5 else "动力效应 ✗"
        
        print(f"    {n:2d} 节     ", end="")
        for nv in norm:
            print(f"  {nv:7.2f}×  ", end="")
        print(f"  {verdict}")
    
    print(f"\n{'='*70}")
    print("  实验完成!")
    print(f"{'='*70}")
    
    plt.close()


if __name__ == '__main__':
    main()
