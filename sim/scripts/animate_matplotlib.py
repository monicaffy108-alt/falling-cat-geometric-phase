"""
animate_matplotlib.py — 用 matplotlib 做实时动画（更可靠，不需要 GLFW）

用法：
    cd sim/scripts
    python animate_matplotlib.py
    
会弹出一个 matplotlib 窗口，实时显示机器人翻身过程。
"""

import mujoco
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os

# ============================================================
# 路径设置
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "planar_quadruped_2d.xml")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 辅助函数
# ============================================================
def quat_to_pitch(quat):
    w, x, y, z = quat
    sin_pitch = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    return np.arcsin(sin_pitch)


def get_body_pos(model, data, body_name):
    """获取 body 的世界坐标 (x, z)"""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    pos = data.xpos[body_id]
    return pos[0], pos[2]  # x, z


# ============================================================
# 运行仿真（离线模式，先算完再画）
# ============================================================
def run_simulation(amplitude=0.8, frequency=3.0, sim_time=1.2,
                   initial_pitch=-np.pi/2, pd_kp=30, pd_kd=1.0):
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    
    # 初始状态
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 2.0
    data.qpos[3] = np.cos(initial_pitch / 2)
    data.qpos[5] = np.sin(initial_pitch / 2)
    
    base_fh, base_fk = -0.3, -0.8
    base_bh, base_bk = 0.3, -0.8
    data.qpos[7] = base_fh
    data.qpos[8] = base_fk
    data.qpos[9] = base_bh
    data.qpos[10] = base_bk
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    
    n_steps = int(sim_time / model.opt.timestep)
    
    body_names = ['torso', 'front_hip', 'front_knee', 'front_foot',
                  'back_hip', 'back_knee', 'back_foot']
    
    record = {
        'time': np.zeros(n_steps),
        'pitch': np.zeros(n_steps),
        'z': np.zeros(n_steps),
        's1': np.zeros(n_steps),
        's2': np.zeros(n_steps),
        'pos': {name: np.zeros((n_steps, 2)) for name in body_names},
    }
    
    omega = 2 * np.pi * frequency
    
    for step in range(n_steps):
        t = data.time
        s1 = amplitude * np.sin(omega * t)
        s2 = amplitude * np.sin(omega * t + np.pi/2)
        
        fh_target = base_fh + s1
        fk_target = base_fk + s1 * 0.8
        bh_target = base_bh - s2
        bk_target = base_bk + s2 * 0.8
        
        data.ctrl[0] = pd_kp * (fh_target - data.qpos[7]) - pd_kd * data.qvel[6]
        data.ctrl[1] = pd_kp * (fk_target - data.qpos[8]) - pd_kd * data.qvel[7]
        data.ctrl[2] = pd_kp * (bh_target - data.qpos[9]) - pd_kd * data.qvel[8]
        data.ctrl[3] = pd_kp * (bk_target - data.qpos[10]) - pd_kd * data.qvel[9]
        
        mujoco.mj_step(model, data)
        
        record['time'][step] = t
        record['pitch'][step] = quat_to_pitch(data.qpos[3:7])
        record['z'][step] = data.qpos[2]
        record['s1'][step] = s1
        record['s2'][step] = s2
        
        for name in body_names:
            x, z = get_body_pos(model, data, name)
            record['pos'][name][step, 0] = x
            record['pos'][name][step, 1] = z
    
    record['body_names'] = body_names
    return record


# ============================================================
# 绘制机器人
# ============================================================
def draw_robot(ax, record, frame):
    """绘制机器人侧视图"""
    pos = record['pos']
    pitch = record['pitch'][frame]
    
    # 躯干（矩形）
    tx, tz = pos['torso'][frame]
    half_w, half_h = 0.2, 0.075
    
    corners = np.array([
        [ half_w,  half_h],
        [ half_w, -half_h],
        [-half_w, -half_h],
        [-half_w,  half_h],
    ])
    rot = np.array([
        [np.cos(pitch), -np.sin(pitch)],
        [np.sin(pitch),  np.cos(pitch)],
    ])
    corners_rot = corners @ rot.T + np.array([tx, tz])
    
    torso = plt.Polygon(corners_rot, facecolor='#4a90d9', 
                        edgecolor='#2c5aa0', linewidth=2)
    ax.add_patch(torso)
    
    # 前腿
    fh = pos['front_hip'][frame]
    fk = pos['front_knee'][frame]
    ff = pos['front_foot'][frame]
    ax.plot([fh[0], fk[0]], [fh[1], fk[1]], color='#e67e22', linewidth=5, solid_capstyle='round')
    ax.plot([fk[0], ff[0]], [fk[1], ff[1]], color='#f39c12', linewidth=5, solid_capstyle='round')
    ax.plot(ff[0], ff[1], 'ko', markersize=8)
    
    # 后腿
    bh = pos['back_hip'][frame]
    bk = pos['back_knee'][frame]
    bf = pos['back_foot'][frame]
    ax.plot([bh[0], bk[0]], [bh[1], bk[1]], color='#27ae60', linewidth=5, solid_capstyle='round')
    ax.plot([bk[0], bf[0]], [bk[1], bf[1]], color='#2ecc71', linewidth=5, solid_capstyle='round')
    ax.plot(bf[0], bf[1], 'ko', markersize=8)
    
    # 关节点
    ax.plot(fh[0], fh[1], 'wo', markersize=6, markeredgecolor='black')
    ax.plot(bh[0], bh[1], 'wo', markersize=6, markeredgecolor='black')
    ax.plot(fk[0], fk[1], 'wo', markersize=5, markeredgecolor='black')
    ax.plot(bk[0], bk[1], 'wo', markersize=5, markeredgecolor='black')


# ============================================================
# 主程序：交互式动画
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("机器人翻身动画（matplotlib）")
    print("=" * 50)
    print("\n运行仿真...")
    
    record = run_simulation(amplitude=0.8, frequency=3.0, sim_time=1.2)
    
    print(f"  初始 pitch: {np.degrees(record['pitch'][0]):.1f}°")
    print(f"  最终 pitch: {np.degrees(record['pitch'][-1]):.1f}°")
    print(f"  旋转量: {np.degrees(record['pitch'][-1] - record['pitch'][0]):.1f}°")
    
    print("\n生成动画窗口...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                     gridspec_kw={'width_ratios': [2, 1]})
    plt.suptitle('Falling Cat Robot — Geometric Phase Demo', fontsize=14, fontweight='bold')
    
    # 左图：机器人
    ax = ax1
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(0, 2.5)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)', fontsize=11)
    ax.set_ylabel('Z (m)', fontsize=11)
    ax.set_title('Robot View (Side)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='#666', linewidth=2)
    ax.fill_between([-1.5, 1.5], 0, -0.15, color='#a8d5a2', alpha=0.6)
    
    pitch_text = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                          fontsize=12, fontweight='bold', verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))
    time_text = ax.text(0.02, 0.88, '', transform=ax.transAxes,
                         fontsize=10, verticalalignment='top')
    
    # 右图：pitch 曲线
    ax2.plot(record['time'], np.degrees(record['pitch']), 'b-', linewidth=1, alpha=0.3)
    line_prog, = ax2.plot([], [], 'b-', linewidth=2.5)
    marker, = ax2.plot([], [], 'ro', markersize=10, markeredgecolor='white')
    ax2.set_xlabel('Time (s)', fontsize=11)
    ax2.set_ylabel('Pitch angle (deg)', fontsize=11)
    ax2.set_title('Pitch vs Time', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.7, label='Upright')
    ax2.legend()
    ax2.set_xlim(record['time'][0], record['time'][-1])
    ax2.set_ylim(-100, 10)
    
    plt.tight_layout()
    
    # 动画参数
    n_frames = 120
    total = len(record['time'])
    step = max(1, total // n_frames)
    frames = list(range(0, total, step))
    
    def init():
        pitch_text.set_text('')
        time_text.set_text('')
        line_prog.set_data([], [])
        marker.set_data([], [])
        return pitch_text, time_text, line_prog, marker
    
    def animate(i):
        # 清除旧的躯干/腿
        for patch in ax.patches[:-1]:  # 保留地面
            patch.remove()
        for line in ax.lines[:]:
            if line.get_linestyle() != '--':
                line.remove()
        
        frame_idx = frames[i]
        t = record['time'][frame_idx]
        pitch = record['pitch'][frame_idx]
        
        draw_robot(ax, record, frame_idx)
        
        pitch_text.set_text(f'Pitch: {np.degrees(pitch):.1f}°')
        time_text.set_text(f'Time: {t:.2f} s')
        
        line_prog.set_data(record['time'][:frame_idx], 
                           np.degrees(record['pitch'][:frame_idx]))
        marker.set_data([t], [np.degrees(pitch)])
        
        # 动态调整视角跟随机器人
        z_curr = record['z'][frame_idx]
        ax.set_ylim(max(-0.2, z_curr - 0.7), z_curr + 0.7)
        
        return pitch_text, time_text, line_prog, marker
    
    anim = FuncAnimation(fig, animate, init_func=init,
                         frames=len(frames), interval=40, blit=False, repeat=True)
    
    print("窗口已弹出！")
    print("  • 动画自动循环播放")
    print("  • 关闭窗口退出")
    
    plt.show()
    
    print("\n动画已结束")
