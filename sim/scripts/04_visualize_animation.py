"""
04_visualize_animation.py — 生成仿真动画（GIF）

生成机器人翻身过程的动画，保存为 GIF，可以直观看到：
- 机器人从 -90° 开始下落
- 腿部周期性运动
- 躯干逐渐转正

用法：
    python 04_visualize_animation.py
"""

import mujoco
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import os

# ============================================================
# 0. 路径设置
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "planar_quadruped_2d.xml")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 1. 辅助函数
# ============================================================
def quat_to_pitch(quat):
    w, x, y, z = quat
    sin_pitch = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    return np.arcsin(sin_pitch)


def get_body_world_pos(model, data, body_name):
    """获取 body 的世界坐标位置"""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    return data.xpos[body_id].copy()


# ============================================================
# 2. 运行一次完整仿真，记录所有 body 的位置
# ============================================================
def run_sim_with_recording(model_path, amplitude=0.8, frequency=3.0,
                           sim_time=1.2, initial_pitch=-np.pi/2,
                           pd_kp=30, pd_kd=1.0):
    """
    运行仿真，记录所有关键 body 的位置用于绘图。
    """
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # 初始状态
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 2.0  # z 高度
    # pitch = initial_pitch
    data.qpos[3] = np.cos(initial_pitch / 2)
    data.qpos[5] = np.sin(initial_pitch / 2)
    
    # 初始关节
    base_fh = -0.3
    base_fk = -0.8
    base_bh = 0.3
    base_bk = -0.8
    data.qpos[7] = base_fh
    data.qpos[8] = base_fk
    data.qpos[9] = base_bh
    data.qpos[10] = base_bk
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    
    n_steps = int(sim_time / model.opt.timestep)
    
    # 要记录的 body
    body_names = ['torso', 'front_hip', 'front_knee', 'front_foot',
                  'back_hip', 'back_knee', 'back_foot']
    
    record = {
        'time': np.zeros(n_steps),
        'pitch': np.zeros(n_steps),
        'z': np.zeros(n_steps),
        's1': np.zeros(n_steps),
        's2': np.zeros(n_steps),
        'body_pos': {name: np.zeros((n_steps, 3)) for name in body_names},
    }
    
    omega = 2 * np.pi * frequency
    
    for step in range(n_steps):
        t = data.time
        
        # 目标形状
        s1 = amplitude * np.sin(omega * t)
        s2 = amplitude * np.sin(omega * t + np.pi/2)
        
        fh_target = base_fh + s1
        fk_target = base_fk + s1 * 0.8
        bh_target = base_bh - s2
        bk_target = base_bk + s2 * 0.8
        
        # PD 控制
        data.ctrl[0] = pd_kp * (fh_target - data.qpos[7]) - pd_kd * data.qvel[6]
        data.ctrl[1] = pd_kp * (fk_target - data.qpos[8]) - pd_kd * data.qvel[7]
        data.ctrl[2] = pd_kp * (bh_target - data.qpos[9]) - pd_kd * data.qvel[8]
        data.ctrl[3] = pd_kp * (bk_target - data.qpos[10]) - pd_kd * data.qvel[9]
        
        mujoco.mj_step(model, data)
        
        # 记录
        record['time'][step] = t
        record['pitch'][step] = quat_to_pitch(data.qpos[3:7])
        record['z'][step] = data.qpos[2]
        record['s1'][step] = s1
        record['s2'][step] = s2
        
        for name in body_names:
            pos = get_body_world_pos(model, data, name)
            record['body_pos'][name][step, :] = pos
    
    record['body_names'] = body_names
    return record


# ============================================================
# 3. 绘制 2D 侧视图（X-Z 平面）
# ============================================================
def draw_robot_2d(ax, record, frame_idx, pitch=None):
    """在 X-Z 平面上绘制机器人的侧视图"""
    bp = record['body_pos']
    
    # 躯干：画一个矩形
    torso_pos = bp['torso'][frame_idx]
    if pitch is None:
        pitch = record['pitch'][frame_idx]
    
    # 躯干尺寸
    torso_half_w = 0.2  # x 方向半长
    torso_half_h = 0.075  # z 方向半高
    
    # 计算躯干四个角（考虑 pitch 旋转）
    corners_local = np.array([
        [torso_half_w,  torso_half_h],
        [torso_half_w, -torso_half_h],
        [-torso_half_w, -torso_half_h],
        [-torso_half_w,  torso_half_h],
    ])
    
    rot = np.array([
        [np.cos(pitch), -np.sin(pitch)],
        [np.sin(pitch),  np.cos(pitch)],
    ])
    
    corners_world = corners_local @ rot.T + np.array([torso_pos[0], torso_pos[2]])
    
    # 绘制躯干
    torso_patch = plt.Polygon(corners_world, facecolor='#4a90d9', 
                              edgecolor='#2c5aa0', linewidth=2, alpha=0.9)
    ax.add_patch(torso_patch)
    
    # 绘制腿（线段）
    # 前腿
    front_hip = bp['front_hip'][frame_idx]
    front_knee = bp['front_knee'][frame_idx]
    front_foot = bp['front_foot'][frame_idx]
    
    ax.plot([front_hip[0], front_knee[0]], [front_hip[2], front_knee[2]],
            color='#e67e22', linewidth=4, solid_capstyle='round')
    ax.plot([front_knee[0], front_foot[0]], [front_knee[2], front_foot[2]],
            color='#f39c12', linewidth=4, solid_capstyle='round')
    ax.plot(front_foot[0], front_foot[2], 'ko', markersize=6)
    
    # 后腿
    back_hip = bp['back_hip'][frame_idx]
    back_knee = bp['back_knee'][frame_idx]
    back_foot = bp['back_foot'][frame_idx]
    
    ax.plot([back_hip[0], back_knee[0]], [back_hip[2], back_knee[2]],
            color='#27ae60', linewidth=4, solid_capstyle='round')
    ax.plot([back_knee[0], back_foot[0]], [back_knee[2], back_foot[2]],
            color='#2ecc71', linewidth=4, solid_capstyle='round')
    ax.plot(back_foot[0], back_foot[2], 'ko', markersize=6)
    
    # 髋部关节点
    ax.plot(front_hip[0], front_hip[2], 'ko', markersize=5)
    ax.plot(back_hip[0], back_hip[2], 'ko', markersize=5)
    ax.plot(front_knee[0], front_knee[2], 'ko', markersize=4)
    ax.plot(back_knee[0], back_knee[2], 'ko', markersize=4)
    
    return torso_patch


# ============================================================
# 4. 生成动画
# ============================================================
def make_animation(record, output_path, title="Falling Cat Robot"):
    """生成 GIF 动画"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                     gridspec_kw={'width_ratios': [2, 1]})
    
    # --- 左图：机器人视图 ---
    ax = ax1
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(0, 2.5)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Z (m)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    # 地面
    ax.axhline(y=0, color='#888', linewidth=2)
    ax.fill_between([-1.5, 1.5], 0, -0.2, color='#a8d5a2', alpha=0.5)
    
    # 初始化绘图元素
    pitch_text = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                          fontsize=12, verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    time_text = ax.text(0.02, 0.90, '', transform=ax.transAxes,
                         fontsize=10, verticalalignment='top')
    
    # --- 右图：pitch 时间序列 ---
    ax2.plot(record['time'], np.degrees(record['pitch']), 'b-', linewidth=1.5, alpha=0.3)
    line, = ax2.plot([], [], 'r-', linewidth=2)
    marker, = ax2.plot([], [], 'ro', markersize=8)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Pitch (deg)')
    ax2.set_title('Pitch angle')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    ax2.set_xlim(record['time'][0], record['time'][-1])
    ax2.set_ylim(-100, 10)
    
    plt.tight_layout()
    
    # 动画帧数
    n_frames = 100
    total_steps = len(record['time'])
    frame_step = max(1, total_steps // n_frames)
    frames = list(range(0, total_steps, frame_step))
    
    def init():
        pitch_text.set_text('')
        time_text.set_text('')
        line.set_data([], [])
        marker.set_data([], [])
        return pitch_text, time_text, line, marker
    
    def animate(i):
        # 清除旧的躯干和腿
        for patch in ax.patches:
            patch.remove()
        
        frame_idx = frames[i]
        t = record['time'][frame_idx]
        pitch = record['pitch'][frame_idx]
        
        # 绘制机器人
        draw_robot_2d(ax, record, frame_idx, pitch)
        
        # 更新文本
        pitch_text.set_text(f'Pitch: {np.degrees(pitch):.1f}°')
        time_text.set_text(f'Time: {t:.2f}s')
        
        # 更新右图
        line.set_data(record['time'][:frame_idx], 
                      np.degrees(record['pitch'][:frame_idx]))
        marker.set_data([t], [np.degrees(pitch)])
        
        # 重新设置坐标轴范围（机器人下落时）
        z_center = record['z'][frame_idx]
        ax.set_ylim(max(0, z_center - 0.8), z_center + 0.8)
        
        return pitch_text, time_text, line, marker
    
    anim = FuncAnimation(fig, animate, init_func=init,
                         frames=len(frames), interval=50, blit=False)
    
    writer = PillowWriter(fps=20)
    anim.save(output_path, writer=writer, dpi=100)
    plt.close()
    
    print(f"动画已保存: {output_path}")
    print(f"  总帧数: {len(frames)}")
    print(f"  FPS: 20")
    print(f"  时长: {len(frames)/20:.1f}s")


# ============================================================
# 5. 主程序
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("生成仿真动画")
    print("=" * 60)
    
    print("\n▶ 运行仿真（受控翻身）...")
    record = run_sim_with_recording(
        MODEL_PATH,
        amplitude=0.8,
        frequency=3.0,
        sim_time=1.2,
        initial_pitch=-np.pi/2,
        pd_kp=30,
        pd_kd=1.0,
    )
    
    print(f"  初始 pitch: {np.degrees(record['pitch'][0]):.1f}°")
    print(f"  最终 pitch: {np.degrees(record['pitch'][-1]):.1f}°")
    print(f"  旋转量: {np.degrees(record['pitch'][-1] - record['pitch'][0]):.1f}°")
    print(f"  最终高度: {record['z'][-1]:.3f} m")
    
    print("\n▶ 生成 GIF 动画...")
    gif_path = os.path.join(RESULTS_DIR, "04_righting_animation.gif")
    make_animation(record, gif_path, title="Robot Righting (Geometric Phase)")
    
    # 额外生成一张静态示意图（起始/中间/结束 三帧对比）
    print("\n▶ 生成三帧对比图...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    n = len(record['time'])
    key_frames = [0, n // 3, n - 1]
    labels = ['Start (t=0)', 'Middle', 'End']
    
    for ax, fidx, label in zip(axes, key_frames, labels):
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(0, 2.5)
        ax.set_aspect('equal')
        ax.set_title(f'{label}\npitch = {np.degrees(record["pitch"][fidx]):.1f}°')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='#888', linewidth=2)
        ax.fill_between([-1.2, 1.2], 0, -0.2, color='#a8d5a2', alpha=0.5)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Z (m)')
        
        draw_robot_2d(ax, record, fidx, record['pitch'][fidx])
    
    plt.suptitle('Robot Righting Sequence (Geometric Phase)', fontsize=14, y=1.02)
    plt.tight_layout()
    png_path = os.path.join(RESULTS_DIR, "04_righting_sequence.png")
    plt.savefig(png_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"对比图已保存: {png_path}")
    
    print("\n✅ 可视化完成！")
