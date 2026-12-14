"""
10_research_film.py — 研究过程视频生成（MuJoCo 4.x API）

故事线：
1. 开场：落猫问题介绍
2. 2D 模型：自由下落 vs 受控翻身
3. 几何相位：形状空间 → 净旋转
4. 3D 模型：四足机器人登场
5. Paddle 模式：3D 中的几何相位
6. 重力挑战：真实下落能不能转正？
7. Mini Cheetah：更真实的模型
8. 结尾：结论与展望
"""

import mujoco
import numpy as np
import imageio
import os
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FILM_DIR = os.path.join(RESULTS_DIR, "film_frames")
os.makedirs(FILM_DIR, exist_ok=True)

VIDEO_PATH = os.path.join(RESULTS_DIR, "research_film.mp4")

# 视频参数
WIDTH = 640
HEIGHT = 360
FPS = 30


def render_scene(model, data, renderer, azimuth=90, elevation=-10, 
                 distance=3.0, lookat=None):
    """用新 API 渲染一帧"""
    if lookat is None:
        lookat = np.array([0, 0, 1.0])
    
    # 创建相机对象
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance
    cam.lookat = lookat
    
    renderer.update_scene(data, camera=cam)
    img = renderer.render()
    # renderer.render() 返回的已经是 (H, W, 3) uint8，且方向正确
    return img


def add_text_overlay(img, text_lines, position='bottom', bg_alpha=0.7):
    """在图片上添加文字叠加层"""
    dpi = 100
    fig_w = WIDTH / dpi
    fig_h = HEIGHT / dpi
    
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis('off')
    
    if position == 'bottom':
        y_start = 0.92
        va = 'top'
    elif position == 'top':
        y_start = 0.08
        va = 'bottom'
    elif position == 'center':
        y_start = 0.5
        va = 'center'
    
    for i, line in enumerate(text_lines):
        fontsize = line.get('size', 18)
        weight = line.get('weight', 'normal')
        color = line.get('color', 'white')
        text = line['text']
        
        y = y_start + i * 0.07 if position == 'top' else y_start - i * 0.07
        if position == 'center':
            y = y_start - len(text_lines)*0.04 + i*0.08
        
        ax.text(0.5, y, text, transform=ax.transAxes,
                fontsize=fontsize, fontweight=weight, color=color,
                ha='center', va=va,
                bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=bg_alpha))
    
    fig.canvas.draw()
    result = np.array(fig.canvas.renderer.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return result.astype(np.uint8)


def generate_title_scene():
    """生成标题场景"""
    print("  生成标题场景...")
    frames = []
    
    for i in range(FPS * 3):
        img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        img[:] = [20, 30, 50]
        
        alpha = min(1.0, i / (FPS * 0.5))
        
        dpi = 100
        fig = plt.figure(figsize=(WIDTH/dpi, HEIGHT/dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img)
        ax.axis('off')
        
        ax.text(0.5, 0.65, 'The Falling Cat Problem', transform=ax.transAxes,
                fontsize=32, fontweight='bold', color='white',
                ha='center', va='center', alpha=alpha)
        
        ax.text(0.5, 0.53, 'A Geometric Phase Perspective', transform=ax.transAxes,
                fontsize=20, color='lightblue',
                ha='center', va='center', alpha=alpha)
        
        ax.text(0.5, 0.42, 'From 2D Minimal Model to 3D Quadruped Robot', transform=ax.transAxes,
                fontsize=14, color='lightgray',
                ha='center', va='center', alpha=alpha*0.8)
        
        ax.text(0.5, 0.25, 'Open Science Hackathon 2026', transform=ax.transAxes,
                fontsize=12, color='gray',
                ha='center', va='center', alpha=alpha*0.6)
        
        fig.canvas.draw()
        frame = np.array(fig.canvas.renderer.buffer_rgba())[:, :, :3]
        plt.close(fig)
        frames.append(frame.astype(np.uint8))
    
    return frames


def generate_2d_free_fall_scene(renderer):
    """2D 模型自由下落场景"""
    print("  生成 2D 自由下落场景...")
    model_path = os.path.join(BASE_DIR, "models", "planar_quadruped_2d.xml")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # 初始：仰面朝天（roll = pi）
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 3.0
    data.qpos[3] = 0  # cos(pi/2)
    data.qpos[4] = 1  # sin(pi/2)
    
    # 初始关节
    for i in range(model.nu):
        data.qpos[7+i] = -0.5 if i < 2 else -1.0
    
    mujoco.mj_forward(model, data)
    
    frames = []
    duration = 1.2
    steps = int(duration / model.opt.timestep)
    frame_interval = max(1, int(1 / (FPS * model.opt.timestep)))
    
    for step in range(steps):
        mujoco.mj_step(model, data)
        
        if step % frame_interval == 0:
            img = render_scene(model, data, renderer, 
                               azimuth=90, elevation=0, 
                               distance=4.0, lookat=np.array([0, 0, 1.5]))
            
            t = step * model.opt.timestep
            height_val = data.qpos[2]
            img = add_text_overlay(img, [
                {'text': '2D Planar Model — Free Fall', 'size': 16, 'weight': 'bold'},
                {'text': f'H: {height_val:.2f}m | t: {t:.2f}s', 'size': 12},
            ], position='top')
            
            frames.append(img)
    
    return frames


def generate_2d_controlled_scene(renderer):
    """2D 模型受控翻身场景"""
    print("  生成 2D 受控翻身场景...")
    model_path = os.path.join(BASE_DIR, "models", "planar_quadruped_2d.xml")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    model.opt.gravity[:] = [0, 0, 0]
    
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 2.0
    data.qpos[3] = 0
    data.qpos[4] = 1
    
    for i in range(model.nu):
        data.qpos[7+i] = -0.5 if i < 2 else -1.0
    
    mujoco.mj_forward(model, data)
    
    kp, kd = 50.0, 2.0
    freq = 1.5
    amp = 0.5
    
    frames = []
    duration = 4.0
    steps = int(duration / model.opt.timestep)
    frame_interval = max(1, int(1 / (FPS * model.opt.timestep)))
    
    for step in range(steps):
        t = step * model.opt.timestep
        phase = 2 * np.pi * freq * t
        
        # 椭圆轨迹
        targets = [
            -0.5 + amp * np.cos(phase),
            -1.0 + amp * 0.7 * np.sin(phase),
            0.5 + amp * np.cos(phase + np.pi),
            -1.0 + amp * 0.7 * np.sin(phase + np.pi),
        ]
        
        for i in range(model.nu):
            pos = data.qpos[7+i]
            vel = data.qvel[6+i]
            data.ctrl[i] = kp * (targets[i] - pos) - kd * vel
        
        mujoco.mj_step(model, data)
        
        if step % frame_interval == 0:
            img = render_scene(model, data, renderer,
                               azimuth=90, elevation=0,
                               distance=4.0, lookat=np.array([0, 0, 2.0]))
            
            w, x = data.qpos[3], data.qpos[4]
            roll = 2 * np.arctan2(x, w)
            roll_deg = np.degrees(roll)
            
            img = add_text_overlay(img, [
                {'text': '2D Geometric Phase', 'size': 16, 'weight': 'bold'},
                {'text': f'Roll: {roll_deg:.0f}° | Cycle: {freq*t:.1f}', 'size': 12},
                {'text': 'Zero-g → pure geometric phase', 'size': 10, 'color': 'lightgreen'},
            ], position='top')
            
            frames.append(img)
    
    return frames


def generate_3d_reveal_scene(renderer):
    """3D 模型展示场景"""
    print("  生成 3D 模型展示场景...")
    model_path = os.path.join(BASE_DIR, "models", "quadruped_3d.xml")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    model.opt.gravity[:] = [0, 0, 0]
    
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 1.5
    
    joint_names = [
        'FR_hip_abd', 'FR_hip_flex', 'FR_knee',
        'FL_hip_abd', 'FL_hip_flex', 'FL_knee',
        'BR_hip_abd', 'BR_hip_flex', 'BR_knee',
        'BL_hip_abd', 'BL_hip_flex', 'BL_knee',
    ]
    initial = {
        'FR_hip_abd': 0.3, 'FR_hip_flex': -0.5, 'FR_knee': -1.2,
        'FL_hip_abd': -0.3, 'FL_hip_flex': -0.5, 'FL_knee': -1.2,
        'BR_hip_abd': 0.3, 'BR_hip_flex': 0.5, 'BR_knee': -1.2,
        'BL_hip_abd': -0.3, 'BL_hip_flex': 0.5, 'BL_knee': -1.2,
    }
    for i, name in enumerate(joint_names):
        data.qpos[7+i] = initial[name]
    
    mujoco.mj_forward(model, data)
    
    frames = []
    duration = 3.0
    total_frames = int(duration * FPS)
    
    for f in range(total_frames):
        azimuth = 180 + (f / total_frames) * 360
        elevation = -10 + 20 * np.sin(np.pi * f / total_frames)
        
        img = render_scene(model, data, renderer,
                           azimuth=azimuth, elevation=elevation,
                           distance=3.0, lookat=np.array([0, 0, 1.2]))
        
        img = add_text_overlay(img, [
            {'text': '3D Quadruped — 12 DOF', 'size': 16, 'weight': 'bold'},
            {'text': '4 legs × hip abd + hip flex + knee', 'size': 11},
        ], position='top')
        
        frames.append(img)
    
    return frames


def generate_paddle_mode_scene(renderer):
    """3D Paddle 模式场景"""
    print("  生成 3D Paddle 模式场景...")
    model_path = os.path.join(BASE_DIR, "models", "quadruped_3d.xml")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    model.opt.gravity[:] = [0, 0, 0]
    
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 2.0
    roll0 = np.pi
    data.qpos[3] = np.cos(roll0/2)
    data.qpos[4] = np.sin(roll0/2)
    
    joint_names = [
        'FR_hip_abd', 'FR_hip_flex', 'FR_knee',
        'FL_hip_abd', 'FL_hip_flex', 'FL_knee',
        'BR_hip_abd', 'BR_hip_flex', 'BR_knee',
        'BL_hip_abd', 'BL_hip_flex', 'BL_knee',
    ]
    initial = {
        'FR_hip_abd': 0.3, 'FR_hip_flex': -0.5, 'FR_knee': -1.2,
        'FL_hip_abd': -0.3, 'FL_hip_flex': -0.5, 'FL_knee': -1.2,
        'BR_hip_abd': 0.3, 'BR_hip_flex': 0.5, 'BR_knee': -1.2,
        'BL_hip_abd': -0.3, 'BL_hip_flex': 0.5, 'BL_knee': -1.2,
    }
    for i, name in enumerate(joint_names):
        data.qpos[7+i] = initial[name]
    
    mujoco.mj_forward(model, data)
    
    kp, kd = 50.0, 2.0
    freq = 2.0
    amp_abd = 0.4
    amp_flex = 0.3
    
    frames = []
    duration = 5.0
    steps = int(duration / model.opt.timestep)
    frame_interval = max(1, int(1 / (FPS * model.opt.timestep)))
    
    for step in range(steps):
        t = step * model.opt.timestep
        phase = 2 * np.pi * freq * t
        
        targets = {
            'FR_hip_abd': amp_abd * np.sin(phase) + 0.2,
            'FR_hip_flex': -0.5 + amp_flex * np.cos(phase),
            'FL_hip_abd': -amp_abd * np.sin(phase) - 0.2,
            'FL_hip_flex': -0.5 + amp_flex * np.cos(phase + np.pi),
            'BR_hip_abd': amp_abd * np.sin(phase + np.pi) + 0.2,
            'BR_hip_flex': 0.5 + amp_flex * np.cos(phase + np.pi),
            'BL_hip_abd': -amp_abd * np.sin(phase + np.pi) - 0.2,
            'BL_hip_flex': 0.5 + amp_flex * np.cos(phase),
            'FR_knee': -1.0, 'FL_knee': -1.0,
            'BR_knee': -1.0, 'BL_knee': -1.0,
        }
        
        for i, name in enumerate(joint_names):
            pos = data.qpos[7+i]
            vel = data.qvel[6+i]
            data.ctrl[i] = kp * (targets[name] - pos) - kd * vel
        
        mujoco.mj_step(model, data)
        
        if step % frame_interval == 0:
            img = render_scene(model, data, renderer,
                               azimuth=60, elevation=25,
                               distance=3.5, lookat=np.array([0, 0, 1.8]))
            
            w, x, y, z = data.qpos[3:7]
            sinr_cosp = 2 * (w * x + y * z)
            cosr_cosp = 1 - 2 * (x*x + y*y)
            roll = np.arctan2(sinr_cosp, cosr_cosp)
            roll_deg = np.degrees(roll)
            cycles = freq * t
            
            img = add_text_overlay(img, [
                {'text': 'Paddle Mode — 3D Geometric Phase', 'size': 15, 'weight': 'bold'},
                {'text': f'Roll: {roll_deg:.0f}° | ~2°/cycle', 'size': 12},
                {'text': 'Leg circles in shape space → body rolls', 'size': 10, 'color': 'lightgreen'},
            ], position='top')
            
            frames.append(img)
    
    return frames


def generate_gravity_fall_scene(renderer):
    """重力下落挑战场景"""
    print("  生成重力下落场景...")
    model_path = os.path.join(BASE_DIR, "models", "quadruped_3d.xml")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    model.opt.gravity[:] = [0, 0, -9.81]
    
    height_start = 3.0
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = height_start
    roll0 = np.pi
    data.qpos[3] = np.cos(roll0/2)
    data.qpos[4] = np.sin(roll0/2)
    
    joint_names = [
        'FR_hip_abd', 'FR_hip_flex', 'FR_knee',
        'FL_hip_abd', 'FL_hip_flex', 'FL_knee',
        'BR_hip_abd', 'BR_hip_flex', 'BR_knee',
        'BL_hip_abd', 'BL_hip_flex', 'BL_knee',
    ]
    initial = {
        'FR_hip_abd': 0.2, 'FR_hip_flex': -0.3, 'FR_knee': -0.8,
        'FL_hip_abd': -0.2, 'FL_hip_flex': -0.3, 'FL_knee': -0.8,
        'BR_hip_abd': 0.2, 'BR_hip_flex': 0.3, 'BR_knee': -0.8,
        'BL_hip_abd': -0.2, 'BL_hip_flex': 0.3, 'BL_knee': -0.8,
    }
    for i, name in enumerate(joint_names):
        data.qpos[7+i] = initial[name]
    
    mujoco.mj_forward(model, data)
    
    kp, kd = 200.0, 5.0
    freq = 5.0
    amp_abd = 0.5
    amp_flex = 0.4
    
    frames = []
    duration = 1.0
    steps = int(duration / model.opt.timestep)
    frame_interval = max(1, int(1 / (FPS * model.opt.timestep)))
    
    for step in range(steps):
        t = step * model.opt.timestep
        phase = 2 * np.pi * freq * t
        
        targets = {
            'FR_hip_abd': amp_abd * np.sin(phase) + 0.2,
            'FR_hip_flex': -0.3 + amp_flex * np.cos(phase),
            'FL_hip_abd': -amp_abd * np.sin(phase) - 0.2,
            'FL_hip_flex': -0.3 + amp_flex * np.cos(phase + np.pi),
            'BR_hip_abd': amp_abd * np.sin(phase + np.pi) + 0.2,
            'BR_hip_flex': 0.3 + amp_flex * np.cos(phase + np.pi),
            'BL_hip_abd': -amp_abd * np.sin(phase + np.pi) - 0.2,
            'BL_hip_flex': 0.3 + amp_flex * np.cos(phase),
            'FR_knee': -0.8, 'FL_knee': -0.8,
            'BR_knee': -0.8, 'BL_knee': -0.8,
        }
        
        for i, name in enumerate(joint_names):
            pos = data.qpos[7+i]
            vel = data.qvel[6+i]
            data.ctrl[i] = kp * (targets[name] - pos) - kd * vel
        
        mujoco.mj_step(model, data)
        
        if step % frame_interval == 0:
            z_val = data.qpos[2]
            lookat_z = max(0.5, z_val)
            
            img = render_scene(model, data, renderer,
                               azimuth=70, elevation=10,
                               distance=5.0, lookat=np.array([0, 0, lookat_z]))
            
            w, x, y, z_q = data.qpos[3:7]
            sinr_cosp = 2 * (w * x + y * z_q)
            cosr_cosp = 1 - 2 * (x*x + y*y)
            roll = np.arctan2(sinr_cosp, cosr_cosp)
            roll_deg = np.degrees(roll)
            
            status = "Can it right itself?"
            if z_val < 0.5:
                status = "IMPACT — Not enough rotation!"
            
            img = add_text_overlay(img, [
                {'text': f'Gravity Challenge — {height_start}m Fall', 'size': 15, 'weight': 'bold'},
                {'text': f'H: {z_val:.2f}m | Roll: {roll_deg:.0f}° | t={t:.2f}s', 'size': 12},
                {'text': status, 'size': 11, 'color': 'orange', 'weight': 'bold'},
            ], position='top')
            
            frames.append(img)
    
    return frames


def generate_mini_cheetah_scene(renderer):
    """Mini Cheetah 模型场景"""
    print("  生成 Mini Cheetah 场景...")
    model_path = os.path.join(BASE_DIR, "models", "mini_cheetah.xml")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    model.opt.gravity[:] = [0, 0, 0]
    
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 1.0
    
    # pitch = 90 deg
    pitch0 = np.pi / 2
    data.qpos[3] = np.cos(pitch0/2)
    data.qpos[5] = np.sin(pitch0/2)
    
    joint_names = [
        'FR_hip_abd', 'FR_hip_flex', 'FR_knee',
        'FL_hip_abd', 'FL_hip_flex', 'FL_knee',
        'BR_hip_abd', 'BR_hip_flex', 'BR_knee',
        'BL_hip_abd', 'BL_hip_flex', 'BL_knee',
    ]
    initial = {
        'FR_hip_abd': 0.0, 'FR_hip_flex': 0.5, 'FR_knee': -1.2,
        'FL_hip_abd': 0.0, 'FL_hip_flex': 0.5, 'FL_knee': -1.2,
        'BR_hip_abd': 0.0, 'BR_hip_flex': -0.5, 'BR_knee': -1.2,
        'BL_hip_abd': 0.0, 'BL_hip_flex': -0.5, 'BL_knee': -1.2,
    }
    for i, name in enumerate(joint_names):
        data.qpos[7+i] = initial[name]
    
    mujoco.mj_forward(model, data)
    
    kp, kd = 300.0, 5.0
    freq = 3.0
    amp_flex = 0.8
    amp_knee = 0.6
    
    frames = []
    duration = 3.0
    steps = int(duration / model.opt.timestep)
    frame_interval = max(1, int(1 / (FPS * model.opt.timestep)))
    
    for step in range(steps):
        t = step * model.opt.timestep
        phase = 2 * np.pi * freq * t
        
        targets = {
            'FR_hip_flex': 0.5 + amp_flex * np.sin(phase),
            'FL_hip_flex': 0.5 + amp_flex * np.sin(phase),
            'BR_hip_flex': -0.5 + amp_flex * np.sin(phase + np.pi),
            'BL_hip_flex': -0.5 + amp_flex * np.sin(phase + np.pi),
            'FR_knee': -1.2 - amp_knee * np.cos(phase),
            'FL_knee': -1.2 - amp_knee * np.cos(phase),
            'BR_knee': -1.2 - amp_knee * np.cos(phase + np.pi),
            'BL_knee': -1.2 - amp_knee * np.cos(phase + np.pi),
            'FR_hip_abd': 0.0, 'FL_hip_abd': 0.0,
            'BR_hip_abd': 0.0, 'BL_hip_abd': 0.0,
        }
        
        for i, name in enumerate(joint_names):
            pos = data.qpos[7+i]
            vel = data.qvel[6+i]
            data.ctrl[i] = kp * (targets[name] - pos) - kd * vel
        
        mujoco.mj_step(model, data)
        
        if step % frame_interval == 0:
            img = render_scene(model, data, renderer,
                               azimuth=90, elevation=0,
                               distance=1.5, lookat=np.array([0, 0, 0.8]))
            
            w, x, y, z_q = data.qpos[3:7]
            sinp = np.clip(2 * (w * y - z_q * x), -1, 1)
            pitch = np.arcsin(sinp)
            pitch_deg = np.degrees(pitch)
            
            img = add_text_overlay(img, [
                {'text': 'Mini Cheetah — Pitch Righting', 'size': 14, 'weight': 'bold'},
                {'text': f'Pitch: {pitch_deg:.0f}° | ~7°/cycle (scissor)', 'size': 11},
                {'text': 'Paper DDP: 90° in 0.5s!', 'size': 10, 'color': 'orange'},
            ], position='top')
            
            frames.append(img)
    
    return frames


def generate_conclusion_scene():
    """结论场景"""
    print("  生成结论场景...")
    frames = []
    
    for i in range(FPS * 5):
        img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        img[:] = [20, 30, 50]
        
        alpha = min(1.0, i / (FPS * 0.5))
        
        dpi = 100
        fig = plt.figure(figsize=(WIDTH/dpi, HEIGHT/dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img)
        ax.axis('off')
        
        ax.text(0.5, 0.85, 'Key Findings', transform=ax.transAxes,
                fontsize=24, fontweight='bold', color='white',
                ha='center', va='center', alpha=alpha)
        
        findings = [
            ('✓ Geometric phase verified in 2D & 3D', 'lightgreen'),
            ('✓ Paddle mode: ~2°/cycle roll rotation', 'lightgreen'),
            ('✓ Frequency-independent rotation', 'lightgreen'),
            ('✗ Simple gait: cannot right from 3m fall', 'salmon'),
            ('→ DDP achieves 90° in 0.5s (Mini Cheetah)', 'lightblue'),
            ('→ Flexible spine = game changer', 'lightblue'),
        ]
        
        for j, (finding, color) in enumerate(findings):
            fade = alpha * min(1.0, max(0, (i - FPS*0.3 - j*FPS*0.35) / (FPS*0.2)))
            ax.text(0.5, 0.72 - j * 0.09, finding, transform=ax.transAxes,
                    fontsize=13, color=color,
                    ha='center', va='center', alpha=fade)
        
        ax.text(0.5, 0.10, 'Open Science Hackathon 2026', transform=ax.transAxes,
                fontsize=10, color='gray',
                ha='center', va='center', alpha=alpha*0.7)
        
        fig.canvas.draw()
        frame = np.array(fig.canvas.renderer.buffer_rgba())[:, :, :3]
        plt.close(fig)
        frames.append(frame.astype(np.uint8))
    
    return frames


def main():
    print("=" * 60)
    print("生成 Research Film...")
    print("=" * 60)
    
    # 初始化渲染器（用任意模型）
    model0 = mujoco.MjModel.from_xml_path(
        os.path.join(BASE_DIR, "models", "quadruped_3d.xml"))
    
    renderer = mujoco.Renderer(model0, height=HEIGHT, width=WIDTH)
    
    all_frames = []
    
    # 1. 标题
    all_frames.extend(generate_title_scene())
    
    # 2. 2D 自由下落
    all_frames.extend(generate_2d_free_fall_scene(renderer))
    
    # 3. 2D 受控翻身
    all_frames.extend(generate_2d_controlled_scene(renderer))
    
    # 4. 3D 模型展示
    all_frames.extend(generate_3d_reveal_scene(renderer))
    
    # 5. 3D Paddle 模式
    all_frames.extend(generate_paddle_mode_scene(renderer))
    
    # 6. 重力下落挑战
    all_frames.extend(generate_gravity_fall_scene(renderer))
    
    # 7. Mini Cheetah
    all_frames.extend(generate_mini_cheetah_scene(renderer))
    
    # 8. 结论
    all_frames.extend(generate_conclusion_scene())
    
    # 合成视频
    print(f"\n▶ 合成视频（共 {len(all_frames)} 帧）...")
    imageio.mimsave(VIDEO_PATH, all_frames, fps=FPS, quality=8)
    
    duration = len(all_frames) / FPS
    print(f"  ✓ 视频已保存: {VIDEO_PATH}")
    print(f"  时长: {duration:.1f}s")
    size_mb = os.path.getsize(VIDEO_PATH) / 1024 / 1024
    print(f"  大小: {size_mb:.1f} MB")
    
    print("\n" + "=" * 60)
    print("Research Film 生成完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
