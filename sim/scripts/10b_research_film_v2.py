"""
10b_research_film_v2.py — 研究过程视频生成 升级版（MuJoCo 4.x API）

改进点 v2:
1. 渐变色背景 + 协调文字配色（非纯黑底白字）
2. 场景间淡入淡出转场（15帧）
3. 章节标题卡（每章前 1.2 秒）
4. 精致文字排版（标题层次分明）
5. 底部进度条 "N/8 · SceneName"
6. 相机缓慢移动/推拉，增加动感
7. 结尾 Key Findings 逐行出现 + 最终结论冲击

视频参数: 640x360, 30fps, 总时长 ~35s
"""

import mujoco
import numpy as np
import imageio
import os
import matplotlib
matplotlib.use('Agg')  # 确保 1:1 像素渲染（避免 Retina 2x 缩放）
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FILM_DIR = os.path.join(RESULTS_DIR, "film_frames_v2")
os.makedirs(FILM_DIR, exist_ok=True)

VIDEO_PATH = os.path.join(RESULTS_DIR, "research_film_v2.mp4")

# 视频参数
WIDTH = 640
HEIGHT = 360
FPS = 30
FADE_FRAMES = 15  # 淡入淡出帧数

# ─── 配色方案 ───────────────────────────────────────────────
# 深夜蓝 → 深紫 渐变背景
COLOR_BG_TOP = np.array([15, 23, 42])      # slate-900
COLOR_BG_BOTTOM = np.array([30, 27, 75])   # indigo-950
COLOR_ACCENT = (139, 92, 246)              # violet-500
COLOR_ACCENT2 = (56, 189, 248)             # sky-400
COLOR_TEXT_PRIMARY = (241, 245, 249)       # slate-100
COLOR_TEXT_SECONDARY = (148, 163, 184)     # slate-400
COLOR_TEXT_HIGHLIGHT = (167, 139, 250)     # violet-400
COLOR_SUCCESS = (74, 222, 128)             # green-400
COLOR_WARNING = (251, 191, 36)             # amber-400
COLOR_ERROR = (248, 113, 113)              # red-400
COLOR_INFO = (96, 165, 250)                # blue-400
COLOR_CARD_BG = (15, 23, 42)               # 卡片背景
COLOR_PROGRESS_BG = (30, 41, 59)           # 进度条背景
COLOR_PROGRESS_FG = (139, 92, 246)         # 进度条前景

# 章节列表（用于进度条）
CHAPTERS = [
    "Title",
    "2D Model",
    "Geometric Phase",
    "3D Quadruped",
    "Paddle Mode",
    "Gravity Challenge",
    "Mini Cheetah",
    "Conclusion",
]


# ═══════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════

def make_gradient_bg():
    """生成垂直渐变背景 (HEIGHT, WIDTH, 3) uint8"""
    y = np.linspace(0, 1, HEIGHT)[:, np.newaxis, np.newaxis]  # (H, 1, 1)
    bg_col = COLOR_BG_TOP * (1 - y) + COLOR_BG_BOTTOM * y    # (H, 1, 3)
    bg = np.tile(bg_col, (1, WIDTH, 1))                       # (H, W, 3)
    return bg.astype(np.uint8)


GRADIENT_BG = make_gradient_bg()


def ease_in_out(t):
    """缓动函数"""
    return 0.5 - 0.5 * np.cos(np.pi * t)


def cross_fade(frames_a, frames_b, n_fade=FADE_FRAMES):
    """
    在两段帧序列之间做交叉淡入淡出。
    取 a 的最后 n_fade 帧与 b 的最前 n_fade 帧混合。
    返回合并后的帧列表。
    """
    if len(frames_a) < n_fade or len(frames_b) < n_fade:
        return frames_a + frames_b

    result = list(frames_a[:-n_fade])

    for i in range(n_fade):
        alpha = ease_in_out(i / (n_fade - 1))
        fa = frames_a[-(n_fade - i)]
        fb = frames_b[i]
        blended = (fa.astype(np.float32) * (1 - alpha) +
                   fb.astype(np.float32) * alpha).astype(np.uint8)
        result.append(blended)

    result.extend(frames_b[n_fade:])
    return result


def add_progress_bar(img, chapter_idx, chapter_name):
    """
    在底部添加进度条。
    chapter_idx: 1-based 章节索引
    """
    h, w = img.shape[:2]
    bar_h = 6
    bar_y = h - 18
    total = len(CHAPTERS)
    progress = chapter_idx / total

    # 进度条背景
    bar_x0 = int(w * 0.1)
    bar_x1 = int(w * 0.9)
    bar_w = bar_x1 - bar_x0

    # 用 matplotlib 绘制
    dpi = 100
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis('off')

    # 进度条背景线
    ax.plot([bar_x0, bar_x1], [bar_y, bar_y],
            color='#1e293b', linewidth=bar_h, solid_capstyle='round')

    # 进度条前景
    fill_x = bar_x0 + bar_w * progress
    if fill_x > bar_x0:
        ax.plot([bar_x0, fill_x], [bar_y, bar_y],
                color='#8b5cf6', linewidth=bar_h, solid_capstyle='round')

    # 进度文字
    label = f"{chapter_idx}/{total} · {chapter_name}"
    ax.text(w / 2, bar_y - 12, label,
            fontsize=9, color='#94a3b8',
            ha='center', va='bottom',
            fontfamily='monospace')

    fig.canvas.draw()
    result = np.array(fig.canvas.renderer.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return result.astype(np.uint8)


def add_text_card(img, title_lines, subtitle_lines=None,
                  position='center', alpha=1.0):
    """
    精致文字排版卡片。
    title_lines: [{'text': ..., 'size': ..., 'weight': ..., 'color': ...}, ...]
    subtitle_lines: 同上，可选
    """
    h, w = img.shape[:2]
    dpi = 100
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis('off')

    if position == 'center':
        y_cursor = 0.55
    elif position == 'top':
        y_cursor = 0.85
    elif position == 'bottom':
        y_cursor = 0.25

    # 标题行
    for line in title_lines:
        size = line.get('size', 22)
        weight = line.get('weight', 'bold')
        color = line.get('color', COLOR_TEXT_PRIMARY)
        color_rgb = tuple(c / 255 for c in color)
        text = line['text']
        spacing = line.get('spacing', 0.06)

        ax.text(0.5, y_cursor, text, transform=ax.transAxes,
                fontsize=size, fontweight=weight, color=color_rgb,
                ha='center', va='center', alpha=alpha)
        y_cursor -= spacing

    # 副标题行
    if subtitle_lines:
        y_cursor -= 0.03  # 额外间距
        for line in subtitle_lines:
            size = line.get('size', 12)
            weight = line.get('weight', 'normal')
            color = line.get('color', COLOR_TEXT_SECONDARY)
            color_rgb = tuple(c / 255 for c in color)
            text = line['text']
            spacing = line.get('spacing', 0.04)

            ax.text(0.5, y_cursor, text, transform=ax.transAxes,
                    fontsize=size, fontweight=weight, color=color_rgb,
                    ha='center', va='center', alpha=alpha * 0.9)
            y_cursor -= spacing

    fig.canvas.draw()
    result = np.array(fig.canvas.renderer.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return result.astype(np.uint8)


def add_top_info(img, title, subtitle=None, accent_color=None):
    """
    在顶部添加半透明信息条 + 文字。
    """
    h, w = img.shape[:2]
    dpi = 100
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis('off')

    if accent_color is None:
        accent_color = COLOR_ACCENT

    # 顶部装饰条（左侧色条 + 文字）
    bar_h = 55 if subtitle else 40
    # 半透明背景条
    rect = FancyBboxPatch((0, h - bar_h - 10), w, bar_h,
                          boxstyle="round,pad=0",
                          facecolor=(0.06, 0.09, 0.16, 0.75),
                          edgecolor='none',
                          transform=ax.transData)
    ax.add_patch(rect)

    # 左侧彩色竖条
    ax.plot([8, 8], [h - bar_h - 5, h - 15],
            color=tuple(c / 255 for c in accent_color),
            linewidth=4, solid_capstyle='round')

    # 标题
    ax.text(22, h - bar_h / 2 - 10 + (8 if subtitle else 0),
            title,
            fontsize=14, fontweight='bold',
            color=tuple(c / 255 for c in COLOR_TEXT_PRIMARY),
            ha='left', va='center')

    # 副标题
    if subtitle:
        ax.text(22, h - bar_h / 2 - 10 - 14,
                subtitle,
                fontsize=10,
                color=tuple(c / 255 for c in COLOR_TEXT_SECONDARY),
                ha='left', va='center')

    fig.canvas.draw()
    result = np.array(fig.canvas.renderer.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return result.astype(np.uint8)


def render_scene(model, data, renderer, azimuth=90, elevation=-10,
                 distance=3.0, lookat=None):
    """用新 API 渲染一帧"""
    if lookat is None:
        lookat = np.array([0, 0, 1.0])

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance
    cam.lookat = lookat

    renderer.update_scene(data, camera=cam)
    img = renderer.render()
    return img


# ═══════════════════════════════════════════════════════════
# 场景生成器
# ═══════════════════════════════════════════════════════════

def generate_chapter_card(chapter_num, title, subtitle=None, duration=1.2):
    """生成章节标题卡"""
    print(f"  生成章节卡: Chapter {chapter_num} — {title}")
    frames = []
    total = int(duration * FPS)

    for i in range(total):
        img = GRADIENT_BG.copy()

        # 淡入淡出
        fade_in = min(1.0, i / (FPS * 0.25))
        fade_out = min(1.0, (total - i) / (FPS * 0.25))
        alpha = min(fade_in, fade_out)

        h, w = img.shape[:2]
        dpi = 100
        fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img)
        ax.axis('off')

        # 章节编号（小字在上）
        ax.text(0.5, 0.62, f"CHAPTER {chapter_num}",
                transform=ax.transAxes,
                fontsize=11, fontweight='bold',
                color=tuple(c / 255 for c in COLOR_ACCENT2),
                ha='center', va='center', alpha=alpha,
                fontfamily='monospace')

        # 装饰线
        line_y = 0.57
        ax.plot([0.35, 0.65], [line_y, line_y],
                color=tuple(c / 255 for c in COLOR_ACCENT),
                linewidth=1.5, alpha=alpha * 0.6,
                transform=ax.transAxes)

        # 主标题
        ax.text(0.5, 0.48, title,
                transform=ax.transAxes,
                fontsize=28, fontweight='bold',
                color=tuple(c / 255 for c in COLOR_TEXT_PRIMARY),
                ha='center', va='center', alpha=alpha)

        # 副标题
        if subtitle:
            ax.text(0.5, 0.38, subtitle,
                    transform=ax.transAxes,
                    fontsize=13,
                    color=tuple(c / 255 for c in COLOR_TEXT_SECONDARY),
                    ha='center', va='center', alpha=alpha * 0.85)

        fig.canvas.draw()
        frame = np.array(fig.canvas.renderer.buffer_rgba())[:, :, :3]
        plt.close(fig)
        frames.append(frame.astype(np.uint8))

    return frames


def generate_title_scene():
    """生成开场标题场景（渐变背景 + 精致排版）"""
    print("  生成标题场景...")
    frames = []
    total = int(FPS * 4)

    for i in range(total):
        img = GRADIENT_BG.copy()

        # 各元素依次淡入
        t = i / FPS
        alpha_title = min(1.0, max(0, (t - 0.3) / 0.5))
        alpha_sub = min(1.0, max(0, (t - 0.8) / 0.5))
        alpha_tag = min(1.0, max(0, (t - 1.3) / 0.5))
        alpha_event = min(1.0, max(0, (t - 2.0) / 0.5))

        # 淡出
        fade_out = min(1.0, (total - i) / (FPS * 0.5))
        alpha_title *= fade_out
        alpha_sub *= fade_out
        alpha_tag *= fade_out
        alpha_event *= fade_out

        h, w = img.shape[:2]
        dpi = 100
        fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img)
        ax.axis('off')

        # 顶部装饰小点
        for dx in [-30, -15, 0, 15, 30]:
            ax.plot([0.5 + dx / w, 0.5 + dx / w], [0.78, 0.78],
                    marker='o', markersize=3,
                    color=tuple(c / 255 for c in COLOR_ACCENT),
                    alpha=alpha_title * 0.6,
                    transform=ax.transAxes)

        # 主标题
        ax.text(0.5, 0.68, 'The Falling Cat Problem',
                transform=ax.transAxes,
                fontsize=30, fontweight='bold',
                color=tuple(c / 255 for c in COLOR_TEXT_PRIMARY),
                ha='center', va='center', alpha=alpha_title)

        # 副标题
        ax.text(0.5, 0.58, 'A Geometric Phase Perspective',
                transform=ax.transAxes,
                fontsize=17,
                color=tuple(c / 255 for c in COLOR_ACCENT2),
                ha='center', va='center', alpha=alpha_sub)

        # 分隔线
        ax.plot([0.3, 0.7], [0.50, 0.50],
                color=tuple(c / 255 for c in COLOR_TEXT_SECONDARY),
                linewidth=0.8, alpha=alpha_tag * 0.5,
                transform=ax.transAxes)

        # 标签行
        ax.text(0.5, 0.45, 'From 2D Minimal Model to 3D Quadruped Robot',
                transform=ax.transAxes,
                fontsize=12,
                color=tuple(c / 255 for c in COLOR_TEXT_SECONDARY),
                ha='center', va='center', alpha=alpha_tag)

        # 底部活动名
        ax.text(0.5, 0.20, 'Open Science Hackathon 2026',
                transform=ax.transAxes,
                fontsize=10, fontstyle='italic',
                color=tuple(c / 255 for c in COLOR_TEXT_HIGHLIGHT),
                ha='center', va='center', alpha=alpha_event)

        fig.canvas.draw()
        frame = np.array(fig.canvas.renderer.buffer_rgba())[:, :, :3]
        plt.close(fig)
        frames.append(frame.astype(np.uint8))

    # 添加进度条
    result = []
    for f in frames:
        result.append(add_progress_bar(f, 1, "Title"))
    return result


def generate_2d_free_fall_scene(renderer):
    """2D 模型自由下落场景"""
    print("  生成 2D 自由下落场景...")
    model_path = os.path.join(BASE_DIR, "models", "planar_quadruped_2d.xml")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)

    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 3.0
    data.qpos[3] = 0
    data.qpos[4] = 1

    for i in range(model.nu):
        data.qpos[7 + i] = -0.5 if i < 2 else -1.0

    mujoco.mj_forward(model, data)

    frames = []
    duration = 1.5
    steps = int(duration / model.opt.timestep)
    frame_interval = max(1, int(1 / (FPS * model.opt.timestep)))

    for step in range(steps):
        mujoco.mj_step(model, data)

        if step % frame_interval == 0:
            t = step * model.opt.timestep
            height_val = data.qpos[2]

            # 相机轻微跟随
            lookat_z = max(0.3, height_val * 0.7 + 0.5)
            # 轻微 zoom out 效果
            dist = 4.0 + 0.3 * (t / duration)

            img = render_scene(model, data, renderer,
                               azimuth=90, elevation=0,
                               distance=dist,
                               lookat=np.array([0, 0, lookat_z]))

            img = add_top_info(img,
                               '2D Planar Model · Free Fall',
                               f'H: {height_val:.2f}m  |  t: {t:.2f}s',
                               accent_color=COLOR_INFO)

            frames.append(img)

    # 添加进度条
    result = []
    for f in frames:
        result.append(add_progress_bar(f, 2, "2D Model"))
    return result


def generate_2d_controlled_scene(renderer):
    """2D 模型受控翻身场景（几何相位）"""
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
        data.qpos[7 + i] = -0.5 if i < 2 else -1.0

    mujoco.mj_forward(model, data)

    kp, kd = 50.0, 2.0
    freq = 1.5
    amp = 0.5

    frames = []
    duration = 5.0
    steps = int(duration / model.opt.timestep)
    frame_interval = max(1, int(1 / (FPS * model.opt.timestep)))

    frame_count = 0
    for step in range(steps):
        t = step * model.opt.timestep
        phase = 2 * np.pi * freq * t

        targets = [
            -0.5 + amp * np.cos(phase),
            -1.0 + amp * 0.7 * np.sin(phase),
            0.5 + amp * np.cos(phase + np.pi),
            -1.0 + amp * 0.7 * np.sin(phase + np.pi),
        ]

        for i in range(model.nu):
            pos = data.qpos[7 + i]
            vel = data.qvel[6 + i]
            data.ctrl[i] = kp * (targets[i] - pos) - kd * vel

        mujoco.mj_step(model, data)

        if step % frame_interval == 0:
            # 相机缓慢推拉（增加动感）
            frame_count += 1
            total_f = int(duration * FPS)
            progress = frame_count / max(1, total_f)
            dolly = 4.2 - 0.4 * np.sin(np.pi * progress)
            elev = 5 * np.sin(np.pi * progress * 0.5)

            img = render_scene(model, data, renderer,
                               azimuth=90, elevation=elev,
                               distance=dolly,
                               lookat=np.array([0, 0, 2.0]))

            w, x = data.qpos[3], data.qpos[4]
            roll = 2 * np.arctan2(x, w)
            roll_deg = np.degrees(roll)

            img = add_top_info(img,
                               'Geometric Phase in 2D',
                               f'Roll: {roll_deg:+.0f}°  |  Cycle: {freq * t:.1f}  |  Zero-G',
                               accent_color=COLOR_SUCCESS)

            frames.append(img)

    # 添加进度条
    result = []
    for f in frames:
        result.append(add_progress_bar(f, 3, "Geometric Phase"))
    return result


def generate_3d_reveal_scene(renderer):
    """3D 模型展示场景（环绕 + 推拉相机）"""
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
        data.qpos[7 + i] = initial[name]

    mujoco.mj_forward(model, data)

    frames = []
    duration = 4.0
    total_frames = int(duration * FPS)

    for f in range(total_frames):
        progress = f / total_frames
        # 环绕 + 俯仰 + 推拉组合运动
        azimuth = 180 + progress * 420  # 超过一圈
        elevation = -5 + 25 * np.sin(np.pi * progress)
        # 先推近再拉远
        distance = 3.5 - 0.8 * np.sin(np.pi * progress)
        lookat_z = 1.2 + 0.2 * np.sin(np.pi * progress * 2)

        img = render_scene(model, data, renderer,
                           azimuth=azimuth, elevation=elevation,
                           distance=distance,
                           lookat=np.array([0, 0, lookat_z]))

        img = add_top_info(img,
                           '3D Quadruped Robot',
                           '12 DOF · 4 legs × (abd + flex + knee)',
                           accent_color=COLOR_ACCENT2)

        frames.append(img)

    # 添加进度条
    result = []
    for f in frames:
        result.append(add_progress_bar(f, 4, "3D Quadruped"))
    return result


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
    data.qpos[3] = np.cos(roll0 / 2)
    data.qpos[4] = np.sin(roll0 / 2)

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
        data.qpos[7 + i] = initial[name]

    mujoco.mj_forward(model, data)

    kp, kd = 50.0, 2.0
    freq = 2.0
    amp_abd = 0.4
    amp_flex = 0.3

    frames = []
    duration = 5.0
    steps = int(duration / model.opt.timestep)
    frame_interval = max(1, int(1 / (FPS * model.opt.timestep)))

    frame_idx = 0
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
            pos = data.qpos[7 + i]
            vel = data.qvel[6 + i]
            data.ctrl[i] = kp * (targets[name] - pos) - kd * vel

        mujoco.mj_step(model, data)

        if step % frame_interval == 0:
            frame_idx += 1
            total_f = int(duration * FPS)
            prog = frame_idx / max(1, total_f)

            # 相机缓慢环绕 + 微幅俯仰
            azimuth = 60 + 30 * prog
            elevation = 25 + 5 * np.sin(2 * np.pi * prog)
            distance = 3.5 - 0.3 * np.sin(np.pi * prog)

            img = render_scene(model, data, renderer,
                               azimuth=azimuth, elevation=elevation,
                               distance=distance,
                               lookat=np.array([0, 0, 1.8]))

            w, x, y, z = data.qpos[3:7]
            sinr_cosp = 2 * (w * x + y * z)
            cosr_cosp = 1 - 2 * (x * x + y * y)
            roll = np.arctan2(sinr_cosp, cosr_cosp)
            roll_deg = np.degrees(roll)

            img = add_top_info(img,
                               'Paddle Mode · 3D Geometric Phase',
                               f'Roll: {roll_deg:+.0f}°  |  ~2°/cycle  |  Leg circles → body rolls',
                               accent_color=COLOR_SUCCESS)

            frames.append(img)

    # 添加进度条
    result = []
    for f in frames:
        result.append(add_progress_bar(f, 5, "Paddle Mode"))
    return result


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
    data.qpos[3] = np.cos(roll0 / 2)
    data.qpos[4] = np.sin(roll0 / 2)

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
        data.qpos[7 + i] = initial[name]

    mujoco.mj_forward(model, data)

    kp, kd = 200.0, 5.0
    freq = 5.0
    amp_abd = 0.5
    amp_flex = 0.4

    frames = []
    duration = 1.8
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
            pos = data.qpos[7 + i]
            vel = data.qvel[6 + i]
            data.ctrl[i] = kp * (targets[name] - pos) - kd * vel

        mujoco.mj_step(model, data)

        if step % frame_interval == 0:
            z_val = data.qpos[2]
            lookat_z = max(0.3, z_val)
            # 相机跟随下落 + 逐渐拉近
            dist = 5.5 - 1.0 * (1 - z_val / height_start)

            img = render_scene(model, data, renderer,
                               azimuth=70, elevation=10,
                               distance=dist,
                               lookat=np.array([0, 0, lookat_z]))

            w, x, y, z_q = data.qpos[3:7]
            sinr_cosp = 2 * (w * x + y * z_q)
            cosr_cosp = 1 - 2 * (x * x + y * y)
            roll = np.arctan2(sinr_cosp, cosr_cosp)
            roll_deg = np.degrees(roll)

            if z_val < 0.5:
                status = "IMPACT — Not enough rotation!"
                accent = COLOR_ERROR
            else:
                status = "Can it right itself before impact?"
                accent = COLOR_WARNING

            img = add_top_info(img,
                               f'Gravity Challenge · {height_start}m Fall',
                               f'H: {z_val:.2f}m  |  Roll: {roll_deg:+.0f}°  |  {status}',
                               accent_color=accent)

            frames.append(img)

    # 添加进度条
    result = []
    for f in frames:
        result.append(add_progress_bar(f, 6, "Gravity Challenge"))
    return result


def generate_mini_cheetah_scene(renderer):
    """Mini Cheetah 模型场景"""
    print("  生成 Mini Cheetah 场景...")
    model_path = os.path.join(BASE_DIR, "models", "mini_cheetah.xml")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)

    model.opt.gravity[:] = [0, 0, 0]

    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 1.0

    pitch0 = np.pi / 2
    data.qpos[3] = np.cos(pitch0 / 2)
    data.qpos[5] = np.sin(pitch0 / 2)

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
        data.qpos[7 + i] = initial[name]

    mujoco.mj_forward(model, data)

    kp, kd = 300.0, 5.0
    freq = 3.0
    amp_flex = 0.8
    amp_knee = 0.6

    frames = []
    duration = 3.5
    steps = int(duration / model.opt.timestep)
    frame_interval = max(1, int(1 / (FPS * model.opt.timestep)))

    frame_idx = 0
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
            pos = data.qpos[7 + i]
            vel = data.qvel[6 + i]
            data.ctrl[i] = kp * (targets[name] - pos) - kd * vel

        mujoco.mj_step(model, data)

        if step % frame_interval == 0:
            frame_idx += 1
            total_f = int(duration * FPS)
            prog = frame_idx / max(1, total_f)

            # 相机从侧面逐渐转向正面 + 推拉
            azimuth = 90 - 25 * prog
            elevation = 0 + 10 * np.sin(np.pi * prog)
            distance = 1.6 + 0.3 * np.sin(np.pi * prog)

            img = render_scene(model, data, renderer,
                               azimuth=azimuth, elevation=elevation,
                               distance=distance,
                               lookat=np.array([0, 0, 0.8]))

            w, x, y, z_q = data.qpos[3:7]
            sinp = np.clip(2 * (w * y - z_q * x), -1, 1)
            pitch = np.arcsin(sinp)
            pitch_deg = np.degrees(pitch)

            img = add_top_info(img,
                               'Mini Cheetah · Pitch Righting',
                               f'Pitch: {pitch_deg:+.0f}°  |  Scissor gait  |  DDP: 90° in 0.5s',
                               accent_color=COLOR_WARNING)

            frames.append(img)

    # 添加进度条
    result = []
    for f in frames:
        result.append(add_progress_bar(f, 7, "Mini Cheetah"))
    return result


def generate_conclusion_scene():
    """
    结论场景（升级版）：
    - Key Findings 逐行出现
    - 最终结论冲击
    - 渐变背景 + 精致排版
    """
    print("  生成结论场景...")
    frames = []
    total = int(FPS * 7)

    findings = [
        ('✓', 'Geometric phase verified in 2D & 3D', COLOR_SUCCESS),
        ('✓', 'Paddle mode: ~2°/cycle roll rotation', COLOR_SUCCESS),
        ('✓', 'Frequency-independent rotation', COLOR_SUCCESS),
        ('✗', 'Simple gait: cannot right from 3m fall', COLOR_ERROR),
        ('→', 'DDP achieves 90° in 0.5s (Mini Cheetah)', COLOR_INFO),
        ('→', 'Flexible spine = game changer', COLOR_ACCENT2),
    ]

    for i in range(total):
        img = GRADIENT_BG.copy()
        t = i / FPS  # 秒

        h, w = img.shape[:2]
        dpi = 100
        fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img)
        ax.axis('off')

        # ── 标题区域 ──
        title_alpha = min(1.0, t / 0.4)
        # 淡出（最后0.8秒）
        if t > total / FPS - 0.8:
            title_alpha *= min(1.0, (total / FPS - t) / 0.8)

        ax.text(0.5, 0.90, 'KEY FINDINGS',
                transform=ax.transAxes,
                fontsize=12, fontweight='bold',
                color=tuple(c / 255 for c in COLOR_ACCENT2),
                ha='center', va='center', alpha=title_alpha,
                fontfamily='monospace')

        # 装饰线
        ax.plot([0.3, 0.7], [0.85, 0.85],
                color=tuple(c / 255 for c in COLOR_ACCENT),
                linewidth=1, alpha=title_alpha * 0.5,
                transform=ax.transAxes)

        ax.text(0.5, 0.80, 'Research Summary',
                transform=ax.transAxes,
                fontsize=22, fontweight='bold',
                color=tuple(c / 255 for c in COLOR_TEXT_PRIMARY),
                ha='center', va='center', alpha=title_alpha)

        # ── Findings 逐行出现 ──
        start_y = 0.70
        row_spacing = 0.075

        for j, (icon, text, color) in enumerate(findings):
            # 每行延迟 0.35 秒出现
            appear_t = 0.6 + j * 0.45
            row_alpha = min(1.0, max(0, (t - appear_t) / 0.3))

            # 滑入效果
            slide_offset = (1 - row_alpha) * 0.05
            row_y = start_y - j * row_spacing - slide_offset

            # icon
            ax.text(0.18, row_y, icon,
                    transform=ax.transAxes,
                    fontsize=14, fontweight='bold',
                    color=tuple(c / 255 for c in color),
                    ha='right', va='center', alpha=row_alpha)

            # text
            ax.text(0.21, row_y, text,
                    transform=ax.transAxes,
                    fontsize=12,
                    color=tuple(c / 255 for c in COLOR_TEXT_PRIMARY),
                    ha='left', va='center', alpha=row_alpha)

        # ── 最终结论（冲击式出现）──
        conclusion_t = 4.0
        conc_alpha = min(1.0, max(0, (t - conclusion_t) / 0.5))

        if t > conclusion_t - 0.1:
            # 结论框背景
            conc_y = start_y - len(findings) * row_spacing - 0.04

            # 装饰横线
            ax.plot([0.15, 0.85], [conc_y + 0.05, conc_y + 0.05],
                    color=tuple(c / 255 for c in COLOR_ACCENT),
                    linewidth=0.8, alpha=conc_alpha * 0.6,
                    transform=ax.transAxes)

            # 结论主文字
            ax.text(0.5, conc_y - 0.01, 'Geometric Phase Works',
                    transform=ax.transAxes,
                    fontsize=20, fontweight='bold',
                    color=tuple(c / 255 for c in COLOR_TEXT_HIGHLIGHT),
                    ha='center', va='center', alpha=conc_alpha)

            ax.text(0.5, conc_y - 0.07,
                    '— but real-world righting needs DDP & flexible spine',
                    transform=ax.transAxes,
                    fontsize=10, fontstyle='italic',
                    color=tuple(c / 255 for c in COLOR_TEXT_SECONDARY),
                    ha='center', va='center',
                    alpha=conc_alpha * 0.9)

        # ── 底部标签 ──
        footer_alpha = min(1.0, max(0, (t - 0.5) / 0.3))
        if t > total / FPS - 0.8:
            footer_alpha *= min(1.0, (total / FPS - t) / 0.8)

        ax.text(0.5, 0.08, 'Open Science Hackathon 2026',
                transform=ax.transAxes,
                fontsize=9, fontstyle='italic',
                color=tuple(c / 255 for c in COLOR_TEXT_HIGHLIGHT),
                ha='center', va='center', alpha=footer_alpha * 0.8)

        fig.canvas.draw()
        frame = np.array(fig.canvas.renderer.buffer_rgba())[:, :, :3]
        plt.close(fig)
        frames.append(frame.astype(np.uint8))

    # 添加进度条
    result = []
    for f in frames:
        result.append(add_progress_bar(f, 8, "Conclusion"))
    return result


# ═══════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════

def assemble_with_transitions(scene_list):
    """
    将多个场景用交叉淡入淡出连接起来。
    scene_list: [(name, frames), ...]
    """
    if not scene_list:
        return []

    result = scene_list[0][1]
    for name, frames in scene_list[1:]:
        result = cross_fade(result, frames)
    return result


def main():
    print("=" * 60)
    print("生成 Research Film v2 (升级版)...")
    print("=" * 60)

    # 初始化渲染器
    model0 = mujoco.MjModel.from_xml_path(
        os.path.join(BASE_DIR, "models", "quadruped_3d.xml"))
    renderer = mujoco.Renderer(model0, height=HEIGHT, width=WIDTH)

    scenes = []

    # 1. 标题
    scenes.append(("Title", generate_title_scene()))

    # 2. Chapter 1: 2D Model
    scenes.append(("Ch1 Card", generate_chapter_card(
        1, "The 2D Model", "A minimal planar quadruped")))
    scenes.append(("2D Free Fall", generate_2d_free_fall_scene(renderer)))
    scenes.append(("2D Controlled", generate_2d_controlled_scene(renderer)))

    # 3. Chapter 2: 3D Quadruped
    scenes.append(("Ch2 Card", generate_chapter_card(
        2, "Enter the Third Dimension", "12-DOF quadruped robot")))
    scenes.append(("3D Reveal", generate_3d_reveal_scene(renderer)))

    # 4. Chapter 3: Paddle Mode
    scenes.append(("Ch3 Card", generate_chapter_card(
        3, "Paddle Mode", "3D geometric phase in action")))
    scenes.append(("Paddle Mode", generate_paddle_mode_scene(renderer)))

    # 5. Chapter 4: Gravity Challenge
    scenes.append(("Ch4 Card", generate_chapter_card(
        4, "Gravity Challenge", "Can it right itself from a 3m fall?")))
    scenes.append(("Gravity Fall", generate_gravity_fall_scene(renderer)))

    # 6. Chapter 5: Mini Cheetah
    scenes.append(("Ch5 Card", generate_chapter_card(
        5, "Mini Cheetah", "Toward real-world righting with DDP")))
    scenes.append(("Mini Cheetah", generate_mini_cheetah_scene(renderer)))

    # 7. 结论
    scenes.append(("Conclusion", generate_conclusion_scene()))

    # 用转场连接所有场景
    print(f"\n▶ 应用淡入淡出转场（{FADE_FRAMES}帧）...")
    all_frames = assemble_with_transitions(scenes)

    # 合成视频
    print(f"\n▶ 合成视频（共 {len(all_frames)} 帧）...")
    imageio.mimsave(VIDEO_PATH, all_frames, fps=FPS, quality=8, macro_block_size=1)

    duration = len(all_frames) / FPS
    size_mb = os.path.getsize(VIDEO_PATH) / 1024 / 1024

    print(f"  ✓ 视频已保存: {VIDEO_PATH}")
    print(f"  时长: {duration:.1f}s")
    print(f"  大小: {size_mb:.1f} MB")
    print(f"  分辨率: {WIDTH}x{HEIGHT} @ {FPS}fps")

    print("\n" + "=" * 60)
    print("Research Film v2 生成完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
