"""
viewer_3d_paddle.py — 3D 四足机器人 Paddle 模式可视化

用法：
  cd sim/scripts
  python viewer_3d_paddle.py

键盘控制：
  空格  — 暂停/继续
  M 键  — 切换模式 (paddle / tuck_twist / wobble)
  R 键  — 重置
  Q/Esc — 退出
  +/-   — 加快/减慢速度
  
⚠️ 尽量不要用鼠标点击窗口，可能会闪退
"""

import mujoco
from mujoco_viewer import MujocoViewer
import glfw
import numpy as np
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "quadruped_3d.xml")


def get_targets(t, mode, speed_scale=1.0):
    """计算各关节目标角度"""
    
    targets = {}
    
    if mode == 'paddle':
        freq = 2.0 * speed_scale
        phase = 2 * np.pi * freq * t
        amp_abd = 0.4
        amp_flex = 0.3
        
        targets['FR_hip_abd']  = amp_abd * np.sin(phase) + 0.2
        targets['FR_hip_flex'] = -0.5 + amp_flex * np.cos(phase)
        
        targets['FL_hip_abd']  = -amp_abd * np.sin(phase) - 0.2
        targets['FL_hip_flex'] = -0.5 + amp_flex * np.cos(phase + np.pi)
        
        targets['BR_hip_abd']  = amp_abd * np.sin(phase + np.pi) + 0.2
        targets['BR_hip_flex'] = 0.5 + amp_flex * np.cos(phase + np.pi)
        
        targets['BL_hip_abd']  = -amp_abd * np.sin(phase + np.pi) - 0.2
        targets['BL_hip_flex'] = 0.5 + amp_flex * np.cos(phase)
        
        targets['FR_knee'] = -1.0
        targets['FL_knee'] = -1.0
        targets['BR_knee'] = -1.0
        targets['BL_knee'] = -1.0
    
    elif mode == 'tuck_twist':
        freq = 1.5 * speed_scale
        phase = 2 * np.pi * freq * t
        
        front_tuck = 0.5 * (1 + np.sin(phase))
        back_tuck = 0.5 * (1 - np.sin(phase))
        
        targets['FR_hip_abd'] = 0.6 * (1 - front_tuck)
        targets['FL_hip_abd'] = -0.6 * (1 - front_tuck)
        targets['BR_hip_abd'] = 0.2 + 0.5 * back_tuck
        targets['BL_hip_abd'] = -0.2 - 0.5 * back_tuck
        
        targets['FR_knee'] = -0.8 - 0.8 * front_tuck
        targets['FL_knee'] = -0.8 - 0.8 * front_tuck
        targets['BR_knee'] = -0.8 - 0.8 * (1 - back_tuck)
        targets['BL_knee'] = -0.8 - 0.8 * (1 - back_tuck)
        
        twist = 0.2 * np.sin(phase)
        targets['FR_hip_flex'] = -0.5 + twist * 0.5
        targets['FL_hip_flex'] = -0.5 - twist * 0.5
        targets['BR_hip_flex'] = 0.5 - twist * 0.5
        targets['BL_hip_flex'] = 0.5 + twist * 0.5
    
    elif mode == 'wobble':
        freq = 1.0 * speed_scale
        phase = 2 * np.pi * freq * t
        abd = 0.5 * np.sin(phase)
        
        targets['FR_hip_abd'] = abd + 0.2
        targets['FL_hip_abd'] = -abd - 0.2
        targets['BR_hip_abd'] = abd + 0.2
        targets['BL_hip_abd'] = -abd - 0.2
        
        targets['FR_hip_flex'] = -0.5
        targets['FL_hip_flex'] = -0.5
        targets['BR_hip_flex'] = 0.5
        targets['BL_hip_flex'] = 0.5
        targets['FR_knee'] = -1.2
        targets['FL_knee'] = -1.2
        targets['BR_knee'] = -1.2
        targets['BL_knee'] = -1.2
    
    return targets


def main():
    print("=" * 55)
    print("  🐱  3D Quadruped — Paddle Mode Viewer")
    print("=" * 55)
    
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    
    # 零重力
    model.opt.gravity[:] = [0, 0, 0]
    
    # 初始：仰面朝天
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 2.0
    roll0 = np.pi
    data.qpos[3] = np.cos(roll0/2)
    data.qpos[4] = np.sin(roll0/2)
    data.qpos[5] = 0.0
    data.qpos[6] = 0.0
    
    # 初始关节
    initial = {
        'FR_hip_abd': 0.3, 'FR_hip_flex': -0.5, 'FR_knee': -1.2,
        'FL_hip_abd': -0.3, 'FL_hip_flex': -0.5, 'FL_knee': -1.2,
        'BR_hip_abd': 0.3, 'BR_hip_flex': 0.5, 'BR_knee': -1.2,
        'BL_hip_abd': -0.3, 'BL_hip_flex': 0.5, 'BL_knee': -1.2,
    }
    joint_names = [
        'FR_hip_abd', 'FR_hip_flex', 'FR_knee',
        'FL_hip_abd', 'FL_hip_flex', 'FL_knee',
        'BR_hip_abd', 'BR_hip_flex', 'BR_knee',
        'BL_hip_abd', 'BL_hip_flex', 'BL_knee',
    ]
    for i, name in enumerate(joint_names):
        data.qpos[7 + i] = initial[name]
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)
    
    viewer = MujocoViewer(
        model, data,
        title='3D Quadruped - Geometric Phase Demo',
        width=1000, height=700,
    )
    
    # 视角
    viewer.cam.azimuth = -45.0
    viewer.cam.elevation = 15.0
    viewer.cam.distance = 3.5
    viewer.cam.lookat[:] = [0, 0, 1.5]
    
    # 状态
    modes = ['paddle', 'tuck_twist', 'wobble']
    mode_idx = 0
    paused = False
    should_exit = False
    speed_scale = 1.0
    sim_time = 0.0
    dt = model.opt.timestep
    kp, kd = 50.0, 2.0
    
    # 键盘回调
    def on_key(window, key, scancode, action, mods):
        nonlocal paused, mode_idx, should_exit, speed_scale, sim_time
        if action == glfw.PRESS:
            if key == glfw.KEY_SPACE:
                paused = not paused
                print(f"  {'⏸ 暂停' if paused else '▶ 继续'} (t={sim_time:.2f}s)")
            elif key == glfw.KEY_M:
                mode_idx = (mode_idx + 1) % len(modes)
                print(f"  🔄 切换模式: {modes[mode_idx]}")
            elif key == glfw.KEY_R:
                # 重置
                data.qpos = np.zeros(model.nq)
                data.qpos[2] = 2.0
                data.qpos[3] = np.cos(roll0/2)
                data.qpos[4] = np.sin(roll0/2)
                for i, name in enumerate(joint_names):
                    data.qpos[7+i] = initial[name]
                data.qvel = np.zeros(model.nv)
                data.ctrl = np.zeros(model.nu)
                mujoco.mj_forward(model, data)
                sim_time = 0.0
                print("  🔄 重置")
            elif key == glfw.KEY_Q or key == glfw.KEY_ESCAPE:
                should_exit = True
                print("  🚪 退出")
            elif key == glfw.KEY_EQUAL or key == glfw.KEY_RIGHT:
                speed_scale = min(speed_scale * 1.2, 5.0)
                print(f"  ⚡ 速度: {speed_scale:.1f}x")
            elif key == glfw.KEY_MINUS or key == glfw.KEY_LEFT:
                speed_scale = max(speed_scale / 1.2, 0.2)
                print(f"  🐢 速度: {speed_scale:.1f}x")
    
    glfw.set_key_callback(viewer.window, on_key)
    
    print("\n" + "=" * 55)
    print("  ⌨️  键盘控制")
    print("-" * 55)
    print("  空格   → 暂停/继续")
    print("  M      → 切换模式 (paddle/tuck/wobble)")
    print("  R      → 重置")
    print("  +/-    → 加速/减速")
    print("  Q/Esc  → 退出")
    print()
    print("  ⚠️  尽量不要用鼠标点击窗口")
    print("=" * 55)
    print(f"\n▶ 当前模式: {modes[mode_idx]}")
    print("  机器人正在做几何相位翻身...\n")
    
    last_print = 0.0
    
    try:
        while not should_exit:
            if glfw.window_should_close(viewer.window):
                break
            
            if not paused:
                # 跑几步再 render（更快）
                for _ in range(5):
                    targets = get_targets(sim_time, modes[mode_idx], speed_scale)
                    for i, name in enumerate(joint_names):
                        pos = data.qpos[7 + i]
                        vel = data.qvel[6 + i]
                        data.ctrl[i] = kp * (targets[name] - pos) - kd * vel
                    
                    mujoco.mj_step(model, data)
                    sim_time += dt
            
            viewer.render()
            
            # 每秒打印状态
            if sim_time - last_print >= 2.0:
                last_print = sim_time
                # 用四元数算 roll
                w, x, y, z = data.qpos[3:7]
                sinr_cosp = 2 * (w*x + y*z)
                cosr_cosp = 1 - 2 * (x*x + y*y)
                roll = np.degrees(np.arctan2(sinr_cosp, cosr_cosp))
                print(f"  t={sim_time:5.1f}s  roll={roll:+7.1f}°  mode={modes[mode_idx]}")
    
    except Exception as e:
        print(f"\n❌ 错误: {e}")
    finally:
        try:
            viewer.close()
        except:
            pass
    
    print("\n👋 结束")


if __name__ == "__main__":
    main()
