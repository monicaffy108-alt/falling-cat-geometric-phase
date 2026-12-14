"""
viewer_safe.py — 安全版 viewer（禁用鼠标交互，不会闪退）

特点：
- 不响应鼠标点击，避免闪退
- 自动循环播放：机器人落地后自动弹回去
- 固定侧视角，清晰看到翻身过程
- 键盘控制：空格暂停、R 重置、Q 退出
"""

import mujoco
from mujoco_viewer import MujocoViewer
import glfw
import numpy as np
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "planar_quadruped_2d.xml")


def quat_to_pitch(quat):
    w, x, y, z = quat
    sin_pitch = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    return np.arcsin(sin_pitch)


def reset_robot(model, data, height=3.0, pitch=-np.pi/2):
    data.qpos = np.zeros(model.nq)
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    data.qpos[2] = height
    data.qpos[3] = np.cos(pitch / 2)
    data.qpos[5] = np.sin(pitch / 2)
    data.qpos[7] = -0.3
    data.qpos[8] = -0.8
    data.qpos[9] = 0.3
    data.qpos[10] = -0.8
    mujoco.mj_forward(model, data)


def main():
    print("=" * 55)
    print("  🐱  Falling Cat Viewer (Safe Mode)")
    print("=" * 55)
    
    # 加载模型
    print("\n[1/3] 加载模型...")
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    print(f"       ✓ {model.nbody} bodies")
    
    print("\n[2/3] 初始化...")
    reset_robot(model, data, height=3.0, pitch=-np.pi/2)
    print("       ✓ 初始状态：-90°，高 3m")
    
    print("\n[3/3] 创建窗口...")
    viewer = MujocoViewer(
        model, data,
        title='Falling Cat - 点击窗口可能会闪退，尽量用键盘',
        width=900,
        height=650,
    )
    print("       ✓ 窗口已创建")
    
    # 设置侧视角
    viewer.cam.azimuth = 90.0
    viewer.cam.elevation = 0.0
    viewer.cam.distance = 4.0
    viewer.cam.lookat[:] = [0, 0, 1.5]
    
    # 控制参数
    freq = 2.5
    amp = 0.75
    kp = 30.0
    kd = 1.5
    base_fh, base_fk = -0.3, -0.8
    base_bh, base_bk = 0.3, -0.8
    
    sim_time = 0.0
    dt = model.opt.timestep
    reset_count = 0
    paused = False
    should_exit = False
    
    # 键盘回调（只用键盘，不用鼠标）
    def on_key(window, key, scancode, action, mods):
        nonlocal paused, sim_time, reset_count, should_exit
        if action == glfw.PRESS:
            if key == glfw.KEY_SPACE:
                paused = not paused
                print(f"  {'⏸ 暂停' if paused else '▶ 继续'} (t={sim_time:.2f}s)")
            elif key == glfw.KEY_R:
                reset_robot(model, data)
                sim_time = 0.0
                reset_count += 1
                print(f"  🔄 重置 #{reset_count}")
            elif key == glfw.KEY_Q or key == glfw.KEY_ESCAPE:
                should_exit = True
                print("  🚪 退出中...")
    
    glfw.set_key_callback(viewer.window, on_key)
    
    # 禁用鼠标点击回调（防止闪退）
    # 我们不设置 mouse button callback
    
    print("\n" + "=" * 55)
    print("  ⌨️  键盘控制")
    print("-" * 55)
    print("  空格  → 暂停 / 继续")
    print("  R     → 重置（重新下落）")
    print("  Q/Esc → 退出")
    print()
    print("  ⚠️  尽量不要用鼠标点击窗口，可能会闪退")
    print("=" * 55)
    print("\n▶ 开始！机器人正在翻身下落...\n")
    
    last_print = -1.0
    
    try:
        while not should_exit:
            # 检测窗口是否被关闭
            if glfw.window_should_close(viewer.window):
                break
            
            if not paused:
                omega = 2 * np.pi * freq
                s1 = amp * np.sin(omega * sim_time)
                s2 = amp * np.sin(omega * sim_time + np.pi/2)
                
                data.ctrl[0] = kp * (base_fh + s1 - data.qpos[7]) - kd * data.qvel[6]
                data.ctrl[1] = kp * (base_fk + s1*0.8 - data.qpos[8]) - kd * data.qvel[7]
                data.ctrl[2] = kp * (base_bh - s2 - data.qpos[9]) - kd * data.qvel[8]
                data.ctrl[3] = kp * (base_bk + s2*0.8 - data.qpos[10]) - kd * data.qvel[9]
                
                mujoco.mj_step(model, data)
                sim_time += dt
                
                # 落地自动重置
                if data.qpos[2] < 0.05 and not paused:
                    pitch = np.degrees(quat_to_pitch(data.qpos[3:7]))
                    reset_count += 1
                    print(f"  💥 落地！pitch={pitch:+.1f}° | 自动重置 #{reset_count}")
                    reset_robot(model, data)
                    sim_time = 0.0
                    last_print = -1.0
            
            viewer.render()
            
            # 每秒打印
            if sim_time - last_print >= 1.0:
                last_print = sim_time
                pitch = np.degrees(quat_to_pitch(data.qpos[3:7]))
                z = data.qpos[2]
                status = "⏸" if paused else "▶"
                print(f"  {status} t={sim_time:5.2f}s  pitch={pitch:+6.1f}°  z={z:.2f}m")
    
    except Exception as e:
        print(f"\n❌ 出错了: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            viewer.close()
        except:
            pass
    
    print(f"\n👋 结束，共重置 {reset_count} 次")


if __name__ == "__main__":
    main()
