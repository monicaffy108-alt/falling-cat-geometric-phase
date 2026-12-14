"""
viewer_v2.py — 超稳定版 3D viewer

这次用最朴素的方式保证窗口不闪退：
- 不用 glfw.window_should_close
- 用一个变量控制循环
- 加详细的状态打印
- 机器人落地后自动重置（无限循环看）
"""

import mujoco
from mujoco_viewer import MujocoViewer
import glfw
import numpy as np
import os
import sys
import time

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
    print("  🐱  Falling Cat Robot 3D Viewer")
    print("=" * 55)
    
    # 1. 加载模型
    print("\n[1/3] 加载 MuJoCo 模型...")
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    print(f"       成功：{model.nbody} 个 body, {model.njnt} 个关节")
    
    # 2. 初始化机器人
    print("\n[2/3] 初始化机器人状态...")
    reset_robot(model, data, height=3.0, pitch=-np.pi/2)
    print("       成功：初始高度 3.0m，仰面朝天 (-90°)")
    
    # 3. 创建 viewer
    print("\n[3/3] 创建 3D 窗口...")
    print("       （如果窗口没弹出来，看看 Dock 栏）")
    
    viewer = MujocoViewer(
        model, data,
        title='Falling Cat - Geometric Phase Demo',
        width=1000,
        height=700,
    )
    print("       ✓ 窗口创建完成！")
    
    # 设置初始视角：从侧面看（侧视图）
    viewer.cam.azimuth = 90.0     # 绕 Z 轴旋转 90°，看向 X-Z 平面
    viewer.cam.elevation = 0.0    # 平视
    viewer.cam.distance = 4.0     # 距离
    viewer.cam.lookat[0] = 0.0
    viewer.cam.lookat[1] = 0.0
    viewer.cam.lookat[2] = 1.5
    
    # 控制参数
    freq = 2.5     # Hz
    amp = 0.75     # rad
    kp = 30.0
    kd = 1.5
    base_fh, base_fk = -0.3, -0.8
    base_bh, base_bk = 0.3, -0.8
    
    sim_time = 0.0
    dt = model.opt.timestep
    reset_count = 0
    running = True
    
    print("\n" + "=" * 55)
    print("  🎮  操作指南")
    print("-" * 55)
    print("  鼠标左键  → 旋转视角")
    print("  鼠标右键  → 平移视角")
    print("  滚轮      → 缩放")
    print("  空格键    → 暂停 / 继续")
    print("  R 键      → 重置（重新下落）")
    print("  关闭窗口  → 退出程序")
    print("=" * 55)
    print("\n▶ 仿真开始！机器人正在下落 + 翻身...\n")
    
    # 键盘回调
    paused = False
    
    def on_key(window, key, scancode, action, mods):
        nonlocal paused, sim_time, reset_count
        if action == glfw.PRESS:
            if key == glfw.KEY_SPACE:
                paused = not paused
                print(f"  {'⏸  暂停' if paused else '▶  继续'}  (t={sim_time:.2f}s)")
            elif key == glfw.KEY_R:
                reset_robot(model, data)
                sim_time = 0.0
                reset_count += 1
                print(f"  🔄 重置 #{reset_count}")
    
    glfw.set_key_callback(viewer.window, on_key)
    
    # 主循环
    last_print = 0.0
    
    try:
        while True:
            # 检查窗口是否还活着（通过 viewer 是否还能 render）
            try:
                viewer.render()
            except:
                print("\n窗口已关闭")
                break
            
            if not paused:
                # 腿部轨迹
                omega = 2 * np.pi * freq
                s1 = amp * np.sin(omega * sim_time)
                s2 = amp * np.sin(omega * sim_time + np.pi/2)
                
                # PD 控制
                data.ctrl[0] = kp * (base_fh + s1 - data.qpos[7]) - kd * data.qvel[6]
                data.ctrl[1] = kp * (base_fk + s1*0.8 - data.qpos[8]) - kd * data.qvel[7]
                data.ctrl[2] = kp * (base_bh - s2 - data.qpos[9]) - kd * data.qvel[8]
                data.ctrl[3] = kp * (base_bk + s2*0.8 - data.qpos[10]) - kd * data.qvel[9]
                
                mujoco.mj_step(model, data)
                sim_time += dt
                
                # 如果落地了，自动重置（让你能反复看）
                if data.qpos[2] < 0.05 and not paused:
                    pitch = np.degrees(quat_to_pitch(data.qpos[3:7]))
                    reset_count += 1
                    print(f"  💥 落地！最终 pitch={pitch:+.1f}°  |  自动重置 #{reset_count}")
                    reset_robot(model, data)
                    sim_time = 0.0
            
            # 每秒打印一次状态
            if sim_time - last_print >= 0.5:
                last_print = sim_time
                pitch = np.degrees(quat_to_pitch(data.qpos[3:7]))
                z = data.qpos[2]
                print(f"  t={sim_time:5.2f}s  pitch={pitch:+6.1f}°  z={z:.2f}m")
    
    except KeyboardInterrupt:
        print("\n\n⏹  用户中断")
    except Exception as e:
        print(f"\n\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            viewer.close()
        except:
            pass
    
    print("\n👋 程序结束")
    print(f"   共重置 {reset_count} 次")


if __name__ == "__main__":
    main()
