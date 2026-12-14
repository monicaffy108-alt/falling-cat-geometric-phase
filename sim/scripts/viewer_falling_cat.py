"""
viewer_falling_cat.py — 猫咪翻身 3D 可视化（稳定版）

功能：
- 机器人从高空落下，腿部做周期运动
- 实时显示 pitch 角和时间
- 窗口不会闪退，关闭窗口才退出
- 可以用鼠标旋转视角观察

操作：
    左键拖动：旋转视角
    右键拖动：平移
    滚轮：缩放
    空格：暂停/继续
    R 键：重置（重新开始下落）
    关闭窗口：退出
"""

import mujoco
from mujoco_viewer import MujocoViewer
import glfw
import numpy as np
import os
import sys

# ============================================================
# 路径
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "planar_quadruped_2d.xml")


def quat_to_pitch(quat):
    w, x, y, z = quat
    sin_pitch = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    return np.arcsin(sin_pitch)


def reset_robot(model, data, initial_height=2.5, initial_pitch=-np.pi/2):
    """重置机器人状态"""
    data.qpos = np.zeros(model.nq)
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    
    data.qpos[2] = initial_height
    data.qpos[3] = np.cos(initial_pitch / 2)
    data.qpos[5] = np.sin(initial_pitch / 2)
    
    data.qpos[7] = -0.3
    data.qpos[8] = -0.8
    data.qpos[9] = 0.3
    data.qpos[10] = -0.8
    
    mujoco.mj_forward(model, data)


def main():
    print("=" * 60)
    print("🐱 Falling Cat Robot — Geometric Phase Demo")
    print("=" * 60)
    
    # 加载模型
    print("\n加载模型...")
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    print(f"  ✓ {model.nbody} bodies, {model.nu} actuators")
    
    # 初始状态
    reset_robot(model, data, initial_height=2.5, initial_pitch=-np.pi/2)
    
    # 创建 viewer
    print("\n创建 3D 窗口...")
    try:
        viewer = MujocoViewer(
            model, data,
            mode='window',
            title='Falling Cat - Geometric Phase',
            width=1200,
            height=800,
        )
    except Exception as e:
        print(f"✗ Viewer 创建失败: {e}")
        print("\n尝试修复...")
        # 如果失败，试试不带特定尺寸
        viewer = MujocoViewer(model, data, mode='window')
    
    print("  ✓ 窗口已创建！")
    
    # 控制参数
    frequency = 2.5       # 腿部运动频率 Hz
    amplitude = 0.75      # 运动幅度 rad
    pd_kp = 30.0          # PD 增益
    pd_kd = 1.5
    
    base_fh, base_fk = -0.3, -0.8
    base_bh, base_bk = 0.3, -0.8
    
    paused = False
    sim_time = 0.0
    dt = model.opt.timestep
    window = viewer.window
    
    # 设置初始视角（从侧面看，好看清 2D 平面运动）
    # 用 MuJoCo 的相机参数
    viewer.cam.azimuth = 90     # 从 Y 轴方向看（侧视图）
    viewer.cam.elevation = 0    # 平视
    viewer.cam.distance = 3.5   # 距离
    viewer.cam.lookat[:] = [0, 0, 1.5]  # 看向的点
    
    print("\n" + "=" * 60)
    print("🎮 操作说明")
    print("=" * 60)
    print("  🖱️  左键拖动 → 旋转视角")
    print("  🖱️  右键拖动 → 平移")
    print("  🖱️  滚轮 → 缩放")
    print("  ⌨️  空格 → 暂停/继续")
    print("  ⌨️  R 键 → 重置（重新开始）")
    print("  ❌ 关闭窗口 → 退出")
    print("=" * 60)
    print()
    
    # 键盘回调
    def key_callback(window, key, scancode, action, mods):
        nonlocal paused
        if action == glfw.PRESS:
            if key == glfw.KEY_SPACE:
                paused = not paused
                print(f"  {'⏸ 暂停' if paused else '▶ 继续'}")
            elif key == glfw.KEY_R:
                reset_robot(model, data)
                sim_time = 0.0
                print("  🔄 已重置")
    
    glfw.set_key_callback(window, key_callback)
    
    # 主循环
    frame = 0
    try:
        while not glfw.window_should_close(window):
            if not paused:
                # 生成腿部轨迹
                omega = 2 * np.pi * frequency
                s1 = amplitude * np.sin(omega * sim_time)
                s2 = amplitude * np.sin(omega * sim_time + np.pi / 2)
                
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
                sim_time += dt
            
            viewer.render()
            frame += 1
            
            # 定期打印状态
            if frame % 500 == 0:
                pitch = np.degrees(quat_to_pitch(data.qpos[3:7]))
                z = data.qpos[2]
                status = "⏸" if paused else "▶"
                print(f"  {status} t={sim_time:.2f}s  pitch={pitch:+.1f}°  z={z:.2f}m")
        
        print(f"\n仿真结束，运行了 {sim_time:.2f} 秒")
        
    except Exception as e:
        print(f"\n⚠️ 运行出错: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            viewer.close()
        except:
            pass
    
    print("👋 再见！")


if __name__ == "__main__":
    main()
