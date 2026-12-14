"""
viewer_demo.py — MuJoCo 3D Viewer（修复版）

修复了以下问题：
1. 使用正确的 MujocoViewer API
2. 加上 try/except 显示详细错误
3. 使用 glfw.window_should_close 判断窗口状态

用法：
    cd sim/scripts
    python viewer_demo.py
"""

import mujoco
from mujoco_viewer import MujocoViewer
import glfw
import numpy as np
import os
import sys
import traceback

# ============================================================
# 路径设置
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "planar_quadruped_2d.xml")

def main():
    print("=" * 60)
    print("MuJoCo 3D Viewer")
    print("=" * 60)
    
    try:
        # 1. 加载模型
        print("\n[1/4] 加载模型...")
        model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        data = mujoco.MjData(model)
        print(f"  ✓ 模型加载成功: {model.nbody} 个 body, {model.njnt} 个关节")
        
        # 2. 设置初始状态
        print("\n[2/4] 设置初始状态...")
        data.qpos = np.zeros(model.nq)
        data.qpos[2] = 2.0  # 高度 2 米
        
        # pitch = -45°（先设成这样，好看清结构）
        initial_pitch = -np.pi / 4
        data.qpos[3] = np.cos(initial_pitch / 2)  # w
        data.qpos[5] = np.sin(initial_pitch / 2)  # y
        
        # 关节角度
        data.qpos[7] = -0.3    # front_hip
        data.qpos[8] = -0.8    # front_knee
        data.qpos[9] = 0.3     # back_hip
        data.qpos[10] = -0.8   # back_knee
        
        mujoco.mj_forward(model, data)
        print("  ✓ 初始状态设置完成")
        
        # 3. 创建 viewer
        print("\n[3/4] 创建 3D 窗口...")
        viewer = MujocoViewer(
            model, data,
            mode='window',
            title='Falling Cat Robot - Geometric Phase',
            width=1024,
            height=768,
        )
        print("  ✓ Viewer 创建成功！窗口应该已经弹出")
        
        # 4. 运行仿真循环
        print("\n[4/4] 运行仿真...")
        print("\n操作说明：")
        print("  🖱️  左键拖动 → 旋转视角")
        print("  🖱️  右键拖动 → 平移")
        print("  🖱️  滚轮 → 缩放")
        print("  ❌ 关闭窗口 → 退出")
        print()
        
        # 控制参数
        frequency = 2.5
        amplitude = 0.7
        pd_kp = 25.0
        pd_kd = 1.0
        
        base_fh, base_fk = -0.3, -0.8
        base_bh, base_bk = 0.3, -0.8
        
        t = 0.0
        dt = model.opt.timestep
        frame_count = 0
        
        # 获取 glfw 窗口（用于判断是否关闭）
        window = viewer.window
        
        while not glfw.window_should_close(window):
            omega = 2 * np.pi * frequency
            s1 = amplitude * np.sin(omega * t)
            s2 = amplitude * np.sin(omega * t + np.pi / 2)
            
            # 目标关节角度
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
            t += dt
            frame_count += 1
            
            viewer.render()
            
            # 每 1000 帧打印一次状态
            if frame_count % 1000 == 0:
                pitch = np.degrees(np.arcsin(np.clip(2.0*(data.qpos[3]*data.qpos[5] - data.qpos[6]*data.qpos[4]), -1, 1)))
                print(f"  t={t:.2f}s  pitch={pitch:.1f}°  z={data.qpos[2]:.2f}m")
        
        viewer.close()
        print(f"\n仿真结束，共运行 {t:.2f} 秒 ({frame_count} 步)")
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        print("\n详细错误信息：")
        traceback.print_exc()
        print("\n💡 可能的解决办法：")
        print("  1. 确保你是在本地终端运行，不是远程 SSH")
        print("  2. macOS 上需要给终端『屏幕录制』或『辅助功能』权限")
        print("  3. 试试用 pythonw 代替 python 运行")
        print("  4. 或者使用 animate_matplotlib.py（matplotlib 版本，更稳定）")
        sys.exit(1)

if __name__ == "__main__":
    main()
