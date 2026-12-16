#!/usr/bin/env python3
"""
极简版 Viewer — 播放 iLQR 优化后的翻身轨迹
用法: python sim/scripts/viewer_ilqr.py
"""

import mujoco
import numpy as np
import os
import sys
import importlib.util

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# 加载 iLQR 类
spec = importlib.util.spec_from_file_location(
    'ddp_ilqr',
    os.path.join(os.path.dirname(__file__), '16_ddp_ilqr.py')
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
iLQR = mod.iLQR


def main():
    print("=" * 60)
    print("  iLQR Optimized Trajectory Viewer")
    print("=" * 60)
    
    # 加载模型
    model_path = os.path.join(MODELS_DIR, 'quadruped_3d_spine.xml')
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    print(f"  Model: quadruped_3d_spine.xml")
    print(f"  nq={model.nq}, nv={model.nv}, nu={model.nu}")
    
    # 初始姿态：背朝下，从 3m 高处落下
    data.qpos[2] = 3.0
    data.qpos[3:7] = [0, 0, 1, 0]  # pitch 180°
    mujoco.mj_forward(model, data)
    
    dt = model.opt.timestep
    horizon = 250
    
    # ====== iLQR 优化 ======
    print("\n  Running iLQR optimization (30 iterations)...")
    ilqr = iLQR(model, data, mode='pitch', horizon=horizon)
    ilqr.set_initial_state(data.qpos, data.qvel)
    
    # 找脊椎 pitch actuator
    spine_pitch_idx = None
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        if name and 'spine' in name and 'pitch' in name:
            spine_pitch_idx = i
            break
    
    # 正弦初始化
    if spine_pitch_idx is not None:
        for t in range(horizon):
            phase = 2 * np.pi * 2.0 * t * dt
            ilqr.U[t, spine_pitch_idx] = 0.5 * 5 * np.sin(phase)
    
    _, baseline_rot = ilqr.rollout()
    print(f"  Baseline:  {np.degrees(baseline_rot):+.2f} deg/cycle")
    
    history = ilqr.optimize(n_iter=30, verbose=False)
    final_rot = history['rotation'][-1]
    pct = (np.degrees(final_rot) - np.degrees(baseline_rot)) / abs(np.degrees(baseline_rot)) * 100
    print(f"  Optimized: {np.degrees(final_rot):+.2f} deg/cycle ({pct:+.1f}%)")
    
    # ====== Viewer ======
    print("\n  Launching viewer...")
    print("  Close window to quit")
    print("=" * 60)
    
    # 重置初始状态
    data.qpos[2] = 3.0
    data.qpos[3:7] = [0, 0, 1, 0]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    
    # 播放状态
    state = {'step': 0, 'cycle': 0}
    n_cycles = 3
    
    def callback(m, d):
        s = state['step']
        total = horizon * n_cycles
        if s < total:
            d.ctrl[:] = ilqr.U[s % horizon]
            state['step'] = s + 1
            if s % horizon == horizon - 1:
                state['cycle'] += 1
                print(f"    Cycle {state['cycle']}/{n_cycles} done")
    
    from mujoco import viewer
    viewer.launch(model, data, callback=callback)
    
    print(f"\n  Done! Played {state['cycle']} cycles.")


if __name__ == '__main__':
    main()
