#!/usr/bin/env python3
"""
生成 iLQR 优化轨迹的视频
用法: python sim/scripts/16b_render_video.py
"""

import mujoco
import numpy as np
import os
import sys
import time
import subprocess
import tempfile

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# 加载之前 iLQR 保存的结果... 不，我们直接跑 iLQR 然后渲染
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ddpm_ilqr import iLQR, quat_mult, quat_inv, rotation_about_axis  # 不对，文件名是 16_ddp_ilqr

# 直接 import 脚本里的类
import importlib.util
spec = importlib.util.spec_from_file_location("ddp_ilqr", 
    os.path.join(os.path.dirname(__file__), "16_ddp_ilqr.py"))
ddp_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ddp_module)

iLQR = ddp_module.iLQR


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='spine')
    parser.add_argument('--mode', default='pitch', choices=['pitch', 'roll'])
    parser.add_argument('--iterations', type=int, default=30)
    parser.add_argument('--horizon', type=int, default=250)
    parser.add_argument('--frequency', type=float, default=2.0)
    parser.add_argument('--amplitude', type=float, default=0.5)
    parser.add_argument('--output', default='')
    parser.add_argument('--speed', type=float, default=0.5, help='Playback speed (0.5 = half speed)')
    args = parser.parse_args()
    
    print("=" * 60)
    print("  Rendering iLQR optimized trajectory video")
    print("=" * 60)
    
    # 加载模型
    model_map = {
        'spine': 'quadruped_3d_spine.xml',
        'mini_cheetah': 'mini_cheetah_v2.xml',
    }
    model_path = os.path.join(MODELS_DIR, model_map.get(args.model, args.model + '.xml'))
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    print(f"  Model: {args.model} ({model.nq} qpos, {model.nv} qvel, {model.nu} ctrl)")
    
    # 初始姿态
    if args.mode == 'pitch':
        data.qpos[3:7] = [0, 0, 1, 0]
    else:
        data.qpos[3:7] = [0, 1, 0, 0]
    mujoco.mj_forward(model, data)
    
    dt = model.opt.timestep
    
    # iLQR 优化
    print(f"  Running iLQR optimization ({args.iterations} iterations)...")
    ilqr = iLQR(model, data, mode=args.mode, horizon=args.horizon)
    ilqr.set_initial_state(data.qpos, data.qvel)
    
    # 初始化控制
    spine_actuators = []
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        if name and 'spine' in name:
            spine_actuators.append((i, name))
    
    for t in range(args.horizon):
        phase = 2 * np.pi * args.frequency * t * dt
        for idx, name in spine_actuators:
            if args.mode == 'pitch' and 'pitch' in name:
                ilqr.U[t, idx] = args.amplitude * 5 * np.sin(phase)
            elif args.mode == 'roll' and 'roll' in name:
                ilqr.U[t, idx] = args.amplitude * 0.7 * 5 * np.sin(phase)
    
    baseline_cost, baseline_rot = ilqr.rollout()
    print(f"  Baseline: {np.degrees(baseline_rot):+.2f}°/cycle")
    
    history = ilqr.optimize(n_iter=args.iterations, verbose=False)
    final_rot = history['rotation'][-1]
    print(f"  Optimized: {np.degrees(final_rot):+.2f}°/cycle "
          f"({(np.degrees(final_rot)-np.degrees(baseline_rot))/abs(np.degrees(baseline_rot))*100:+.0f}%)")
    
    # 渲染视频
    print(f"\n  Rendering video...")
    
    # 创建渲染器
    width, height = 800, 600
    renderer = mujoco.Renderer(model, height, width)
    
    # 相机设置
    camera = mujoco.MjvCamera()
    camera.distance = 2.5
    camera.elevation = -15
    camera.azimuth = 60
    camera.lookat = np.array([0, 0, 1.2])
    
    # 场景
    scene = mujoco.MjvScene(model, maxgeom=100)
    option = mujoco.MjvOption()
    pert = mujoco.MjvPerturb()
    
    # 临时目录存帧
    tmp_dir = tempfile.mkdtemp(prefix='ilqr_frames_')
    print(f"  Temp frames: {tmp_dir}")
    
    # 重置
    data.qpos[:] = ilqr.q0
    data.qvel[:] = ilqr.v0
    mujoco.mj_forward(model, data)
    
    n_frames = args.horizon
    fps = int(1.0 / (dt / args.speed))
    
    # 每帧跳过多少步（控制输出大小）
    skip = max(1, int(1.0 / (dt * 30 / args.speed)))  # 目标 30 fps
    actual_fps = 1.0 / (dt * skip / args.speed)
    print(f"  Output: ~{actual_fps:.0f} fps, skip={skip}, frames={n_frames//skip}")
    
    frame_idx = 0
    for t in range(n_frames):
        data.ctrl[:] = ilqr.U[t]
        mujoco.mj_step(model, data)
        
        if t % skip == 0:
            renderer.update_scene(data, camera)
            img = renderer.render()
            
            # 保存为 PNG
            from PIL import Image
            img_pil = Image.fromarray(img)
            img_pil.save(os.path.join(tmp_dir, f'frame_{frame_idx:05d}.png'))
            frame_idx += 1
    
    print(f"  Rendered {frame_idx} frames")
    
    # 用 ffmpeg 合成视频
    out_path = args.output or os.path.join(RESULTS_DIR, f'16_ilqr_{args.model}_{args.mode}.mp4')
    
    try:
        cmd = [
            'ffmpeg', '-y',
            '-framerate', str(int(actual_fps)),
            '-i', os.path.join(tmp_dir, 'frame_%05d.png'),
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-crf', '20',
            out_path
        ]
        print(f"  Encoding video...")
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"  Video saved: {out_path}")
        
        # 清理临时文件
        import shutil
        shutil.rmtree(tmp_dir)
        
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"  ffmpeg error: {e}")
        print(f"  Frames saved in: {tmp_dir}")
        print(f"  You can view them manually or install ffmpeg.")
    
    renderer.close()
    print("\n  Done!")


if __name__ == '__main__':
    main()
