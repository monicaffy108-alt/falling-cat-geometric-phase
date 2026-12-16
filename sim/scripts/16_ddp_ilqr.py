#!/usr/bin/env python3
"""
DDP / iLQR 轨迹优化 v2 —— 落猫翻身
======================================
使用 MuJoCo 有限差分实现 iLQR (Iterative LQR)，
寻找最优翻身轨迹，最大化每周期净旋转。

简化版：
  - 状态 = 关节位置 (nv 维误差状态) + 关节速度 (nv 维) = 2*nv 维
  - freejoint 不计入优化状态（当作刚体运动）
  - 控制 = 所有执行器

用法:
  python sim/scripts/16_ddp_ilqr.py --no-viewer
  python sim/scripts/16_ddp_ilqr.py
  python sim/scripts/16_ddp_ilqr.py --model mini_cheetah --mode roll

作者: Falling Cat Geometric Phase Team
"""

import mujoco
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import time
import argparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(RESULTS_DIR, exist_ok=True)


# ======================== 四元数工具 ========================
def quat_mult(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

def quat_inv(q):
    return np.array([q[0], -q[1], -q[2], -q[3]]) / (np.dot(q, q) + 1e-12)

def quat_angle(q):
    return 2 * np.arccos(np.clip(q[0], -1, 1))

def quat_axis(q):
    angle = quat_angle(q)
    if angle < 1e-8:
        return np.array([1, 0, 0])
    s = np.sin(angle / 2)
    return q[1:] / (s + 1e-12)

def rotation_about_axis(q, axis):
    angle = quat_angle(q)
    ax = quat_axis(q)
    dot = np.clip(np.dot(ax, axis), -1, 1)
    return angle * dot * np.sign(dot)


# ======================== iLQR ========================
class iLQR:
    """简化版 iLQR，以关节空间（除 freejoint 外）为优化状态"""
    
    def __init__(self, model, data, mode='pitch', horizon=200):
        self.model = model
        self.data = data
        self.mode = mode
        self.horizon = horizon
        self.dt = model.opt.timestep
        
        # 找到 freejoint 的 dof 数（通常是 6：3 平移 + 3 旋转）
        self.nv_free = 6  # freejoint 的速度维度
        self.nv_joint = model.nv - self.nv_free  # 关节速度维度
        self.nu = model.nu
        
        # 优化状态维度 = 关节位置 (nv_joint) + 关节速度 (nv_joint)
        self.nx = 2 * self.nv_joint
        
        # 旋转轴
        self.rot_axis = np.array([0, 1, 0]) if mode == 'pitch' else np.array([1, 0, 0])
        
        # 控制权重矩阵
        self.R = np.eye(self.nu) * 1e-4
        self.rot_weight = 20.0  # 旋转的代价权重（越大越重视旋转）
        
        # 轨迹存储
        self.U = np.zeros((horizon, self.nu))
        # 我们存完整的 qpos/qvel 用于回放
        self.qpos_traj = np.zeros((horizon + 1, model.nq))
        self.qvel_traj = np.zeros((horizon + 1, model.nv))
        
        # 初始状态
        self.q0 = None
        self.v0 = None
    
    def set_initial_state(self, qpos, qvel):
        self.q0 = qpos.copy()
        self.v0 = qvel.copy()
        self.qpos_traj[0] = qpos.copy()
        self.qvel_traj[0] = qvel.copy()
    
    def _get_joint_state(self, t):
        """获取时间 t 的关节状态（误差状态表示，排除 freejoint）"""
        # 关节位置：从 qpos 的第 7 个元素开始（3 平移 + 4 四元数 = 7）
        q_joint = self.qpos_traj[t, 7:]
        # 关节速度：从 qvel 的第 6 个元素开始（3 平移 + 3 旋转 = 6）
        v_joint = self.qvel_traj[t, 6:]
        return np.concatenate([q_joint, v_joint])
    
    def rollout(self, U=None):
        """前向仿真，返回代价和净旋转"""
        if U is None:
            U = self.U
        
        self.data.qpos[:] = self.q0
        self.data.qvel[:] = self.v0
        mujoco.mj_forward(self.model, self.data)
        
        self.qpos_traj[0] = self.data.qpos.copy()
        self.qvel_traj[0] = self.data.qvel.copy()
        
        initial_quat = self.data.qpos[3:7].copy()
        cost = 0.0
        
        for t in range(self.horizon):
            self.data.ctrl[:] = U[t]
            mujoco.mj_step(self.model, self.data)
            
            self.qpos_traj[t + 1] = self.data.qpos.copy()
            self.qvel_traj[t + 1] = self.data.qvel.copy()
            
            cost += 0.5 * U[t] @ self.R @ U[t]
        
        # 终端代价：负的净旋转
        final_quat = self.data.qpos[3:7].copy()
        rel_q = quat_mult(final_quat, quat_inv(initial_quat))
        total_rot = rotation_about_axis(rel_q, self.rot_axis)
        
        total_cost = cost - self.rot_weight * total_rot
        return total_cost, total_rot
    
    def _finite_diff(self, t, x, u):
        """
        计算 A = df/dx, B = df/du 的有限差分近似。
        x 是关节状态（2*nv_joint 维）
        """
        eps = 1e-6
        
        # 设置基准状态
        self.data.qpos[:] = np.asarray(self.qpos_traj[t])
        self.data.qvel[:] = np.asarray(self.qvel_traj[t])
        self.data.ctrl[:] = np.asarray(u)
        mujoco.mj_forward(self.model, self.data)
        acc0 = np.array(self.data.qacc).copy()  # 确保是 numpy 数组
        
        nx = 2 * self.nv_joint
        A = np.zeros((nx, nx))
        B = np.zeros((nx, self.nu))
        
        # ---- 对关节位置扰动 ----
        for i in range(self.nv_joint):
            # 扰动 qpos（跳过 freejoint 的 7 维）
            self.data.qpos[:] = np.asarray(self.qpos_traj[t])
            self.data.qpos[7 + i] += eps
            self.data.qvel[:] = np.asarray(self.qvel_traj[t])
            self.data.ctrl[:] = np.asarray(u)
            mujoco.mj_forward(self.model, self.data)
            dacc = np.array(self.data.qacc) - acc0
            
            # 关节位置扰动 → 关节加速度（下半部分）
            A[self.nv_joint:, i] = dacc[6:] / eps  # 跳过 freejoint 6 个速度
        
        # ---- 对关节速度扰动 ----
        for i in range(self.nv_joint):
            self.data.qpos[:] = np.asarray(self.qpos_traj[t])
            self.data.qvel[:] = np.asarray(self.qvel_traj[t])
            self.data.qvel[6 + i] += eps
            self.data.ctrl[:] = np.asarray(u)
            mujoco.mj_forward(self.model, self.data)
            dacc = np.array(self.data.qacc) - acc0
            
            # 关节速度扰动 → 关节加速度
            A[self.nv_joint:, self.nv_joint + i] = dacc[6:] / eps
        
        # ---- 对控制扰动 ----
        for i in range(self.nu):
            self.data.qpos[:] = np.asarray(self.qpos_traj[t])
            self.data.qvel[:] = np.asarray(self.qvel_traj[t])
            up = np.asarray(u).copy()
            up[i] += eps
            self.data.ctrl[:] = up
            mujoco.mj_forward(self.model, self.data)
            dacc = np.array(self.data.qacc) - acc0
            
            B[self.nv_joint:, i] = dacc[6:] / eps
        
        # ---- 上半部分：位置 = 位置 + 速度 * dt ----
        # dx_pos/dx_pos = I（恒等）
        A[:self.nv_joint, :self.nv_joint] = np.eye(self.nv_joint)
        # dx_pos/dx_vel = dt * I
        A[:self.nv_joint, self.nv_joint:] = np.eye(self.nv_joint) * self.dt
        # 控制不直接影响位置
        # B[:self.nv_joint, :] = 0（已初始化）
        
        return A, B
    
    def backward_pass(self):
        """反向传播，计算 K 和 k"""
        # 终端代价梯度（简化：假设终端只有旋转代价，对关节状态梯度为0）
        # 更准确的做法是数值计算，这里用近似
        Vx = np.zeros(self.nx)
        Vxx = np.eye(self.nx) * 0.01
        
        K_seq = np.zeros((self.horizon, self.nu, self.nx))
        k_seq = np.zeros((self.horizon, self.nu))
        
        for t in range(self.horizon - 1, -1, -1):
            x = self._get_joint_state(t)
            u = self.U[t]
            
            A, B = self._finite_diff(t, x, u)
            
            # 代价导数（只有控制代价 + 终端代价）
            lx = np.zeros(self.nx)
            lu = self.R @ u
            lxx = np.zeros((self.nx, self.nx))
            luu = self.R.copy()
            lux = np.zeros((self.nu, self.nx))
            
            # Q 函数
            Qx = lx + A.T @ Vx
            Qu = lu + B.T @ Vx
            Qxx = lxx + A.T @ Vxx @ A
            Quu = luu + B.T @ Vxx @ B
            Qux = lux + B.T @ Vxx @ A
            
            # 正则化
            Quu_reg = Quu + np.eye(self.nu) * 1e-4
            
            try:
                K_seq[t] = -np.linalg.solve(Quu_reg, Qux)
                k_seq[t] = -np.linalg.solve(Quu_reg, Qu)
                
                # 值函数更新
                Vx = Qx + K_seq[t].T @ Qu + K_seq[t].T @ Quu @ k_seq[t] + Qux.T @ k_seq[t]
                Vxx = Qxx + K_seq[t].T @ Quu @ K_seq[t] + K_seq[t].T @ Qux + Qux.T @ K_seq[t]
                Vxx = 0.5 * (Vxx + Vxx.T)
                
                # 保证正半定
                eigvals = np.linalg.eigvalsh(Vxx)
                if np.min(eigvals) < 0:
                    Vxx += np.eye(self.nx) * (1e-3 - np.min(eigvals))
                    
            except np.linalg.LinAlgError:
                K_seq[t] = 0
                k_seq[t] = 0
        
        self.K = K_seq
        self.k = k_seq
        
        return np.mean(np.abs(k_seq))
    
    def forward_pass(self, step_size=1.0):
        """前向 pass，带线搜索"""
        # 保存当前轨迹
        old_qpos = self.qpos_traj.copy()
        old_qvel = self.qvel_traj.copy()
        old_U = self.U.copy()
        
        # 重置
        self.data.qpos[:] = self.q0
        self.data.qvel[:] = self.v0
        mujoco.mj_forward(self.model, self.data)
        
        new_U = np.zeros_like(self.U)
        new_qpos = np.zeros_like(self.qpos_traj)
        new_qvel = np.zeros_like(self.qvel_traj)
        new_qpos[0] = self.data.qpos.copy()
        new_qvel[0] = self.data.qvel.copy()
        
        initial_quat = self.data.qpos[3:7].copy()
        cost = 0.0
        
        for t in range(self.horizon):
            # 当前关节状态
            q_cur = np.concatenate([self.data.qpos[7:], self.data.qvel[6:]])
            q_ref = np.concatenate([old_qpos[t, 7:], old_qvel[t, 6:]])
            
            dx = q_cur - q_ref
            
            # 控制 = 参考 + 反馈 + 前馈
            u = old_U[t] + self.K[t] @ dx + step_size * self.k[t]
            ctrl_low = np.array(self.model.actuator_ctrlrange)[:, 0]
            ctrl_high = np.array(self.model.actuator_ctrlrange)[:, 1]
            u = np.clip(u, ctrl_low, ctrl_high)
            
            new_U[t] = u
            self.data.ctrl[:] = u
            
            mujoco.mj_step(self.model, self.data)
            
            new_qpos[t + 1] = self.data.qpos.copy()
            new_qvel[t + 1] = self.data.qvel.copy()
            
            cost += 0.5 * u @ self.R @ u
            
            # 稳定性检查
            if np.any(np.isnan(self.data.qpos)):
                return None, None, np.inf, 0.0
        
        final_quat = self.data.qpos[3:7].copy()
        rel_q = quat_mult(final_quat, quat_inv(initial_quat))
        total_rot = rotation_about_axis(rel_q, self.rot_axis)
        
        total_cost = cost - self.rot_weight * total_rot
        
        # 保存新轨迹
        self.qpos_traj = new_qpos
        self.qvel_traj = new_qvel
        self.U = new_U
        
        return new_qpos, new_U, total_cost, total_rot
    
    def optimize(self, n_iter=50, verbose=True):
        """运行 iLQR 优化"""
        best_cost, best_rot = self.rollout()
        best_qpos = self.qpos_traj.copy()
        best_qvel = self.qvel_traj.copy()
        best_U = self.U.copy()
        
        history = {'cost': [best_cost], 'rotation': [best_rot]}
        
        if verbose:
            print(f"  Iter  0: cost = {best_cost:.4f}, rot = {np.degrees(best_rot):+.2f}°")
        
        for it in range(n_iter):
            # 反向
            k_norm = self.backward_pass()
            
            # 前向 + 线搜索
            step = 1.0
            accepted = False
            
            for _ in range(8):
                _, _, new_cost, new_rot = self.forward_pass(step)
                
                if new_cost < best_cost - 1e-8:
                    best_cost = new_cost
                    best_rot = new_rot
                    best_qpos = self.qpos_traj.copy()
                    best_qvel = self.qvel_traj.copy()
                    best_U = self.U.copy()
                    accepted = True
                    break
                else:
                    step *= 0.5
            
            history['cost'].append(best_cost)
            history['rotation'].append(best_rot)
            
            if verbose and (it + 1) % 5 == 0:
                print(f"  Iter {it+1:3d}: cost = {best_cost:.4f}, "
                      f"rot = {np.degrees(best_rot):+.2f}°, "
                      f"step = {step:.3f}, |k| = {k_norm:.4f}")
            
            if k_norm < 1e-4 and step > 0.8:
                if verbose:
                    print(f"  Converged at iteration {it+1}")
                break
        
        # 恢复最优
        self.qpos_traj = best_qpos
        self.qvel_traj = best_qvel
        self.U = best_U
        
        return history


# ======================== 主函数 ========================
def main():
    parser = argparse.ArgumentParser(description='iLQR Falling Cat Optimization')
    parser.add_argument('--model', default='spine', 
                        choices=['spine', 'mini_cheetah', 'mini_cheetah_real'])
    parser.add_argument('--mode', default='pitch', choices=['pitch', 'roll'])
    parser.add_argument('--iterations', type=int, default=40)
    parser.add_argument('--horizon', type=int, default=250)
    parser.add_argument('--frequency', type=float, default=2.0)
    parser.add_argument('--amplitude', type=float, default=0.5)
    parser.add_argument('--no-viewer', action='store_true')
    args = parser.parse_args()
    
    print("=" * 70)
    print("  iLQR / DDP — Falling Cat Righting Optimization")
    print("=" * 70)
    print(f"  Model: {args.model} | Mode: {args.mode} | "
          f"Iter: {args.iterations} | Horizon: {args.horizon}")
    print("=" * 70)
    
    # 加载模型
    model_map = {
        'spine': 'quadruped_3d_spine.xml',
        'mini_cheetah': 'mini_cheetah_v2.xml',
        'mini_cheetah_real': 'mini_cheetah_real.xml',
    }
    model_path = os.path.join(MODELS_DIR, model_map[args.model])
    print(f"\n  Loading: {model_path}")
    
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    print(f"  nq={model.nq}, nv={model.nv}, nu={model.nu}")
    
    # 初始姿态
    if args.mode == 'pitch':
        data.qpos[3:7] = [0, 0, 1, 0]  # 绕 y 轴 180°
    else:
        data.qpos[3:7] = [0, 1, 0, 0]  # 绕 x 轴 180°
    mujoco.mj_forward(model, data)
    
    # iLQR
    ilqr = iLQR(model, data, mode=args.mode, horizon=args.horizon)
    ilqr.set_initial_state(data.qpos, data.qvel)
    
    # 初始化控制：正弦
    dt = model.opt.timestep
    period = 1.0 / args.frequency
    
    # 找脊椎关节 actuator
    spine_actuators = []
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        if name and 'spine' in name:
            spine_actuators.append((i, name))
    print(f"  Spine actuators: {len(spine_actuators)}")
    
    for t in range(args.horizon):
        phase = 2 * np.pi * args.frequency * t * dt
        for idx, name in spine_actuators:
            if args.mode == 'pitch' and 'pitch' in name:
                ilqr.U[t, idx] = args.amplitude * 5 * np.sin(phase)
            elif args.mode == 'roll' and 'roll' in name:
                ilqr.U[t, idx] = args.amplitude * 0.7 * 5 * np.sin(phase)
    
    # 基线
    baseline_cost, baseline_rot = ilqr.rollout()
    print(f"\n  Baseline (sinusoid): {np.degrees(baseline_rot):+.2f}°/cycle")
    print()
    
    # 优化
    print("  Running iLQR optimization...")
    t0 = time.time()
    history = ilqr.optimize(n_iter=args.iterations, verbose=True)
    t1 = time.time()
    
    final_rot = history['rotation'][-1]
    improvement = (np.degrees(final_rot) - np.degrees(baseline_rot)) / abs(np.degrees(baseline_rot)) * 100
    
    print(f"\n  Done in {t1-t0:.1f}s")
    print(f"  Final: {np.degrees(final_rot):+.2f}°/cycle "
          f"({improvement:+.1f}% vs baseline)")
    
    # ======================== 绘图 ========================
    print(f"\n  Generating plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 收敛曲线
    ax = axes[0, 0]
    iters = range(len(history['rotation']))
    ax.plot(iters, np.degrees(history['rotation']), 'b-o', linewidth=2, markersize=5)
    ax.axhline(np.degrees(baseline_rot), color='r', ls='--',
               label=f'Baseline: {np.degrees(baseline_rot):+.1f}°')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Rotation per Cycle (°)')
    ax.set_title('iLQR Convergence', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. 控制轨迹（前 4 个执行器）
    ax = axes[0, 1]
    times = np.arange(args.horizon) * dt
    n_plot = min(4, len(spine_actuators))
    for i in range(n_plot):
        idx, name = spine_actuators[i]
        ax.plot(times, ilqr.U[:, idx], label=name, linewidth=1.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Control (torque)')
    ax.set_title('Optimized Spine Control', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 3. 姿态角变化
    ax = axes[1, 0]
    times_full = np.arange(args.horizon + 1) * dt
    pitches = []
    rolls = []
    for t in range(args.horizon + 1):
        q = ilqr.qpos_traj[t, 3:7]
        roll = np.degrees(np.arctan2(2*(q[0]*q[1]+q[2]*q[3]),
                                       1-2*(q[1]**2+q[2]**2)))
        pitch = np.degrees(np.arcsin(np.clip(2*(q[0]*q[2]-q[3]*q[1]), -1, 1)))
        pitches.append(pitch)
        rolls.append(roll)
    
    if args.mode == 'pitch':
        ax.plot(times_full, pitches, 'b-', lw=2, label='Pitch')
        ax.set_ylabel('Pitch (°)')
    else:
        ax.plot(times_full, rolls, 'r-', lw=2, label='Roll')
        ax.set_ylabel('Roll (°)')
    ax.set_xlabel('Time (s)')
    ax.set_title('Body Orientation', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. 代价曲线
    ax = axes[1, 1]
    ax.plot(iters, history['cost'], 'g-o', linewidth=2, markersize=5)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Cost')
    ax.set_title('Cost Reduction', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    fig.suptitle(f'iLQR Trajectory Optimization — {args.model} ({args.mode})\n'
                 f'Baseline: {np.degrees(baseline_rot):+.1f}° → '
                 f'Optimized: {np.degrees(final_rot):+.1f}° ({improvement:+.0f}%)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    out_path = os.path.join(RESULTS_DIR, f'16_ilqr_{args.model}_{args.mode}.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {out_path}")
    
    # ======================== Viewer ========================
    if not args.no_viewer:
        print(f"\n{'='*70}")
        print("  Launching viewer with optimized trajectory...")
        print("  - Plays 3 full cycles of the optimized gait")
        print("  - Note: cat will fall due to gravity (zero-gravity version in video)")
        print("  - Close the window to quit")
        print(f"{'='*70}")
        
        try:
            from mujoco import viewer as mjviewer
            
            # 重置到初始状态（抬高一点，有时间看动作）
            data.qpos[:] = ilqr.q0
            data.qpos[2] = 3.0  # 抬高到 3m，有更多时间看
            data.qvel[:] = ilqr.v0
            mujoco.mj_forward(model, data)
            
            # 跟踪播放进度
            n_cycles = 3
            play_state = {
                'step': 0,
                'cycle': 0,
                'U': ilqr.U,
                'horizon': args.horizon,
                'n_cycles': n_cycles,
            }
            
            def playback_callback(model_cb, data_cb):
                """每帧仿真前调用，设置优化后的控制量"""
                total_steps = play_state['horizon'] * play_state['n_cycles']
                s = play_state['step']
                
                if s < total_steps:
                    step_in_cycle = s % play_state['horizon']
                    data_cb.ctrl[:] = play_state['U'][step_in_cycle]
                    play_state['step'] = s + 1
                    if step_in_cycle == play_state['horizon'] - 1:
                        play_state['cycle'] += 1
                        print(f"    Cycle {play_state['cycle']}/{play_state['n_cycles']}")
            
            mjviewer.launch(model, data, callback=playback_callback)
            print(f"  Played {play_state['cycle']} cycles.")
            
        except Exception as e:
            print(f"  Viewer error: {e}")
            import traceback
            traceback.print_exc()
            print("  (Result image and slow-mo video are still saved)")
    
    plt.close()
    print("\n  Complete!")


if __name__ == '__main__':
    main()
