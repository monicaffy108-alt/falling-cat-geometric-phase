#!/usr/bin/env python3
"""
极简 Viewer — iLQR 优化 + 可视化（全内置，无外部依赖）
用法: python sim/scripts/viewer_ilqr_simple.py
"""

import mujoco
import numpy as np
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')


# ====== 四元数工具 ======
def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

def quat_inv(q):
    w, x, y, z = q
    return np.array([w, -x, -y, z]) / (np.dot(q, q) + 1e-10)

def quat_axis(q):
    w, x, y, z = q
    sin_half = np.sqrt(x*x + y*y + z*z)
    if sin_half < 1e-10:
        return np.array([0, 0, 1.0])
    return np.array([x, y, z]) / sin_half

def quat_angle(q):
    w = np.clip(q[0], -1, 1)
    return 2 * np.arccos(w)

def rotation_about_axis(q, axis):
    angle = quat_angle(q)
    ax = quat_axis(q)
    dot = np.clip(np.dot(ax, axis), -1, 1)
    return angle * dot * np.sign(dot)


# ====== 超简单 iLQR ======
class SimpleILQR:
    def __init__(self, model, data, mode='pitch', horizon=250):
        self.model = model
        self.data = data
        self.mode = mode
        self.horizon = horizon
        self.dt = float(model.opt.timestep)
        
        self.nv_free = 6
        self.nv_joint = model.nv - self.nv_free
        self.nu = model.nu
        self.nx = 2 * self.nv_joint
        
        self.rot_axis = np.array([0, 1, 0]) if mode == 'pitch' else np.array([1, 0, 0])
        self.R = np.eye(self.nu) * 1e-4
        self.rot_weight = 20.0
        
        self.U = np.zeros((horizon, self.nu))
        self.qpos_traj = np.zeros((horizon + 1, model.nq))
        self.qvel_traj = np.zeros((horizon + 1, model.nv))
        self.q0 = None
        self.v0 = None
    
    def set_initial_state(self, qpos, qvel):
        self.q0 = qpos.copy()
        self.v0 = qvel.copy()
        self.qpos_traj[0] = qpos.copy()
        self.qvel_traj[0] = qvel.copy()
    
    def rollout(self):
        self.data.qpos[:] = self.q0
        self.data.qvel[:] = self.v0
        mujoco.mj_forward(self.model, self.data)
        
        self.qpos_traj[0] = self.data.qpos.copy()
        self.qvel_traj[0] = self.data.qvel.copy()
        
        initial_quat = self.data.qpos[3:7].copy()
        total_cost = 0.0
        
        for t in range(self.horizon):
            self.data.ctrl[:] = self.U[t]
            mujoco.mj_step(self.model, self.data)
            
            self.qpos_traj[t + 1] = self.data.qpos.copy()
            self.qvel_traj[t + 1] = self.data.qvel.copy()
            
            total_cost += np.dot(self.U[t], self.R @ self.U[t])
        
        final_quat = self.data.qpos[3:7].copy()
        rel_quat = quat_mul(quat_inv(initial_quat), final_quat)
        net_rotation = rotation_about_axis(rel_quat, self.rot_axis)
        
        total_cost -= self.rot_weight * abs(net_rotation)
        return total_cost, net_rotation
    
    def _finite_difference(self, t):
        """有限差分计算 A, B 矩阵"""
        nx = self.nx
        nu = self.nu
        eps = 1e-6
        
        # 保存当前状态
        saved_qpos = self.data.qpos.copy()
        saved_qvel = self.data.qvel.copy()
        
        # 当前状态的关节部分（跳过 freejoint 的 6 个速度维）
        x0 = np.zeros(nx)
        x0[:self.nv_joint] = self.qvel_traj[t][6:]  # 关节位置误差用速度近似... 
        # 简化：直接用 qvel 差异作为状态
        x0[:self.nv_joint] = self.qpos_traj[t][7:]  # 跳过 freejoint qpos(7个)
        x0[self.nv_joint:] = self.qvel_traj[t][6:]
        
        A = np.zeros((nx, nx))
        B = np.zeros((nx, nu))
        
        # x 维度的扰动
        for i in range(nx):
            self.data.qpos[:] = self.qpos_traj[t]
            self.data.qvel[:] = self.qvel_traj[t]
            
            if i < self.nv_joint:
                self.data.qpos[7 + i] += eps
            else:
                self.data.qvel[6 + i - self.nv_joint] += eps
            
            self.data.ctrl[:] = self.U[t]
            mujoco.mj_step(self.model, self.data)
            
            x_next = np.zeros(nx)
            x_next[:self.nv_joint] = self.data.qpos[7:]
            x_next[self.nv_joint:] = self.data.qvel[6:]
            
            A[:, i] = (x_next - self._get_x_next(t)) / eps
        
        # u 维度的扰动
        for i in range(nu):
            self.data.qpos[:] = self.qpos_traj[t]
            self.data.qvel[:] = self.qvel_traj[t]
            
            u_pert = self.U[t].copy()
            u_pert[i] += eps
            self.data.ctrl[:] = u_pert
            mujoco.mj_step(self.model, self.data)
            
            x_next = np.zeros(nx)
            x_next[:self.nv_joint] = self.data.qpos[7:]
            x_next[self.nv_joint:] = self.data.qvel[6:]
            
            B[:, i] = (x_next - self._get_x_next(t)) / eps
        
        # 恢复
        self.data.qpos[:] = saved_qpos
        self.data.qvel[:] = saved_qvel
        
        return A, B
    
    def _get_x_next(self, t):
        x = np.zeros(self.nx)
        x[:self.nv_joint] = self.qpos_traj[t+1][7:]
        x[self.nv_joint:] = self.qvel_traj[t+1][6:]
        return x
    
    def optimize(self, n_iter=30, verbose=True):
        best_cost, best_rot = self.rollout()
        history = {'cost': [best_cost], 'rotation': [best_rot]}
        
        for it in range(n_iter):
            # 反向传播
            K_seq = []
            k_seq = []
            
            # 终端代价近似（简化）
            Vx = np.zeros(self.nx)
            Vxx = np.eye(self.nx) * 0.01
            
            for t in range(self.horizon - 1, -1, -1):
                A, B = self._finite_difference(t)
                
                # 简化的 Q 函数近似
                Qx = Vx  # 简化
                Qu = self.R @ self.U[t]
                Qxx = Vxx
                Quu = self.R
                Qux = np.zeros((self.nu, self.nx))
                
                # 正则化
                reg = 1e-3
                Quu_reg = Quu + np.eye(self.nu) * reg
                
                try:
                    K = -np.linalg.solve(Quu_reg, Qux)
                    k = -np.linalg.solve(Quu_reg, Qu)
                except np.linalg.LinAlgError:
                    K = np.zeros((self.nu, self.nx))
                    k = np.zeros(self.nu)
                
                K_seq.append(K)
                k_seq.append(k)
                
                # 更新 V
                Vx = Qx + Qux.T @ k + K.T @ Quu @ k + K.T @ Qu
                Vxx = Qxx + Qux.T @ K + K.T @ Qux + K.T @ Quu @ K
            
            K_seq = K_seq[::-1]
            k_seq = k_seq[::-1]
            
            # 前向 rollout 带 line search
            best_alpha = 0.0
            old_U = self.U.copy()
            
            for alpha in [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]:
                # 用新的控制量 rollout
                self.data.qpos[:] = self.q0
                self.data.qvel[:] = self.v0
                mujoco.mj_forward(self.model, self.data)
                
                new_qpos = [self.data.qpos.copy()]
                new_qvel = [self.data.qvel.copy()]
                
                for t in range(self.horizon):
                    # 状态误差（简化）
                    x_err = np.zeros(self.nx)
                    x_err[:self.nv_joint] = self.data.qpos[7:] - self.qpos_traj[t][7:]
                    x_err[self.nv_joint:] = self.data.qvel[6:] - self.qvel_traj[t][6:]
                    
                    u_new = self.U[t] + K_seq[t] @ x_err + alpha * k_seq[t]
                    self.data.ctrl[:] = u_new
                    mujoco.mj_step(self.model, self.data)
                    
                    new_qpos.append(self.data.qpos.copy())
                    new_qvel.append(self.data.qvel.copy())
                
                # 计算代价
                initial_quat = new_qpos[0][3:7]
                final_quat = new_qpos[-1][3:7]
                rel_quat = quat_mul(quat_inv(initial_quat), final_quat)
                net_rot = rotation_about_axis(rel_quat, self.rot_axis)
                
                cost = -self.rot_weight * abs(net_rot)
                for t in range(self.horizon):
                    u_t = old_U[t] + K_seq[t] @ (np.zeros(self.nx)) + alpha * k_seq[t]
                    cost += np.dot(u_t, self.R @ u_t)
                
                if cost < best_cost:
                    best_cost = cost
                    best_alpha = alpha
                    # 保存新轨迹
                    for t in range(self.horizon):
                        self.U[t] = old_U[t] + alpha * k_seq[t]
                    self.qpos_traj = np.array(new_qpos)
                    self.qvel_traj = np.array(new_qvel)
                    break
            
            if best_alpha == 0.0:
                if verbose:
                    print(f"  Iter {it+1:3d}: no improvement, stopping")
                break
            
            # 重新 rollout 获取准确轨迹
            final_cost, final_rot = self.rollout()
            history['cost'].append(final_cost)
            history['rotation'].append(final_rot)
            
            if verbose and (it + 1) % 5 == 0:
                rot_deg = np.degrees(final_rot)
                print(f"  Iter {it+1:3d}: rot={rot_deg:+.2f}deg, cost={final_cost:.4f} (alpha={best_alpha})")
        
        return history


# ====== Main ======
def main():
    print("=" * 60)
    print("  iLQR Optimized Falling Cat Viewer")
    print("=" * 60)
    
    model_path = os.path.join(MODELS_DIR, 'quadruped_3d_spine.xml')
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    print(f"  Model: quadruped_3d_spine.xml")
    print(f"  nq={model.nq}, nv={model.nv}, nu={model.nu}")
    print(f"  dt = {model.opt.timestep}s")
    
    # 初始姿态：背朝下，从 3m 落下
    data.qpos[2] = 3.0
    data.qpos[3:7] = [0, 0, 1, 0]
    mujoco.mj_forward(model, data)
    
    dt = float(model.opt.timestep)
    horizon = 250
    
    # iLQR 优化
    print("\n  Running iLQR (30 iters)...")
    ilqr = SimpleILQR(model, data, mode='pitch', horizon=horizon)
    ilqr.set_initial_state(data.qpos, data.qvel)
    
    # 找脊椎 pitch actuator
    spine_pitch_idx = None
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        if name and 'spine' in name and 'pitch' in name:
            spine_pitch_idx = i
            break
    
    print(f"  Spine pitch actuator index: {spine_pitch_idx}")
    
    # 正弦初始化
    if spine_pitch_idx is not None:
        for t in range(horizon):
            phase = 2 * np.pi * 2.0 * t * dt
            ilqr.U[t, spine_pitch_idx] = 0.5 * 5 * np.sin(phase)
    
    _, baseline_rot = ilqr.rollout()
    print(f"  Baseline:  {np.degrees(baseline_rot):+.2f} deg/cycle")
    
    history = ilqr.optimize(n_iter=30, verbose=True)
    final_rot = history['rotation'][-1]
    pct = (np.degrees(final_rot) - np.degrees(baseline_rot)) / abs(np.degrees(baseline_rot)) * 100
    print(f"\n  Optimized: {np.degrees(final_rot):+.2f} deg/cycle ({pct:+.1f}%)")
    
    # ====== Viewer ======
    print("\n" + "=" * 60)
    print("  Launching viewer...")
    print("  Close window to quit")
    print("=" * 60)
    
    # 重置
    data.qpos[2] = 3.0
    data.qpos[3:7] = [0, 0, 1, 0]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    
    state = {'step': 0, 'cycle': 0}
    n_cycles = 3
    U_opt = ilqr.U.copy()
    
    def callback(m, d):
        s = state['step']
        total = horizon * n_cycles
        if s < total:
            d.ctrl[:] = U_opt[s % horizon]
            state['step'] = s + 1
            if s % horizon == horizon - 1:
                state['cycle'] += 1
                print(f"    Cycle {state['cycle']}/{n_cycles} done")
    
    from mujoco import viewer
    viewer.launch(model, data, callback=callback)
    
    print(f"\n  Done! Played {state['cycle']} cycles.")


if __name__ == '__main__':
    main()
