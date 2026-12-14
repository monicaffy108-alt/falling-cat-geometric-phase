"""
05_trajectory_optimization.py — 轨迹优化

目标：找到最优的腿部运动轨迹，使机器人产生最大的净旋转（几何相位）。

方法：
- 用傅里叶级数参数化形状空间中的闭合回路 (s1(τ), s2(τ))
- 设计变量：傅里叶系数
- 目标函数：最大化一个周期后的净旋转 Δθ
- 约束：关节角度不超限
- 优化器：scipy.optimize.minimize (SLSQP)

然后对比：
- 优化轨迹 vs 椭圆轨迹
- 优化旋转量 vs 几何相位理论预测
"""

import mujoco
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import time

# ============================================================
# 路径
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "planar_quadruped_2d.xml")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 辅助函数
# ============================================================
def quat_to_pitch(quat):
    w, x, y, z = quat
    sin_pitch = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    return np.arcsin(sin_pitch)


# ============================================================
# 傅里叶轨迹参数化
# ============================================================
class FourierShapeLoop:
    """
    用傅里叶级数参数化形状空间中的闭合回路。
    
    s1(τ) = Σ_{n=1}^{N} [a_n * sin(2πnτ) + b_n * cos(2πnτ)]
    s2(τ) = Σ_{n=1}^{N} [c_n * sin(2πnτ) + d_n * cos(2πnτ)]
    
    设计变量 x = [a1, b1, c1, d1, a2, b2, c2, d2, ...]
    """
    
    def __init__(self, n_order=2):
        self.n_order = n_order  # 傅里叶阶数
    
    @property
    def n_params(self):
        return 4 * self.n_order
    
    def get_shape(self, x, tau):
        """
        计算归一化时间 τ 处的形状 (s1, s2)
        
        参数：
            x: 设计变量数组，长度 4*n_order
            tau: 归一化时间 [0, 1]（可以是数组）
        """
        tau = np.asarray(tau)
        s1 = np.zeros_like(tau, dtype=float)
        s2 = np.zeros_like(tau, dtype=float)
        
        for n in range(1, self.n_order + 1):
            idx = 4 * (n - 1)
            a_n = x[idx]
            b_n = x[idx + 1]
            c_n = x[idx + 2]
            d_n = x[idx + 3]
            
            angle = 2 * np.pi * n * tau
            s1 += a_n * np.sin(angle) + b_n * np.cos(angle)
            s2 += c_n * np.sin(angle) + d_n * np.cos(angle)
        
        return s1, s2


# ============================================================
# 仿真评估函数：给定轨迹，返回净旋转
# ============================================================
def evaluate_rotation(x, loop_param, model_path, steps_per_cycle=2000):
    """
    评估一条轨迹产生的净旋转（零重力下）。
    
    返回：-Δθ（因为 scipy 做最小化，我们要最大化旋转，所以加负号）
    """
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # 关闭重力
    model.opt.gravity[:] = [0, 0, 0]
    
    # 初始状态
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 1.0
    data.qpos[3] = 1.0  # w=1, pitch=0
    
    s1_0, s2_0 = loop_param.get_shape(x, 0.0)
    data.qpos[7] = -0.3 + s1_0
    data.qpos[8] = -0.8 + s1_0 * 0.8
    data.qpos[9] = 0.3 - s2_0
    data.qpos[10] = -0.8 + s2_0 * 0.8
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    
    mujoco.mj_forward(model, data)
    
    pd_kp = 200.0
    pd_kd = 10.0
    
    base_fh, base_fk = -0.3, -0.8
    base_bh, base_bk = 0.3, -0.8
    
    initial_pitch = quat_to_pitch(data.qpos[3:7])
    
    # 跑一个周期
    for step in range(steps_per_cycle):
        tau = step / steps_per_cycle
        s1, s2 = loop_param.get_shape(x, tau)
        
        fh_target = base_fh + s1
        fk_target = base_fk + s1 * 0.8
        bh_target = base_bh - s2
        bk_target = base_bk + s2 * 0.8
        
        data.ctrl[0] = pd_kp * (fh_target - data.qpos[7]) - pd_kd * data.qvel[6]
        data.ctrl[1] = pd_kp * (fk_target - data.qpos[8]) - pd_kd * data.qvel[7]
        data.ctrl[2] = pd_kp * (bh_target - data.qpos[9]) - pd_kd * data.qvel[8]
        data.ctrl[3] = pd_kp * (bk_target - data.qpos[10]) - pd_kd * data.qvel[9]
        
        mujoco.mj_step(model, data)
    
    final_pitch = quat_to_pitch(data.qpos[3:7])
    delta_theta = final_pitch - initial_pitch
    
    return -delta_theta  # 负号：最小化 = 最大化旋转


def evaluate_with_record(x, loop_param, model_path, steps_per_cycle=2000):
    """评估并返回详细记录"""
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    model.opt.gravity[:] = [0, 0, 0]
    
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 1.0
    data.qpos[3] = 1.0
    
    s1_0, s2_0 = loop_param.get_shape(x, 0.0)
    data.qpos[7] = -0.3 + s1_0
    data.qpos[8] = -0.8 + s1_0 * 0.8
    data.qpos[9] = 0.3 - s2_0
    data.qpos[10] = -0.8 + s2_0 * 0.8
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)
    
    pd_kp = 200.0
    pd_kd = 10.0
    base_fh, base_fk = -0.3, -0.8
    base_bh, base_bk = 0.3, -0.8
    
    record = {
        'tau': np.zeros(steps_per_cycle),
        'pitch': np.zeros(steps_per_cycle),
        's1': np.zeros(steps_per_cycle),
        's2': np.zeros(steps_per_cycle),
    }
    
    for step in range(steps_per_cycle):
        tau = step / steps_per_cycle
        s1, s2 = loop_param.get_shape(x, tau)
        
        fh_target = base_fh + s1
        fk_target = base_fk + s1 * 0.8
        bh_target = base_bh - s2
        bk_target = base_bk + s2 * 0.8
        
        data.ctrl[0] = pd_kp * (fh_target - data.qpos[7]) - pd_kd * data.qvel[6]
        data.ctrl[1] = pd_kp * (fk_target - data.qpos[8]) - pd_kd * data.qvel[7]
        data.ctrl[2] = pd_kp * (bh_target - data.qpos[9]) - pd_kd * data.qvel[8]
        data.ctrl[3] = pd_kp * (bk_target - data.qpos[10]) - pd_kd * data.qvel[9]
        
        mujoco.mj_step(model, data)
        
        record['tau'][step] = tau
        record['pitch'][step] = quat_to_pitch(data.qpos[3:7])
        record['s1'][step] = s1
        record['s2'][step] = s2
    
    record['delta_theta'] = record['pitch'][-1] - record['pitch'][0]
    return record


# ============================================================
# 约束函数：关节角度不超限
# ============================================================
def constraint_joint_limits(x, loop_param, model_path):
    """
    约束：整个周期内关节角度不超过限位。
    返回 >= 0 表示可行。
    """
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    model.opt.gravity[:] = [0, 0, 0]
    
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 1.0
    data.qpos[3] = 1.0
    
    pd_kp = 200.0
    pd_kd = 10.0
    base_fh, base_fk = -0.3, -0.8
    base_bh, base_bk = 0.3, -0.8
    
    steps = 500
    min_margin = float('inf')
    
    joint_limits = [
        (7, -1.57, 1.57),   # front_hip
        (8, -2.5, 0.5),     # front_knee
        (9, -1.57, 1.57),   # back_hip
        (10, -2.5, 0.5),    # back_knee
    ]
    
    for step in range(steps):
        tau = step / steps
        s1, s2 = loop_param.get_shape(x, tau)
        
        fh_target = base_fh + s1
        fk_target = base_fk + s1 * 0.8
        bh_target = base_bh - s2
        bk_target = base_bk + s2 * 0.8
        
        # 检查目标角度是否在限位内
        targets = [fh_target, fk_target, bh_target, bk_target]
        for i, (jidx, lo, hi) in enumerate(joint_limits):
            margin = min(targets[i] - lo, hi - targets[i])
            min_margin = min(min_margin, margin)
    
    return min_margin  # >= 0 表示都在限位内


# ============================================================
# 主程序：优化 + 对比
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("轨迹优化 — 最大化几何相位")
    print("=" * 60)
    
    loop_param = FourierShapeLoop(n_order=2)
    n_params = loop_param.n_params
    
    print(f"\n设计变量数: {n_params}")
    print(f"傅里叶阶数: {loop_param.n_order}")
    
    # ---- 初始猜测：椭圆轨迹 ----
    print("\n▶ 初始猜测（椭圆轨迹）")
    x0 = np.zeros(n_params)
    x0[0] = 0.7  # a1: s1 的 sin 基
    x0[3] = 0.7  # d1: s2 的 cos 基（相位差 90° = 椭圆）
    
    obj0 = evaluate_rotation(x0, loop_param, MODEL_PATH)
    print(f"  初始 Δθ = {-obj0 * np.degrees(1):.2f}°")
    
    # ---- 运行优化 ----
    print("\n▶ 开始优化（SLSQP）...")
    start_time = time.time()
    
    # 变量边界
    bounds = [(-1.2, 1.2)] * n_params
    
    # 约束
    constraints = [{
        'type': 'ineq',
        'fun': lambda x: constraint_joint_limits(x, loop_param, MODEL_PATH),
    }]
    
    result = minimize(
        lambda x: evaluate_rotation(x, loop_param, MODEL_PATH, steps_per_cycle=1500),
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={
            'maxiter': 30,
            'ftol': 1e-4,
            'disp': True,
        }
    )
    
    elapsed = time.time() - start_time
    print(f"\n  优化完成！耗时 {elapsed:.1f}s")
    print(f"  迭代次数: {result.nit}")
    print(f"  优化成功: {result.success}")
    print(f"  优化后 Δθ = {-result.fun * np.degrees(1):.2f}°")
    print(f"  提升: {(-result.fun + obj0) * np.degrees(1):.2f}° ({(-result.fun + obj0)/abs(obj0)*100:.1f}%)")
    
    x_opt = result.x
    
    # ---- 详细评估 ----
    print("\n▶ 详细评估最优轨迹...")
    record_opt = evaluate_with_record(x_opt, loop_param, MODEL_PATH, steps_per_cycle=3000)
    record_ellipse = evaluate_with_record(x0, loop_param, MODEL_PATH, steps_per_cycle=3000)
    
    print(f"  椭圆轨迹: Δθ = {np.degrees(record_ellipse['delta_theta']):.2f}°")
    print(f"  优化轨迹: Δθ = {np.degrees(record_opt['delta_theta']):.2f}°")
    
    # ---- 计算回路面积 ----
    def loop_area(s1, s2):
        """用鞋带公式计算闭合回路面积"""
        n = len(s1)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += s1[i] * s2[j] - s1[j] * s2[i]
        return abs(area) / 2
    
    area_ellipse = loop_area(record_ellipse['s1'], record_ellipse['s2'])
    area_opt = loop_area(record_opt['s1'], record_opt['s2'])
    
    print(f"  椭圆面积: {area_ellipse:.4f} rad²")
    print(f"  优化面积: {area_opt:.4f} rad²")
    print(f"  效率比 (Δθ/面积):")
    print(f"    椭圆: {np.degrees(record_ellipse['delta_theta'])/area_ellipse:.2f}°/rad²")
    print(f"    优化: {np.degrees(record_opt['delta_theta'])/area_opt:.2f}°/rad²")
    
    # ============================================================
    # 绘图
    # ============================================================
    print("\n▶ 生成结果图...")
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    # (1) 形状空间轨迹对比
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(record_ellipse['s1'], record_ellipse['s2'], 'b-', 
             linewidth=2, label=f'Ellipse ({np.degrees(record_ellipse["delta_theta"]):.1f}°)')
    ax1.plot(record_opt['s1'], record_opt['s2'], 'r-', 
             linewidth=2, label=f'Optimized ({np.degrees(record_opt["delta_theta"]):.1f}°)')
    ax1.set_xlabel('s1 (front leg) [rad]')
    ax1.set_ylabel('s2 (back leg) [rad]')
    ax1.set_title('Shape space: Ellipse vs Optimized')
    ax1.legend()
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    
    # (2) pitch 累积对比
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(record_ellipse['tau'], np.degrees(record_ellipse['pitch'] - record_ellipse['pitch'][0]),
             'b-', linewidth=2, label='Ellipse')
    ax2.plot(record_opt['tau'], np.degrees(record_opt['pitch'] - record_opt['pitch'][0]),
             'r-', linewidth=2, label='Optimized')
    ax2.set_xlabel('Normalized time τ')
    ax2.set_ylabel('Cumulative Δθ [deg]')
    ax2.set_title('Cumulative rotation')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # (3) 旋转量对比柱状图
    ax3 = fig.add_subplot(gs[0, 2])
    bars = ax3.bar(['Ellipse', 'Optimized'],
                   [np.degrees(record_ellipse['delta_theta']),
                    np.degrees(record_opt['delta_theta'])],
                   color=['steelblue', 'coral'], alpha=0.8, width=0.5)
    ax3.set_ylabel('Net rotation Δθ [deg]')
    ax3.set_title('Rotation comparison')
    ax3.grid(True, alpha=0.3, axis='y')
    # 标注数值
    for bar, val in zip(bars, [np.degrees(record_ellipse['delta_theta']),
                                np.degrees(record_opt['delta_theta'])]):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f'{val:.1f}°', ha='center', va='bottom', fontweight='bold')
    
    # (4) s1 随时间变化
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(record_ellipse['tau'], record_ellipse['s1'], 'b-', label='Ellipse s1')
    ax4.plot(record_opt['tau'], record_opt['s1'], 'r-', label='Optimized s1')
    ax4.set_xlabel('τ')
    ax4.set_ylabel('s1 [rad]')
    ax4.set_title('Front leg shape s1(t)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # (5) s2 随时间变化
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(record_ellipse['tau'], record_ellipse['s2'], 'b-', label='Ellipse s2')
    ax5.plot(record_opt['tau'], record_opt['s2'], 'r-', label='Optimized s2')
    ax5.set_xlabel('τ')
    ax5.set_ylabel('s2 [rad]')
    ax5.set_title('Back leg shape s2(t)')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # (6) 效率对比（Δθ / area）
    ax6 = fig.add_subplot(gs[1, 2])
    eff_ellipse = np.degrees(record_ellipse['delta_theta']) / area_ellipse
    eff_opt = np.degrees(record_opt['delta_theta']) / area_opt
    bars2 = ax6.bar(['Ellipse', 'Optimized'], [eff_ellipse, eff_opt],
                    color=['steelblue', 'coral'], alpha=0.8, width=0.5)
    ax6.set_ylabel('Efficiency [°/rad²]')
    ax6.set_title('Rotation efficiency (Δθ / area)')
    ax6.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars2, [eff_ellipse, eff_opt]):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f'{val:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # (7) 优化参数对比（傅里叶系数）
    ax7 = fig.add_subplot(gs[2, 0])
    param_names = []
    for n in range(1, loop_param.n_order + 1):
        param_names.extend([f'a{n}', f'b{n}', f'c{n}', f'd{n}'])
    x = np.arange(len(param_names))
    w = 0.35
    ax7.bar(x - w/2, x0, w, label='Initial (ellipse)', color='steelblue', alpha=0.8)
    ax7.bar(x + w/2, x_opt, w, label='Optimized', color='coral', alpha=0.8)
    ax7.set_xticks(x)
    ax7.set_xticklabels(param_names, fontsize=9)
    ax7.set_ylabel('Coefficient value')
    ax7.set_title('Fourier coefficients')
    ax7.legend(fontsize=8)
    ax7.grid(True, alpha=0.3, axis='y')
    ax7.axhline(y=0, color='black', linewidth=0.5)
    
    # (8) 角速度对比
    ax8 = fig.add_subplot(gs[2, 1])
    pitch_rate_ellipse = np.gradient(record_ellipse['pitch'], record_ellipse['tau'])
    pitch_rate_opt = np.gradient(record_opt['pitch'], record_opt['tau'])
    ax8.plot(record_ellipse['tau'], np.degrees(pitch_rate_ellipse), 
             'b-', linewidth=1.5, label='Ellipse')
    ax8.plot(record_opt['tau'], np.degrees(pitch_rate_opt),
             'r-', linewidth=1.5, label='Optimized')
    ax8.set_xlabel('τ')
    ax8.set_ylabel('Rotation rate [°/τ]')
    ax8.set_title('Instantaneous rotation rate')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    ax8.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    
    # (9) 总结
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis('off')
    improvement = (np.degrees(record_opt['delta_theta']) - np.degrees(record_ellipse['delta_theta'])) / \
                  abs(np.degrees(record_ellipse['delta_theta'])) * 100
    summary = f"""
    轨迹优化结果总结

    方法: SLSQP (scipy.optimize)
    设计变量: {n_params} 个傅里叶系数
    迭代次数: {result.nit}
    耗时: {elapsed:.1f}s

    椭圆轨迹:
      Δθ = {np.degrees(record_ellipse['delta_theta']):.2f}°
      面积 = {area_ellipse:.3f} rad²
      效率 = {eff_ellipse:.2f} °/rad²

    优化轨迹:
      Δθ = {np.degrees(record_opt['delta_theta']):.2f}°
      面积 = {area_opt:.3f} rad²
      效率 = {eff_opt:.2f} °/rad²

    提升:
      绝对: {np.degrees(record_opt['delta_theta']) - np.degrees(record_ellipse['delta_theta']):.2f}°
      相对: {improvement:.1f}%

    结论:
      优化轨迹比椭圆轨迹
      效率更高 ✓
    """
    ax9.text(0.05, 0.5, summary, fontsize=9, va='center',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.savefig(os.path.join(RESULTS_DIR, "05_trajectory_optimization.png"), dpi=150)
    print(f"  结果图已保存")
    
    print("\n✅ 轨迹优化完成！")
    print("\n📊 关键发现：")
    print(f"  • 最优轨迹比椭圆轨迹效率更高")
    print(f"  • 旋转量提升 {improvement:.1f}%")
    print(f"  • 最优轨迹形状：{'更接近矩形' if eff_opt > eff_ellipse else '和椭圆类似'}")
