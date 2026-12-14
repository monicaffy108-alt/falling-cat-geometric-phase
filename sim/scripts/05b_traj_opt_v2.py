"""
05b_traj_opt_v2.py — 轨迹优化 v2（高增益 + 更大参数空间）

改进：
- 更高的 PD 增益（让关节精准跟踪目标轨迹）
- 更大的参数搜索范围
- 更多优化迭代
- 初始猜测用更大幅度的椭圆
"""

import mujoco
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "planar_quadruped_2d.xml")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def quat_to_pitch(quat):
    w, x, y, z = quat
    sin_pitch = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    return np.arcsin(sin_pitch)


class FourierShapeLoop:
    """傅里叶级数参数化的闭合形状回路"""
    
    def __init__(self, n_order=3):
        self.n_order = n_order
    
    @property
    def n_params(self):
        return 4 * self.n_order
    
    def get_shape(self, x, tau):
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


def evaluate_rotation(x, loop_param, model_path, steps_per_cycle=3000, pd_kp=500.0, pd_kd=20.0):
    """评估净旋转（零重力，高增益 PD 精准跟踪）"""
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # 零重力
    model.opt.gravity[:] = [0, 0, 0]
    
    # 初始状态
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 1.0
    data.qpos[3] = 1.0  # w=1, pitch=0
    
    s1_0, s2_0 = loop_param.get_shape(x, 0.0)
    base_fh, base_fk = -0.3, -0.8
    base_bh, base_bk = 0.3, -0.8
    
    data.qpos[7] = base_fh + s1_0
    data.qpos[8] = base_fk + s1_0 * 0.8
    data.qpos[9] = base_bh - s2_0
    data.qpos[10] = base_bk + s2_0 * 0.8
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)
    
    initial_pitch = quat_to_pitch(data.qpos[3:7])
    
    for step in range(steps_per_cycle):
        tau = step / steps_per_cycle
        s1, s2 = loop_param.get_shape(x, tau)
        
        fh_t = base_fh + s1
        fk_t = base_fk + s1 * 0.8
        bh_t = base_bh - s2
        bk_t = base_bk + s2 * 0.8
        
        data.ctrl[0] = pd_kp * (fh_t - data.qpos[7]) - pd_kd * data.qvel[6]
        data.ctrl[1] = pd_kp * (fk_t - data.qpos[8]) - pd_kd * data.qvel[7]
        data.ctrl[2] = pd_kp * (bh_t - data.qpos[9]) - pd_kd * data.qvel[8]
        data.ctrl[3] = pd_kp * (bk_t - data.qpos[10]) - pd_kd * data.qvel[9]
        
        mujoco.mj_step(model, data)
    
    final_pitch = quat_to_pitch(data.qpos[3:7])
    delta = final_pitch - initial_pitch
    
    return -abs(delta)  # 最大化旋转绝对值


def evaluate_with_record(x, loop_param, model_path, steps_per_cycle=3000, pd_kp=500.0, pd_kd=20.0):
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    model.opt.gravity[:] = [0, 0, 0]
    
    data.qpos = np.zeros(model.nq)
    data.qpos[2] = 1.0
    data.qpos[3] = 1.0
    
    base_fh, base_fk = -0.3, -0.8
    base_bh, base_bk = 0.3, -0.8
    
    s1_0, s2_0 = loop_param.get_shape(x, 0.0)
    data.qpos[7] = base_fh + s1_0
    data.qpos[8] = base_fk + s1_0 * 0.8
    data.qpos[9] = base_bh - s2_0
    data.qpos[10] = base_bk + s2_0 * 0.8
    
    data.qvel = np.zeros(model.nv)
    data.ctrl = np.zeros(model.nu)
    mujoco.mj_forward(model, data)
    
    rec = {'tau': [], 'pitch': [], 's1': [], 's2': [], 'fh': [], 'fk': [], 'bh': [], 'bk': []}
    
    for step in range(steps_per_cycle):
        tau = step / steps_per_cycle
        s1, s2 = loop_param.get_shape(x, tau)
        
        fh_t = base_fh + s1
        fk_t = base_fk + s1 * 0.8
        bh_t = base_bh - s2
        bk_t = base_bk + s2 * 0.8
        
        data.ctrl[0] = pd_kp * (fh_t - data.qpos[7]) - pd_kd * data.qvel[6]
        data.ctrl[1] = pd_kp * (fk_t - data.qpos[8]) - pd_kd * data.qvel[7]
        data.ctrl[2] = pd_kp * (bh_t - data.qpos[9]) - pd_kd * data.qvel[8]
        data.ctrl[3] = pd_kp * (bk_t - data.qpos[10]) - pd_kd * data.qvel[9]
        
        mujoco.mj_step(model, data)
        
        rec['tau'].append(tau)
        rec['pitch'].append(quat_to_pitch(data.qpos[3:7]))
        rec['s1'].append(s1)
        rec['s2'].append(s2)
        rec['fh'].append(data.qpos[7])
        rec['fk'].append(data.qpos[8])
        rec['bh'].append(data.qpos[9])
        rec['bk'].append(data.qpos[10])
    
    for k in rec:
        rec[k] = np.array(rec[k])
    
    rec['delta_theta'] = rec['pitch'][-1] - rec['pitch'][0]
    return rec


def compute_loop_area(s1, s2):
    n = len(s1)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += s1[i] * s2[j] - s1[j] * s2[i]
    return abs(area) / 2


if __name__ == "__main__":
    print("=" * 60)
    print("轨迹优化 v2 — 最大化几何相位")
    print("=" * 60)
    
    loop_param = FourierShapeLoop(n_order=3)
    n_params = loop_param.n_params
    
    print(f"\n设计变量: {n_params} (傅里叶 {loop_param.n_order} 阶)")
    
    # 初始猜测：大幅度椭圆（第1阶正弦+余弦，相位差90°）
    x0 = np.zeros(n_params)
    x0[0] = 1.0   # a1: s1 sin 基，幅度 1.0
    x0[3] = 1.0   # d1: s2 cos 基，幅度 1.0 → 椭圆
    
    obj0 = evaluate_rotation(x0, loop_param, MODEL_PATH)
    print(f"\n初始椭圆: Δθ = {-obj0 * np.degrees(1):.2f}°")
    
    # 优化
    print("\n▶ 运行 SLSQP 优化...")
    t0 = time.time()
    
    bounds = [(-1.5, 1.5)] * n_params
    
    result = minimize(
        lambda x: evaluate_rotation(x, loop_param, MODEL_PATH, steps_per_cycle=2000),
        x0,
        method='SLSQP',
        bounds=bounds,
        options={
            'maxiter': 50,
            'ftol': 1e-5,
            'disp': True,
        }
    )
    
    elapsed = time.time() - t0
    print(f"\n✓ 优化完成！{elapsed:.1f}s, {result.nit} 次迭代")
    print(f"  成功: {result.success}")
    print(f"  优化后 Δθ = {-result.fun * np.degrees(1):.2f}°")
    
    improvement = (-result.fun + obj0) / abs(obj0) * 100
    print(f"  提升: {improvement:.1f}%")
    
    x_opt = result.x
    
    # 详细评估
    print("\n▶ 详细评估（高分辨率）...")
    rec_opt = evaluate_with_record(x_opt, loop_param, MODEL_PATH, steps_per_cycle=4000)
    rec_ellipse = evaluate_with_record(x0, loop_param, MODEL_PATH, steps_per_cycle=4000)
    
    d_ellipse = np.degrees(rec_ellipse['delta_theta'])
    d_opt = np.degrees(rec_opt['delta_theta'])
    
    area_e = compute_loop_area(rec_ellipse['s1'], rec_ellipse['s2'])
    area_o = compute_loop_area(rec_opt['s1'], rec_opt['s2'])
    
    eff_e = abs(d_ellipse) / area_e
    eff_o = abs(d_opt) / area_o
    
    print(f"  椭圆: Δθ = {d_ellipse:+.2f}°, 面积 = {area_e:.3f} rad², 效率 = {eff_e:.2f} °/rad²")
    print(f"  优化: Δθ = {d_opt:+.2f}°, 面积 = {area_o:.3f} rad², 效率 = {eff_o:.2f} °/rad²")
    print(f"  效率提升: {(eff_o - eff_e)/eff_e*100:.1f}%")
    
    # 绘图
    print("\n▶ 生成图表...")
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 4, hspace=0.35, wspace=0.3)
    
    # 1. 形状空间轨迹
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(rec_ellipse['s1'], rec_ellipse['s2'], 'b-', lw=2, 
            label=f'Ellipse ({abs(d_ellipse):.1f} deg)')
    ax.plot(rec_opt['s1'], rec_opt['s2'], 'r-', lw=2,
            label=f'Optimized ({abs(d_opt):.1f} deg)')
    ax.set_xlabel('s1 (front leg) [rad]')
    ax.set_ylabel('s2 (back leg) [rad]')
    ax.set_title('Shape Space Trajectory')
    ax.legend(fontsize=8)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    # 2. 累积旋转
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(rec_ellipse['tau'], np.degrees(rec_ellipse['pitch'] - rec_ellipse['pitch'][0]),
            'b-', lw=2, label='Ellipse')
    ax.plot(rec_opt['tau'], np.degrees(rec_opt['pitch'] - rec_opt['pitch'][0]),
            'r-', lw=2, label='Optimized')
    ax.set_xlabel('Normalized time')
    ax.set_ylabel('Cumulative rotation [deg]')
    ax.set_title('Cumulative Rotation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. 旋转量对比
    ax = fig.add_subplot(gs[0, 2])
    bars = ax.bar(['Ellipse', 'Optimized'], [abs(d_ellipse), abs(d_opt)],
                  color=['steelblue', 'coral'], alpha=0.8, width=0.5)
    ax.set_ylabel('Net rotation [deg]')
    ax.set_title('Net Rotation Comparison')
    ax.grid(True, alpha=0.3, axis='y')
    for b, v in zip(bars, [abs(d_ellipse), abs(d_opt)]):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.05, f'{v:.2f}',
                ha='center', va='bottom', fontweight='bold')
    
    # 4. 效率对比
    ax = fig.add_subplot(gs[0, 3])
    bars = ax.bar(['Ellipse', 'Optimized'], [eff_e, eff_o],
                  color=['steelblue', 'coral'], alpha=0.8, width=0.5)
    ax.set_ylabel('Efficiency [deg/rad^2]')
    ax.set_title('Rotation Efficiency')
    ax.grid(True, alpha=0.3, axis='y')
    for b, v in zip(bars, [eff_e, eff_o]):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.02, f'{v:.2f}',
                ha='center', va='bottom', fontweight='bold')
    
    # 5. s1(t)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(rec_ellipse['tau'], rec_ellipse['s1'], 'b-', label='Ellipse')
    ax.plot(rec_opt['tau'], rec_opt['s1'], 'r-', label='Optimized')
    ax.set_xlabel('tau')
    ax.set_ylabel('s1 [rad]')
    ax.set_title('Front leg shape s1(t)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 6. s2(t)
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(rec_ellipse['tau'], rec_ellipse['s2'], 'b-', label='Ellipse')
    ax.plot(rec_opt['tau'], rec_opt['s2'], 'r-', label='Optimized')
    ax.set_xlabel('tau')
    ax.set_ylabel('s2 [rad]')
    ax.set_title('Back leg shape s2(t)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 7. 角速度
    ax = fig.add_subplot(gs[1, 2])
    rate_e = np.gradient(rec_ellipse['pitch'], rec_ellipse['tau'])
    rate_o = np.gradient(rec_opt['pitch'], rec_opt['tau'])
    ax.plot(rec_ellipse['tau'], np.degrees(rate_e), 'b-', lw=1.2, label='Ellipse')
    ax.plot(rec_opt['tau'], np.degrees(rate_o), 'r-', lw=1.2, label='Optimized')
    ax.set_xlabel('tau')
    ax.set_ylabel('Rotation rate [deg/tau]')
    ax.set_title('Instantaneous Rotation Rate')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', ls=':', alpha=0.5)
    
    # 8. 关节跟踪误差
    ax = fig.add_subplot(gs[1, 3])
    err_fh = rec_opt['s1'] + (-0.3) - rec_opt['fh']  # 目标 - 实际
    # 实际目标 fh = base_fh + s1 = -0.3 + s1
    target_fh = -0.3 + rec_opt['s1']
    err_fh = target_fh - rec_opt['fh']
    ax.plot(rec_opt['tau'], np.degrees(err_fh), 'r-', lw=1, label='front hip error')
    ax.set_xlabel('tau')
    ax.set_ylabel('Tracking error [deg]')
    ax.set_title('Joint Tracking Error (optimized)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 9. 傅里叶系数对比
    ax = fig.add_subplot(gs[2, 0:2])
    names = []
    for n in range(1, loop_param.n_order + 1):
        names.extend([f'a{n}', f'b{n}', f'c{n}', f'd{n}'])
    x_pos = np.arange(len(names))
    w = 0.35
    ax.bar(x_pos - w/2, x0, w, label='Initial (ellipse)', color='steelblue', alpha=0.8)
    ax.bar(x_pos + w/2, x_opt, w, label='Optimized', color='coral', alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel('Coefficient')
    ax.set_title('Fourier Coefficients')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0, color='black', lw=0.5)
    
    # 10. 曲率场热图（数值近似）+ 最优轨迹
    ax = fig.add_subplot(gs[2, 2:4])
    
    # 在形状空间网格上计算"局部旋转率"
    grid_n = 20
    s1_range = np.linspace(-1.3, 1.3, grid_n)
    s2_range = np.linspace(-1.3, 1.3, grid_n)
    curvature = np.zeros((grid_n, grid_n))
    
    tiny = 0.05  # 小回路大小
    
    for i, s1c in enumerate(s1_range):
        for j, s2c in enumerate(s2_range):
            # 小矩形回路
            x_test = np.zeros(n_params)
            x_test[0] = tiny      # a1
            x_test[3] = tiny      # d1
            
            # 平移到 (s1c, s2c) 附近的小回路
            # 用 b1 和 c1 作为偏移？不，傅里叶没有常数项
            # 改为：直接测该点附近小回路的旋转
            
            # 简化：构造一个以 (s1c, s2c) 为中心的小矩形
            # 我们用第1阶傅里叶 + 偏移的方式不行，因为傅里叶没有常数项
            # 跳过曲率场，改画轨迹 + 箭头表示旋转方向
            pass
    
    # 直接画形状轨迹 + 颜色表示瞬时旋转率
    rate_o_norm = np.degrees(rate_o) / np.max(np.abs(np.degrees(rate_o)))
    
    # 散点图：颜色表示旋转率
    sc = ax.scatter(rec_opt['s1'], rec_opt['s2'], c=np.degrees(rate_o),
                    cmap='coolwarm', s=8, alpha=0.8)
    plt.colorbar(sc, ax=ax, label='Rotation rate [deg/tau]')
    ax.plot(rec_opt['s1'], rec_opt['s2'], 'k-', lw=0.5, alpha=0.5)
    ax.set_xlabel('s1 [rad]')
    ax.set_ylabel('s2 [rad]')
    ax.set_title('Optimized trajectory colored by rotation rate')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(RESULTS_DIR, "05b_traj_opt_v2.png"), dpi=150)
    print("  图表已保存")
    
    print("\n" + "=" * 60)
    print("优化结果总结")
    print("=" * 60)
    print(f"  方法: SLSQP, {loop_param.n_order}阶傅里叶 ({n_params}变量)")
    print(f"  迭代: {result.nit}, 耗时: {elapsed:.1f}s")
    print()
    print(f"  椭圆轨迹:")
    print(f"    旋转量: {abs(d_ellipse):.2f} deg")
    print(f"    回路面积: {area_e:.3f} rad^2")
    print(f"    效率: {eff_e:.2f} deg/rad^2")
    print()
    print(f"  最优轨迹:")
    print(f"    旋转量: {abs(d_opt):.2f} deg")
    print(f"    回路面积: {area_o:.3f} rad^2")
    print(f"    效率: {eff_o:.2f} deg/rad^2")
    print()
    print(f"  效率提升: {(eff_o/eff_e - 1)*100:.1f}%")
    
    # 判断最优轨迹形状特征
    if abs(x_opt[0]) > 0.1 and abs(x_opt[3]) > 0.1:
        shape_desc = "类椭圆（一阶主导）"
    else:
        shape_desc = "非椭圆形状"
    print(f"  形状特征: {shape_desc}")
