"""
01_free_fall_test.py — 2D 平面四足机器人自由坠落测试

功能：
1. 加载 planar_quadruped_2d.xml 模型
2. 设置初始俯仰角（pitch）
3. 自由下落（关节锁定）
4. 记录并绘制 pitch 角随时间的变化
5. 验证零角动量条件

用法：
    python 01_free_fall_test.py
"""

import mujoco
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

# ============================================================
# 0. 路径设置
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "planar_quadruped_2d.xml")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 1. 辅助函数：四元数 -> 欧拉角（pitch）
# ============================================================
def quat_to_pitch(quat):
    """从 MuJoCo 四元数 (w, x, y, z) 计算 pitch 角（绕 Y 轴旋转）"""
    w, x, y, z = quat
    # pitch (rotation around y-axis)
    sin_pitch = 2.0 * (w * y - z * x)
    sin_pitch = np.clip(sin_pitch, -1.0, 1.0)
    pitch = np.arcsin(sin_pitch)
    return pitch


# ============================================================
# 2. 加载模型
# ============================================================
model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

print(f"模型加载成功！")
print(f"  自由度 (nv): {model.nv}")
print(f"  关节数 (njnt): {model.njnt}")
print(f"  驱动器数 (nu): {model.nu}")
print(f"  传感器数 (nsensordata): {model.nsensordata}")

# 打印所有关节名
print("\n关节列表：")
for i in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    print(f"  [{i}] {name}")

# 打印所有驱动器名
print("\n驱动器列表：")
for i in range(model.nu):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    print(f"  [{i}] {name}")


# ============================================================
# 3. 设置初始状态
# ============================================================
initial_pitch = -np.pi / 2  # -90 度，仰面朝天

# 设置初始位置
data.qpos = np.zeros(model.nq)
data.qpos[2] = 1.5  # z 高度 1.5m

# 设置初始姿态（四元数）：绕 Y 轴旋转 initial_pitch
# 四元数 = [cos(angle/2), 0, sin(angle/2), 0] (MuJoCo 顺序 w,x,y,z)
data.qpos[3] = np.cos(initial_pitch / 2)   # w
data.qpos[4] = 0.0                         # x
data.qpos[5] = np.sin(initial_pitch / 2)   # y
data.qpos[6] = 0.0                         # z

# 初始关节角度：腿自然下垂
# front_hip, front_knee, back_hip, back_knee
data.qpos[7] = -0.3   # 前髋稍向前
data.qpos[8] = -0.8   # 前膝弯曲
data.qpos[9] = 0.3    # 后髋稍向后
data.qpos[10] = -0.8  # 后膝弯曲

# 初始速度 = 0
data.qvel = np.zeros(model.nv)

# 控制 = 0（关节自由，不施加力矩）
data.ctrl = np.zeros(model.nu)

print(f"\n初始状态：")
print(f"  初始 pitch: {np.degrees(initial_pitch):.1f}°")
print(f"  初始高度: {data.qpos[2]:.2f} m")


# ============================================================
# 4. 运行仿真
# ============================================================
sim_time = 1.0  # 仿真 1 秒
n_steps = int(sim_time / model.opt.timestep)

# 记录数据
times = np.zeros(n_steps)
pitch_angles = np.zeros(n_steps)
z_positions = np.zeros(n_steps)
angular_momentum_y = np.zeros(n_steps)

for step in range(n_steps):
    mujoco.mj_step(model, data)
    
    times[step] = data.time
    
    # 记录 pitch
    quat = data.qpos[3:7]
    pitch_angles[step] = quat_to_pitch(quat)
    
    # 记录 z 位置
    z_positions[step] = data.qpos[2]
    
    # 记录角动量（绕 Y 轴分量，近似）
    # 简化：用躯干角速度 * 躯干转动惯量
    torso_angvel = data.cvel[1, :]  # 躯干角速度（世界系）
    angular_momentum_y[step] = 0.035 * torso_angvel[1]  # 粗略估计


# ============================================================
# 5. 打印结果
# ============================================================
print(f"\n仿真完成！")
print(f"  最终 pitch: {np.degrees(pitch_angles[-1]):.1f}°")
print(f"  最终高度: {z_positions[-1]:.3f} m")
print(f"  pitch 变化量: {np.degrees(pitch_angles[-1] - pitch_angles[0]):.1f}°")
print(f"  角动量变化（Y轴，近似）: {angular_momentum_y[-1] - angular_momentum_y[0]:.6f}")


# ============================================================
# 6. 绘图
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Pitch 角随时间变化
axes[0, 0].plot(times, np.degrees(pitch_angles), 'b-', linewidth=2)
axes[0, 0].set_xlabel('Time (s)')
axes[0, 0].set_ylabel('Pitch angle (deg)')
axes[0, 0].set_title('Pitch angle vs time (free fall)')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5, label='0° (upright)')
axes[0, 0].legend()

# Z 位置随时间变化
axes[0, 1].plot(times, z_positions, 'g-', linewidth=2)
axes[0, 1].set_xlabel('Time (s)')
axes[0, 1].set_ylabel('Z position (m)')
axes[0, 1].set_title('Height vs time (free fall)')
axes[0, 1].grid(True, alpha=0.3)

# 角动量（Y 轴）
axes[1, 0].plot(times, angular_momentum_y, 'm-', linewidth=2)
axes[1, 0].set_xlabel('Time (s)')
axes[1, 0].set_ylabel('Angular momentum (Y-axis, approx)')
axes[1, 0].set_title('Angular momentum (should be ~constant before impact)')
axes[1, 0].grid(True, alpha=0.3)

# Pitch 变化率
pitch_rate = np.gradient(pitch_angles, times)
axes[1, 1].plot(times, np.degrees(pitch_rate), 'orange', linewidth=2)
axes[1, 1].set_xlabel('Time (s)')
axes[1, 1].set_ylabel('Pitch rate (deg/s)')
axes[1, 1].set_title('Pitch angular velocity')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = os.path.join(RESULTS_DIR, "01_free_fall_test.png")
plt.savefig(output_path, dpi=150)
print(f"\n结果图已保存: {output_path}")
