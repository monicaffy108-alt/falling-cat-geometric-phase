<div align="center">

# 🐱 Min-Cat

## 从几何相位到四足机器人空中翻身的最小模型研究

**Open Science Hackathon 2026 Project**

[![MuJoCo](https://img.shields.io/badge/Simulator-MuJoCo-00ADD8?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0id2hpdGUiPjxwYXRoIGQ9Ik0xMiAyTDIgN2wxMCA1IDEwLTVMMTIgMnoiLz48cGF0aCBkPSJNMiAxN2wxMCA1IDEwLTVNMiAxMmwxMCA1IDEwLTUiIGZpbGw9Im5vbmUiIHN0cm9rZT0id2hpdGUiIHN0cm9rZS13aWR0aD0iMiIvPjwvc3ZnPg==)](https://mujoco.org/)
[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)]()

---

</div>

## 📖 项目简介

落猫问题——猫如何在零初始角动量的情况下始终四脚着地——是物理学中一个百年谜题，也是**几何相位**（geometric phase）理论的经典案例。通过周期性地改变身体形状（在"形状空间"中画一个闭合回路），猫能够获得净的整体朝向变化。

本项目从最小模型出发，**自底向上**地系统研究这一现象：从 2D 平面四足模型起步，逐步扩展到 3D 四足机器人、带脊椎关节的增强模型，最终在 Mini-Cheetah 风格的机器人上通过轨迹优化实现高效翻身。所有仿真基于 MuJoCo 物理引擎，旨在串联起 Kane & Scher 两体模型、Square Cat 规范理论、以及 Mini Cheetah 机器人实现这三大经典研究。

---

## 🌟 核心结果亮点

<div align="center">

| 研究维度 | 核心成果 | 量化指标 |
|:--------:|:--------|:--------:|
| 🧩 **2D 几何相位验证** | 旋转量与形状回路面积线性相关 | **R² = 0.92** |
| 🚣 **3D Paddle 模式** | 发现新型划桨步态，每周期滚动翻转 | **~2° / cycle** |
| 🦴 **脊椎增强模型** | 单脊椎关节带来俯仰翻身效率飞跃 | **94× 提升** |
| ⚡ **轨迹优化** | Fourier 参数化 + SLSQP 优化翻身步态 | **177% 提升** |

</div>

> **关键洞察**：脊椎灵活性是空中翻身效率的决定性因素——仅增加 1 个脊椎关节，俯仰方向翻身效率提升 94 倍，直接验证了 Kane & Scher 两体模型的核心洞见。

---

## 📁 项目结构

```
.
├── sim/
│   ├── models/                  # MuJoCo 模型文件
│   │   ├── planar_quadruped_2d.xml    # 2D 平面四足模型
│   │   ├── quadruped_3d.xml           # 3D 四足机器人（12 DOF）
│   │   ├── quadruped_3d_spine.xml     # 带脊椎的 3D 模型（14 DOF）
│   │   └── mini_cheetah.xml           # Mini-Cheetah 风格模型
│   │
│   ├── scripts/                 # 仿真与分析脚本
│   │   ├── 01_free_fall_test.py        # 自由落体基准测试
│   │   ├── 02_controlled_righting.py   # 受控翻身实验
│   │   ├── 03_geometric_phase_analysis.py  # 2D 几何相位分析
│   │   ├── 04_visualize_animation.py   # 动画可视化
│   │   ├── 05_trajectory_optimization.py   # 轨迹优化（初版）
│   │   ├── 06_curvature_field.py       # 曲率场可视化
│   │   ├── 06b_phase_analysis.py       # 形状对比与相位分析
│   │   ├── 07_3d_righting.py           # 3D 翻身模式探索
│   │   ├── 07b_3d_paddle_analysis.py   # 3D Paddle 模式深入分析
│   │   ├── 08_gravity_fall.py          # 重力下落实验
│   │   ├── 09_mini_cheetah_falling_cat.py  # Mini Cheetah 实验
│   │   ├── 11_spine_geometric_phase.py # 脊椎模型几何相位
│   │   ├── 12_trajopt_ilqr.py          # Fourier 轨迹优化
│   │   └── viewer_*.py                 # 交互式查看器系列
│   │
│   └── results/                 # 结果图表与动画
│       ├── 03_geometric_phase_analysis.png
│       ├── 04_righting_animation.gif
│       ├── 06_curvature_field.png
│       ├── 07_3d_righting.png
│       ├── 07b_3d_paddle_analysis.png
│       ├── 11_spine_analysis.png
│       ├── 12_trajopt_ilqr.png
│       └── research_film.mp4         # 研究视频（26s）
│
├── references/                  # 参考文献 PDF
│   ├── kane_scher_1969.pdf           # Kane & Scher (1969) — 两体猫模型
│   ├── square_cat.pdf                # Shapere & Wilczek — Square Cat 模型
│   └── mini_cheetah_falling_cat.pdf  # Kurtz et al. (2022) — Mini Cheetah
│
├── paper_outline.md             # 论文大纲与草稿
├── paper.md                     # 完整论文
└── README.md
```

---

## 🚀 快速开始

### 环境要求

- Python 3.8+
- MuJoCo 4.x

### 安装依赖

```bash
pip install mujoco numpy scipy matplotlib glfw mujoco-python-viewer
```

### 运行核心实验

```bash
cd sim/scripts

# ① 2D 几何相位验证（形状对比 + 面积定律）
python3 06b_phase_analysis.py

# ② 3D Paddle 模式分析（角动量守恒 + 频率无关性）
python3 07b_3d_paddle_analysis.py

# ③ 脊椎模型对比（94× 提升验证）
python3 11_spine_geometric_phase.py

# ④ 轨迹优化（Fourier + SLSQP）
python3 12_trajopt_ilqr.py

# ⑤ 交互式 3D 查看器（键盘控制）
python3 viewer_3d_paddle.py
```

### 交互式查看器按键说明

| 按键 | 功能 |
|:----:|:-----|
| `Space` | 暂停 / 继续 |
| `M` | 切换模式（paddle / tuck_twist / wobble） |
| `R` | 重置机器人 |
| `+` / `-` | 加速 / 减速 |
| `Q` / `Esc` | 退出 |

> **注意**：避免在查看器窗口内点击鼠标，部分系统可能导致崩溃。请使用键盘控制。

---

## 🧭 研究故事线

### 第一站：2D 平面模型 — 验证几何相位

> *「形状回路面积决定旋转量」*

我们从最简的 2D 平面四足模型出发（躯干 + 前后腿），系统验证几何相位理论的核心预测：

- ✅ **面积定律**：净旋转与形状空间回路面积线性相关（R² = 0.92）
- ✅ **8 字抵消**：8 字形轨迹产生 ~0° 旋转（正负面积抵消），与理论完全一致
- ✅ **形状对比**：椭圆 > 矩形 > 菱形，椭圆接近最优

平均曲率约 1.82 °/rad²，与 Square Cat 模型定性一致。

### 第二站：3D 四足模型 — 发现 Paddle 模式

> *「划桨步态——3D 空间的几何相位」*

扩展到 12 自由度全 3D 四足模型后，我们探索了多种步态模式，发现 **Paddle（划桨）模式** 最为高效：

- 每条腿在（外展, 屈曲）空间中画椭圆
- 右腿顺时针、左腿逆时针，前后腿相位错开
- 每周期产生 ~2° 滚动旋转

几何相位特征全部成立：角动量守恒（L_total ≈ 0）、频率无关（0.5–3 Hz 均为 ~2–3°/周期）、逐周期线性累积。

### 第三站：脊椎增强模型 — 94 倍效率飞跃

> *「脊椎才是关键——Kane & Scher 的预言成真」*

受 Kane & Scher 两体模型启发，我们将躯干一分为二，加入 2 自由度脊椎关节：

| 模式 | 无脊椎 | 有脊椎 | 提升倍数 |
|:----:|:------:|:------:|:--------:|
| **俯仰（Pitch）** | ~0.01°/cycle | **~1.13°/cycle** | **94×** |
| **滚动（Roll）** | ~5.5°/cycle | **~9.1°/cycle** | 65% |

**核心机制**：脊椎弯曲创造了前后半身的转动惯量不对称——前半身收起时转动惯量小、转速快，后半身伸展时转动惯量大、转速慢，一个周期下来产生净旋转。这正是 Kane & Scher 在 1969 年提出的核心机制。

### 第四站：轨迹优化 — 177% 性能提升

> *「让最优轨迹自己说话」*

在 Mini-Cheetah 风格模型上，我们用 Fourier 级数参数化 4 个髋关节轨迹，通过 SLSQP 优化最大化每周期俯仰旋转：

| 步态 | 每周期旋转 | 相对提升 |
|:----:|:----------:|:--------:|
| 正弦剪式步态 | 4.8° | 基准 |
| **优化轨迹** | **13.3°** | **+177%** |

优化发现的非正弦轨迹能更有效地利用曲率场，证明对于复杂模型，简单周期步态远非最优。这一结果与 Kurtz 等人在 Mini Cheetah 硬件上的 DDP 优化结果形成有趣的呼应。

---

## 📚 参考文献

| # | 论文 | 核心贡献 |
|:-:|:-----|:---------|
| 1 | **Kane & Scher (1969)** <br/>*A dynamical explanation of the falling cat phenomenon* <br/>Int. J. Solids Structures | 经典两体猫模型——首次用动力学解释落猫翻身，提出脊椎弯曲的核心作用 |
| 2 | **Shapere & Wilczek (1989)** <br/>*Gauge kinematics of deformable bodies* <br/>Am. J. Phys. | Square Cat 最小模型——用规范理论语言重新诠释落猫问题，解析曲率张量 |
| 3 | **Kurtz et al. (2022)** <br/>*Mini Cheetah, the Falling Cat* <br/>IEEE ICRA | 首个四足机器人硬件实现——DDP 轨迹优化 + 学习型反射网络，3 米下落完成 90° 翻身 |

---

## 👥 团队

| 角色 | 职责 |
|:----:|:-----|
| 🔢 **数学成员** | 几何相位理论、数学推导 |
| 🤖 **仿真负责人** | MuJoCo 仿真、轨迹优化 |
| 📝 **论文撰写** | 论文大纲与撰写 |

*Open Science Hackathon 2026*

---

<div align="center">

**从一只下落的猫，到几何相位的深邃世界。** 🐱 → 🧮 → 🤖

</div>
