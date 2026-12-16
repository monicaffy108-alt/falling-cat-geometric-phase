#!/usr/bin/env python3
"""
Test 2: Viewer with callback (sinusoidal control)
"""
import mujoco
import numpy as np
from mujoco import viewer

m = mujoco.MjModel.from_xml_path('sim/models/quadruped_3d_spine.xml')
d = mujoco.MjData(m)

print("Model loaded OK")
print("nq:", m.nq, "nv:", m.nv, "nu:", m.nu)

# 初始姿态
d.qpos[2] = 3.0
d.qpos[3:7] = [0, 0, 1, 0]
mujoco.mj_forward(m, d)

# 找脊椎 pitch actuator
spine_idx = None
for i in range(m.nu):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    if name and 'spine' in name and 'pitch' in name:
        spine_idx = i
        print(f"Spine pitch actuator: {name} (idx={i})")
        break

dt = float(m.opt.timestep)
step = [0]

def callback(model_cb, data_cb):
    s = step[0]
    step[0] += 1
    if spine_idx is not None:
        phase = 2 * np.pi * 2.0 * s * dt
        data_cb.ctrl[spine_idx] = 0.5 * 5 * np.sin(phase)

print("Launching viewer with sinusoidal control...")
viewer.launch(m, d, callback=callback)
print("Done")
