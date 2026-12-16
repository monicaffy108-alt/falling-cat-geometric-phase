#!/usr/bin/env python3
"""
Test 1: Can viewer launch at all?
"""
import mujoco
from mujoco import viewer

m = mujoco.MjModel.from_xml_path('sim/models/quadruped_3d_spine.xml')
d = mujoco.MjData(m)

print("Model loaded OK")
print("timestep:", m.opt.timestep)
print("Launching viewer...")

viewer.launch(m, d)
print("Viewer closed")
