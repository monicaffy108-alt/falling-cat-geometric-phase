#!/usr/bin/env python3
"""
Convert real Mini Cheetah URDF to MuJoCo MJCF format.
Extracts inertial properties and joint structure from the URDF,
creates a simplified geometric model (capsules/boxes) for fast simulation.
"""

import xml.etree.ElementTree as ET
import os

URDF_PATH = os.path.expanduser(
    "~/.cache/robot_descriptions/mini_cheetah_urdf/urdf/mini_cheetah.urdf"
)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(BASE_DIR, "models", "mini_cheetah_real.xml")

JOINT_LIMITS = {
    'torso_to_abduct_fr_j': (-0.6, 0.6),
    'torso_to_abduct_fl_j': (-0.6, 0.6),
    'torso_to_abduct_br_j': (-0.6, 0.6),
    'torso_to_abduct_bl_j': (-0.6, 0.6),
    'abduct_fr_to_thigh_fr_j': (-1.5, 0.8),
    'abduct_fl_to_thigh_fl_j': (-1.5, 0.8),
    'abduct_br_to_thigh_br_j': (-1.5, 0.8),
    'abduct_bl_to_thigh_bl_j': (-1.5, 0.8),
    'thigh_fr_to_knee_fr_j': (-2.3, -0.1),
    'thigh_fl_to_knee_fl_j': (-2.3, -0.1),
    'thigh_br_to_knee_br_j': (-2.3, -0.1),
    'thigh_bl_to_knee_bl_j': (-2.3, -0.1),
}

GEAR_RATIOS = {
    'abduct': 5.0,
    'thigh': 10.0,
    'knee': 8.0,
}


def v3_str(v, fmt='%.6f'):
    """Format a 3-vector as space-separated string."""
    return ' '.join(fmt % x for x in v)


def v6_str(v, fmt='%.8f'):
    """Format a 6-vector as space-separated string."""
    return ' '.join(fmt % x for x in v)


def get_gear(jname):
    if 'abduct' in jname:
        return GEAR_RATIOS['abduct']
    elif 'thigh' in jname:
        return GEAR_RATIOS['thigh']
    elif 'knee' in jname:
        return GEAR_RATIOS['knee']
    return 5.0


def parse_urdf(urdf_path):
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    links = {}
    joints = []

    for link_elem in root.findall('link'):
        name = link_elem.get('name')
        inertial = link_elem.find('inertial')
        mass = 0.0
        i_origin = [0, 0, 0]
        i_rpy = [0, 0, 0]
        inertia = [0, 0, 0, 0, 0, 0]

        if inertial is not None:
            mass_elem = inertial.find('mass')
            if mass_elem is not None:
                mass = float(mass_elem.get('value', 0))
            o = inertial.find('origin')
            if o is not None:
                i_origin = [float(x) for x in o.get('xyz', '0 0 0').split()]
                i_rpy = [float(x) for x in o.get('rpy', '0 0 0').split()]
            ie = inertial.find('inertia')
            if ie is not None:
                inertia = [
                    float(ie.get('ixx', 0)),
                    float(ie.get('ixy', 0)),
                    float(ie.get('ixz', 0)),
                    float(ie.get('iyy', 0)),
                    float(ie.get('iyz', 0)),
                    float(ie.get('izz', 0)),
                ]

        # Estimate geometry
        if 'body' in name or 'torso' in name:
            geom_type = 'box'
            geom_size = [0.19, 0.07, 0.045]
        elif 'abduct' in name or 'abad' in name:
            geom_type = 'box'
            geom_size = [0.03, 0.035, 0.05]
        elif 'thigh' in name or 'upper' in name:
            geom_type = 'capsule'
            geom_size = [0.02, 0.10]
        elif 'knee' in name or 'shin' in name or 'lower' in name:
            geom_type = 'capsule'
            geom_size = [0.016, 0.11]
        elif 'foot' in name or 'toe' in name:
            geom_type = 'sphere'
            geom_size = [0.012]
        else:
            geom_type = 'box'
            geom_size = [0.03, 0.03, 0.03]

        links[name] = {
            'mass': mass,
            'i_origin': i_origin,
            'i_rpy': i_rpy,
            'inertia': inertia,
            'geom_type': geom_type,
            'geom_size': geom_size,
        }

    for joint_elem in root.findall('joint'):
        name = joint_elem.get('name')
        jtype = joint_elem.get('type', 'fixed')
        parent = joint_elem.find('parent').get('link')
        child = joint_elem.find('child').get('link')
        origin_xyz = [0, 0, 0]
        axis = [0, 0, 1]

        o = joint_elem.find('origin')
        if o is not None:
            origin_xyz = [float(x) for x in o.get('xyz', '0 0 0').split()]

        a = joint_elem.find('axis')
        if a is not None:
            axis = [float(x) for x in a.get('xyz', '0 0 1').split()]

        joints.append({
            'name': name,
            'type': jtype,
            'parent': parent,
            'child': child,
            'origin': origin_xyz,
            'axis': axis,
        })

    return links, joints


def build_mjcf(links, joints):
    L = []  # lines
    L.append('<?xml version="1.0"?>')
    L.append('<mujoco model="mini_cheetah_real">')
    L.append('')
    L.append('  <compiler angle="radian" autolimits="true" balanceinertia="true" discardvisual="false"/>')
    L.append('')
    L.append('  <option gravity="0 0 -9.81" timestep="0.002">')
    L.append('    <flag contact="enable"/>')
    L.append('  </option>')
    L.append('')
    L.append('  <default>')
    L.append('    <default class="leg">')
    L.append('      <geom condim="3" solimp="0.9 0.95 0.01" solref="0.02 1" friction="0.8 0.1 0.1"/>')
    L.append('      <joint damping="0.1" armature="0.001"/>')
    L.append('    </default>')
    L.append('  </default>')
    L.append('')
    L.append('  <asset>')
    L.append('    <texture name="grid" type="2d" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" width="512" height="512"/>')
    L.append('    <material name="grid" texture="grid" texuniform="true" texrepeat="20 20" reflectance="0.2"/>')
    L.append('    <material name="body_mat" rgba="0.85 0.25 0.25 1" specular="0.5" shininess="0.05"/>')
    L.append('    <material name="leg_mat" rgba="0.2 0.45 0.75 1" specular="0.5" shininess="0.05"/>')
    L.append('    <material name="foot_mat" rgba="0.15 0.15 0.15 1" specular="0.3"/>')
    L.append('  </asset>')
    L.append('')
    L.append('  <worldbody>')
    L.append('    <light directional="true" pos="0 0 3" dir="0 0 -1" diffuse="0.8 0.8 0.8" specular="0.3 0.3 0.3"/>')
    L.append('    <geom name="floor" type="plane" size="10 10 0.1" material="grid" pos="0 0 0"/>')
    L.append('')
    L.append('    <body name="body" pos="0 0 1.0">')
    L.append('      <freejoint name="root"/>')

    # Body inertial
    bl = links['body']
    ixx, ixy, ixz, iyy, iyz, izz = bl['inertia']
    full_inertia_str = '%.8f %.8f %.8f %.8f %.8f %.8f' % (ixx, iyy, izz, ixy, ixz, iyz)
    L.append('      <inertial pos="%s" mass="%.6f" fullinertia="%s"/>' % (
        v3_str(bl['i_origin']), bl['mass'], full_inertia_str))
    L.append('      <geom name="body_geom" type="box" size="%s" material="body_mat"/>' % v3_str(bl['geom_size'], '%.4f'))

    def add_children(parent_name, indent):
        for joint in joints:
            if joint['parent'] != parent_name:
                continue
            child_name = joint['child']
            jname = joint['name']
            jpos_str = v3_str(joint['origin'])
            jaxis_str = v3_str(joint['axis'], '%.3f')
            jrange = JOINT_LIMITS.get(jname, (-1.5, 1.5))
            jrange_str = '%.3f %.3f' % jrange
            gear = get_gear(jname)

            ld = links[child_name]
            gt = ld['geom_type']
            gs = ld['geom_size']

            L.append('%s<body name="%s" pos="%s">' % (indent, child_name, jpos_str))
            L.append('%s  <joint name="%s" type="hinge" axis="%s" range="%s" damping="0.2" armature="0.002"/>' % (
                indent, jname, jaxis_str, jrange_str))

            # Inertial
            ixx, ixy, ixz, iyy, iyz, izz = ld['inertia']
            fi = '%.8f %.8f %.8f %.8f %.8f %.8f' % (ixx, iyy, izz, ixy, ixz, iyz)
            L.append('%s  <inertial pos="%s" mass="%.6f" fullinertia="%s"/>' % (
                indent, v3_str(ld['i_origin']), ld['mass'], fi))

            # Geom
            mat = 'leg_mat'
            if 'body' in child_name:
                mat = 'body_mat'
            elif 'knee' in child_name or 'shin' in child_name or 'lower' in child_name:
                mat = 'leg_mat'
            elif 'foot' in child_name or 'toe' in child_name:
                mat = 'foot_mat'

            if gt == 'box':
                L.append('%s  <geom name="%s_geom" type="box" size="%s" material="%s" class="leg"/>' % (
                    indent, child_name, v3_str(gs, '%.4f'), mat))
            elif gt == 'capsule':
                r, half_l = gs[0], gs[1]
                fromto = '0 0 %.4f 0 0 %.4f' % (-half_l, half_l)
                L.append('%s  <geom name="%s_geom" type="capsule" size="%.4f %.4f" fromto="%s" material="%s" class="leg"/>' % (
                    indent, child_name, r, half_l, fromto, mat))
            elif gt == 'sphere':
                L.append('%s  <geom name="%s_geom" type="sphere" size="%.4f" material="%s" class="leg"/>' % (
                    indent, child_name, gs[0], mat))

            add_children(child_name, indent + '  ')
            L.append('%s</body>' % indent)

    add_children('body', '      ')

    L.append('    </body>')
    L.append('  </worldbody>')
    L.append('')

    # Actuators
    L.append('  <actuator>')
    for joint in joints:
        if joint['type'] == 'fixed':
            continue
        jname = joint['name']
        gear = get_gear(jname)
        L.append('    <motor name="%s_motor" joint="%s" gear="%.1f" ctrllimited="true" ctrlrange="-20 20"/>' % (
            jname, jname, gear))
    L.append('  </actuator>')
    L.append('')

    L.append('</mujoco>')
    return '\n'.join(L)


def main():
    print('Parsing URDF: %s' % URDF_PATH)
    links, joints = parse_urdf(URDF_PATH)

    print('  Found %d links' % len(links))
    print('  Found %d joints' % len(joints))
    total_mass = sum(l['mass'] for l in links.values())
    print('  Total mass: %.3f kg' % total_mass)

    mjcf = build_mjcf(links, joints)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, 'w') as f:
        f.write(mjcf)
    print('  Output: %s' % OUTPUT_PATH)

    # Verify
    try:
        import mujoco
        model = mujoco.MjModel.from_xml_path(OUTPUT_PATH)
        print('  ✓ Model loads successfully!')
        print('    Bodies: %d' % model.nbody)
        print('    Joints: %d' % model.njnt)
        print('    qpos: %d' % model.nq)
        print('    Actuators: %d' % model.nu)
        print('    Geoms: %d' % model.ngeom)
        print('    Total mass: %.3f kg' % model.body_mass.sum())

        # Quick test: zero-gravity scissor gait
        model.opt.gravity[:] = [0, 0, 0]
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        print('  ✓ Forward dynamics OK')
    except Exception as e:
        print('  ✗ Failed: %s' % e)
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
