"""Bind the revised robot asset to the original policy's control contract."""
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp.actions.actions import (
    JointPositionAction, JointPositionActionCfg, JointVelocityAction, JointVelocityActionCfg,
)
from mjlab.managers import RewardTermCfg
from mjlab.sensor import ContactMatch

from flat.robot_cfg import CONTROL_JOINTS, LEG_JOINTS, WHEEL_JOINTS
from flat.stand_model import load_stand_spec
from flat.task import FlatCommand, FlatCommandCfg, make_cfg, mirrored_leg_error

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
SOURCE_MODEL = PROJECT / 'sim.xml'
REF = np.deg2rad([0, 45, -90] * 2 + [0, -45, 90] * 2 + [0] * 4)
SCALES = np.array([.125, .25, .25] * 4 + [5.] * 4)
STAND_KEY = 'stand_45_90'


@lru_cache(maxsize=1)
def mesh_assets():
    return {f'meshes_visual/{p.name}': p.read_bytes() for p in (PROJECT / 'meshes_visual').glob('*.STL')}


def load_xml(xml):
    return mj.MjSpec.from_string(xml, assets=mesh_assets())


def make_transfer_xml():
    tree = ET.fromstring(SOURCE_MODEL.read_text(encoding='utf-8'))
    tree.set('model', '16DOG-transfer-flat')
    old_actuators = tree.find('actuator')
    assert old_actuators is not None
    tree.remove(old_actuators)
    joints = {joint.get('name'): joint for joint in tree.findall('.//worldbody//joint')}
    assert set(joints) == set(CONTROL_JOINTS)
    actuators = ET.SubElement(tree, 'actuator')
    for name in CONTROL_JOINTS:
        args = {'name': f'{name}_ctrl', 'joint': name, 'ctrllimited': 'true', 'forcelimited': 'true'}
        if name in LEG_JOINTS:
            ET.SubElement(actuators, 'position', **args, kp='80', ctrlrange=joints[name].get('range'), forcerange='-60 60')
        else:
            ET.SubElement(actuators, 'velocity', **args, kv='8', ctrlrange='-30 30', forcerange='-19 19')
    tree.remove(tree.find('keyframe'))
    model = load_xml(ET.tostring(tree, encoding='unicode')).compile()
    old = load_stand_spec().compile()
    assert (model.nq, model.nv, model.nu) == (23, 22, 16)
    data = mj.MjData(model)
    data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    for name, ref in zip(CONTROL_JOINTS, REF, strict=True):
        joint, reference_joint = model.joint(name), old.joint(name)
        np.testing.assert_allclose(joint.axis, reference_joint.axis)
        if joint.limited[0]:
            assert joint.range[0] < ref < joint.range[1]
        data.qpos[joint.qposadr[0]] = ref
        data.ctrl[model.actuator(f'{name}_ctrl').id] = ref
    mj.mj_forward(model, data)
    base = model.body('base').id
    old_data = mj.MjData(old)
    mj.mj_resetDataKeyframe(old, old_data, 0)
    mj.mj_fwdPosition(old, old_data)
    np.testing.assert_allclose(data.xaxis[[model.joint(n).id for n in CONTROL_JOINTS]],
                               old_data.xaxis[[old.joint(n).id for n in CONTROL_JOINTS]], atol=1e-6)
    bottoms = []
    for name in WHEEL_JOINTS:
        geom = model.geom(name.replace('_joint', '_Link_collision'))
        mesh = int(geom.dataid[0])
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        bottoms.append(float((vertices @ data.geom_xmat[geom.id].reshape(3, 3)[2] + data.geom_xpos[geom.id, 2]).min()))
    data.qpos[2] = -min(bottoms)
    tree.find('./worldbody/body').set('pos', f'0 0 {data.qpos[2]:.15g}')
    keyframe = ET.SubElement(tree, 'keyframe')
    ET.SubElement(keyframe, 'key', name=STAND_KEY,
                  qpos=' '.join(f'{v:.16g}' for v in data.qpos), ctrl=' '.join(f'{v:.16g}' for v in data.ctrl))
    ET.indent(tree)
    return ET.tostring(tree, encoding='unicode') + '\n', {'stand_height_m': float(data.qpos[2]),
        'total_mass_kg': float(model.body_mass.sum()), 'base_body': model.body(base).name,
        'joint_index_old': {name: int(old.joint(name).qposadr[0]) for name in CONTROL_JOINTS},
        'joint_index_new': {name: int(model.joint(name).qposadr[0]) for name in CONTROL_JOINTS},
        'leg_joint_limits_rad': {name: model.joint(name).range.tolist() for name in LEG_JOINTS}}


def native_checks(xml):
    model = load_xml(xml).compile()
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key(STAND_KEY).id)
    stand = data.qpos.copy()
    stand_ctrl = data.ctrl.copy()
    axes = [model.joint(name) for name in CONTROL_JOINTS]
    motors = [model.actuator(f'{name}_ctrl') for name in CONTROL_JOINTS]
    floor = model.geom('floor').id
    wheels = {model.geom(name.replace('_joint', '_Link_collision')).id for name in WHEEL_JOINTS}
    support = set()
    other = set()
    max_over = 0.
    for step in range(1000):
        mj.mj_step(model, data)
        assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
        for joint in axes[:12]:
            q = data.qpos[joint.qposadr[0]]
            max_over = max(max_over, joint.range[0] - q, q - joint.range[1])
        assert max_over <= .01
        for contact in data.contact:
            if floor in (contact.geom1, contact.geom2):
                geom = contact.geom2 if contact.geom1 == floor else contact.geom1
                if geom not in wheels:
                    other.add(model.geom(geom).name)
                elif step >= 950:
                    support.add(geom)
    assert support == wheels and not other and max_over == 0.
    final_height = float(data.qpos[2])
    model.opt.gravity[:] = 0.
    model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
    directions = {}
    for name, joint, motor, scale in zip(CONTROL_JOINTS, axes, motors, SCALES, strict=True):
        for sign in (1, -1):
            mj.mj_resetData(model, data)
            data.qpos[:] = stand
            data.ctrl[:] = stand_ctrl
            data.ctrl[motor.id] += sign * scale * .1
            mj.mj_forward(model, data)
            for _ in range(5):
                mj.mj_step(model, data)
            speed = float(data.qvel[joint.dofadr[0]])
            assert speed * sign > 0, (name, sign, speed)
            directions.setdefault(name, []).append(speed)
    return {'stand_time_s': 2., 'wheel_contacts_last_100ms': sorted(model.geom(i).name for i in support),
            'final_height_m': final_height, 'max_penetration_rad': max_over,
            'pulse_velocities_rad_s_positive_negative': directions}


class TransferCommand(FlatCommand):
    """Assign equal cohorts to each turn transition and preserve the flat commands."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.yaw_range = (.4, .6)
        self.straight_duration = torch.zeros_like(self.time_left)

    def _resample_command(self, env_ids):
        free = (env_ids >= 96) & (env_ids < 120)
        free_ids = env_ids[free]
        if len(free_ids):
            super()._resample_command(free_ids)
        ids = env_ids[~free]
        if not len(ids):
            return
        turn = ids < 96
        paired = ids < 64
        stop = ~turn
        first = (self.command_counter[ids] % 2) == 0
        to_straight = paired & ~first
        turning = turn & ~to_straight
        direction = torch.where((ids % 64) < 32, 1., -1.)
        direction = torch.where(paired, direction, torch.where(ids < 80, 1., -1.))
        lo, hi = self.yaw_range
        magnitude = torch.empty(len(ids), device=self.device).uniform_(lo, hi)
        self.targets[ids, 2] = turning * direction * magnitude
        self.targets[ids, 0] = torch.where(to_straight, torch.where(ids % 32 < 16, .4, -.4), .4 * (stop & first))
        duration = torch.empty(len(ids), device=self.device).uniform_(3., 5.)
        self.time_left[ids] = duration
        self.straight_duration[ids] = torch.where(to_straight, duration, 0.)
        for side in range(2):
            for direction_index in range(2):
                self.transition_counts[side, direction_index] += (to_straight & (ids // 16 == 2 * side + direction_index)).sum()


@dataclass(kw_only=True)
class TransferCommandCfg(FlatCommandCfg):
    def build(self, env):
        return TransferCommand(self, env)


def recovery_cost(env):
    term = env.command_manager.get_term('twist')
    age = term.straight_duration - term.time_left
    recovering = (term.straight_duration > 0) & (age < 2.)
    audit = env.physics_audit
    error = mirrored_leg_error(audit.robot.data.joint_pos[:, audit.leg_ids])[:, 0]
    excess = (error.abs() / np.deg2rad(8.) - 1.).clamp(0, 4)
    return recovering * excess.square().mean(1)


class PolicyJointOrder:
    # mjlab 1.4 orders JOINT actions by model order in BaseAction._find_targets.
    def _find_targets(self, cfg):
        return self._entity.find_joints(cfg.actuator_names, preserve_order=True)


class OrderedPosition(PolicyJointOrder, JointPositionAction):
    pass


class OrderedVelocity(PolicyJointOrder, JointVelocityAction):
    pass


@dataclass(kw_only=True)
class OrderedPositionCfg(JointPositionActionCfg):
    def build(self, env):
        return OrderedPosition(self, env)


@dataclass(kw_only=True)
class OrderedVelocityCfg(JointVelocityActionCfg):
    def build(self, env):
        return OrderedVelocity(self, env)


def environment_cfg(num_envs, seed, output, *, xml=None, training=False, wheel_contact=False):
    cfg = make_cfg(num_envs, seed, output, turn_training=training, trace=wheel_contact)
    if xml is None:
        return cfg
    spec = load_xml(xml)
    pose = tuple(spec.key(STAND_KEY).qpos)
    names = [joint.name for joint in spec.joints if joint.name in CONTROL_JOINTS]
    joint_pos = dict(zip(names, pose[7:], strict=True))

    def robot_spec():
        robot = load_xml(xml)
        robot.delete(robot.geom('floor'))
        robot.delete(robot.key(STAND_KEY))
        defaults = mj.MjSpec().option
        robot.option.integrator = defaults.integrator
        robot.option.cone = defaults.cone
        robot.option.impratio = defaults.impratio
        return robot

    cfg.scene.entities['robot'] = EntityCfg(spec_fn=robot_spec,
        init_state=EntityCfg.InitialStateCfg(pos=pose[:3], rot=pose[3:7], joint_pos=joint_pos),
        articulation=EntityArticulationInfoCfg(actuators=(
            XmlActuatorCfg(target_names_expr=LEG_JOINTS, command_field='position'),
            XmlActuatorCfg(target_names_expr=WHEEL_JOINTS, command_field='velocity'),
        )))
    cfg.scene.sensors = tuple(replace(s, primary=ContactMatch(mode='geom', pattern='base_collision', entity='robot'))
                              if s.name == 'base_contact' else s for s in cfg.scene.sensors)
    cfg.actions['leg_pos'] = OrderedPositionCfg(entity_name='robot', actuator_names=LEG_JOINTS,
        use_default_offset=True, scale=dict(zip(LEG_JOINTS, SCALES[:12].tolist(), strict=True)),
        clip={name: tuple(spec.joint(name).range.tolist()) for name in LEG_JOINTS})
    cfg.actions['wheel_vel'] = OrderedVelocityCfg(entity_name='robot', actuator_names=WHEEL_JOINTS,
        use_default_offset=True, scale=5., clip={'.*': (-30., 30.)})
    if training and num_envs == 128:
        cfg.commands['twist'] = TransferCommandCfg(resampling_time_range=(2., 5.))
        cfg.rewards['post_turn_recovery'] = RewardTermCfg(func=recovery_cost, weight=-.40)
    return cfg
