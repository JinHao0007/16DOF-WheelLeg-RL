"""mjlab asset and action configuration for the 16DOG-URDF-2 X-stance (F: 0/+40/-62, R: 0/-40/+62) pose."""
from __future__ import annotations

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.sim import MujocoCfg

from stand_model import STAND_KEY, load_stand_spec

LEGS = ("FR", "FL", "RR", "RL")
LEG_JOINTS = tuple(f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf"))
WHEEL_JOINTS = tuple(f"{leg}_wheel_joint" for leg in LEGS)
CONTROL_JOINTS = LEG_JOINTS + WHEEL_JOINTS


def load_robot_spec() -> mujoco.MjSpec:
    spec = load_stand_spec()
    spec.delete(spec.geom("floor"))
    spec.delete(spec.key(STAND_KEY))
    defaults = mujoco.MjSpec().option
    spec.option.integrator = defaults.integrator
    spec.option.cone = defaults.cone
    spec.option.impratio = defaults.impratio
    return spec


def make_robot_cfg() -> EntityCfg:
    spec = load_stand_spec()
    qpos = tuple(spec.key(STAND_KEY).qpos)
    joint_pos = {
        joint.name: float(position)
        for joint, position in zip(spec.joints[1:], qpos[7:], strict=True)
    }
    return EntityCfg(
        spec_fn=load_robot_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=qpos[:3],
            rot=qpos[3:7],
            joint_pos=joint_pos,
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlActuatorCfg(target_names_expr=LEG_JOINTS, command_field="position"),
                XmlActuatorCfg(target_names_expr=WHEEL_JOINTS, command_field="velocity"),
            ),
        ),
    )


def make_action_cfg() -> dict[str, JointPositionActionCfg | JointVelocityActionCfg]:
    leg_scales = {
        name: 0.125 if name.endswith("_hip_joint") else 0.25
        for name in LEG_JOINTS
    }
    return {
        "leg_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=LEG_JOINTS,
            scale=leg_scales,
            use_default_offset=True,
        ),
        "wheel_vel": JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=WHEEL_JOINTS,
            scale=5.0,
            use_default_offset=True,
        ),
    }


def make_physics_cfg() -> MujocoCfg:
    return MujocoCfg(timestep=0.002, integrator="implicitfast", cone="elliptic", impratio=10.0)
