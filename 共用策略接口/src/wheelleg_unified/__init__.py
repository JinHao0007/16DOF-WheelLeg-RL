"""Shared U-346-v1 / A-16-v1 interfaces for the eight-event policy.

Importing the specification or NumPy encoder does not import ROS, mjlab or Torch.
Simulation/configuration imports are lazy, so hardware can reuse the encoding.
"""
from .spec import get_obs_spec, get_action_spec, get_robot_spec


def apply_unified_obs(cfg):
    from .observations import apply_unified_obs as apply
    return apply(cfg)


def apply_unified_actions(cfg):
    from .actions import apply_unified_actions as apply
    return apply(cfg)


def validate_observation_contract(env):
    from .observations import validate_observation_contract as validate
    return validate(env)


def validate_action_contract(env):
    from .actions import validate_action_contract as validate
    return validate(env)
