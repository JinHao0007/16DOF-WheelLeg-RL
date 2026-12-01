"""Versioned physical profile; legacy constants and controller remain untouched."""
from dataclasses import replace
import numpy as np
import torch
from wheelleg_unified.actions import (
    apply_unified_actions as apply_legacy_actions, UnifiedAction,
)
from wheelleg_unified.spec import JOINTS, WHEELS, REFERENCE, SCALES, BOUNDS
from .core import TORQUE_LIMITS
from .spec import get_action_spec, get_robot_spec


def apply_unified_actions(cfg):
    # Legacy builder gives us the exact reference, bounded PD and A-16 pipeline.
    # Replace instance configs, never mutate shared globals or monkey-patch code.
    apply_legacy_actions(cfg)
    asset = cfg.scene.entities['robot']
    groups = tuple(replace(a, effort_limit=19. if any('wheel' in p for p in a.target_names_expr) else 60.)
                   for a in asset.articulation.actuators)
    cfg.scene.entities['robot'] = replace(asset, articulation=replace(asset.articulation,actuators=groups))
    cfg.unified_action_spec = get_action_spec()
    cfg.motor_load_robot_spec = get_robot_spec()
    return cfg


def validate_action_contract(env):
    model = env.sim.mj_model
    if model.nu != 16: raise ValueError('Exactly 16 controlled actuators required')
    if env.cfg.unified_action_spec != get_action_spec(): raise ValueError('A-16-v2 config contract mismatch')
    if env.cfg.motor_load_robot_spec != get_robot_spec(): raise ValueError('Robot profile mismatch')
    np.testing.assert_allclose(model.body_mass.sum(),25.1,atol=1e-5)
    terms=env.action_manager._terms
    if list(terms)!=['unified'] or not isinstance(terms['unified'],UnifiedAction):
        raise ValueError('Canonical named A-16 processor required')
    processor=terms['unified'].processor
    torch.testing.assert_close(processor.reference,torch.tensor(REFERENCE+(0.,)*4,device=env.device))
    torch.testing.assert_close(processor.scale,torch.tensor(SCALES+(10.,)*4,device=env.device))
    np.testing.assert_allclose(processor.bounds.cpu(),BOUNDS+((-20.,20.),)*4)
    expected_alpha = np.array([1-np.exp(-2*np.pi*5/50)]*12+[1-np.exp(-2*np.pi*15/50)]*4)
    np.testing.assert_allclose(processor.alpha.cpu(),expected_alpha,rtol=1e-6)
    for i,name in enumerate(JOINTS+WHEELS):
        jid=model.joint('robot/'+name).id
        aids=np.flatnonzero(model.actuator_trnid[:,0]==jid)
        if len(aids)!=1: raise ValueError('Duplicate/missing actuator: '+name)
        aid=int(aids[0]); effort=TORQUE_LIMITS[i]
        if not model.actuator_forcelimited[aid]: raise ValueError('Motor limit disabled')
        np.testing.assert_allclose(model.actuator_forcerange[aid],[-effort,effort])
        if i<12:
            np.testing.assert_allclose(model.jnt_range[jid],BOUNDS[i])
            if not model.jnt_limited[jid] or not model.actuator_ctrllimited[aid]:
                raise ValueError('Joint/target limit disabled')
            np.testing.assert_allclose(model.actuator_ctrlrange[aid],BOUNDS[i])
            kp=150. if 'calf' in name else 80.
            np.testing.assert_allclose(model.actuator_gainprm[aid,0],kp)
            np.testing.assert_allclose(model.actuator_biasprm[aid,1:3],[-kp,-3.5])
        else:
            np.testing.assert_allclose(model.actuator_gainprm[aid,0],1.)
            np.testing.assert_allclose(model.actuator_biasprm[aid,2],-1.)
    if abs(env.physics_dt-.005)>1e-9 or env.cfg.decimation!=4:
        raise ValueError('50Hz control / 200Hz physics required')
    return get_robot_spec()
