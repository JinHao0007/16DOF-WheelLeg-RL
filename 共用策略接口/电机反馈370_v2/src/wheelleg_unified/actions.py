"""A-16-v1 controller: named joints, physical clipping, delay and two-tap FIR."""
from dataclasses import dataclass, replace
from types import MethodType
import math
import mujoco
import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.actuator.builtin_actuator import BuiltinPositionActuator
from .spec import JOINTS, WHEELS, REFERENCE, BOUNDS, SCALES, get_action_spec


class ActionProcessor:
    """Simulator-independent batched controller; raw observation is not filtered."""
    def __init__(self, n, device='cpu', training=False):
        self.n,self.device,self.training=n,device,training
        self.reference=torch.tensor(REFERENCE+(0.,)*4,device=device)
        self.scale=torch.tensor(SCALES+(10.,)*4,device=device)
        self.bounds=torch.tensor(BOUNDS+((-20.,20.),)*4,device=device)
        self.lo=(self.bounds[:,0]-self.reference)/self.scale
        self.hi=(self.bounds[:,1]-self.reference)/self.scale
        self.alpha=torch.tensor([1-math.exp(-2*math.pi*5/50)]*12+[1-math.exp(-2*math.pi*15/50)]*4,device=device)
        self.buffer=torch.zeros(3,n,16,device=device)
        self.previous=torch.zeros(n,16,device=device)
        self.raw=torch.zeros_like(self.previous)
        self.target=self.reference.expand(n,16).clone()
        self.delay=torch.zeros(n,2,device=device,dtype=torch.long)
        self.reset()

    def reset(self, ids=None):
        ids=torch.arange(self.n,device=self.device) if ids is None else ids
        self.buffer[:,ids]=0
        self.previous[ids]=0
        self.raw[ids]=0
        self.target[ids]=self.reference
        self.delay[ids]=torch.randint(0,3,(len(ids),2),device=self.device) if self.training else 0

    def process(self, action):
        if action.shape!=(self.n,16): raise ValueError(f'Expected [{self.n},16], got {tuple(action.shape)}')
        if not torch.isfinite(action).all(): raise ValueError('Nonfinite policy action; no actuator update')
        self.raw.copy_(action)
        clipped=action.clamp(self.lo,self.hi)
        self.buffer=torch.cat((self.buffer[1:],clipped[None]),0)
        per_joint_delay=torch.cat((self.delay[:,0:1].expand(-1,12),self.delay[:,1:2].expand(-1,4)),1)
        delayed=self.buffer[2-per_joint_delay,torch.arange(self.n,device=self.device)[:,None],torch.arange(16,device=self.device)[None,:]]
        filtered=self.alpha*delayed+(1-self.alpha)*self.previous
        self.previous.copy_(delayed)
        self.target.copy_((self.reference+self.scale*filtered).clamp(self.bounds[:,0],self.bounds[:,1]))
        return self.target


@dataclass(kw_only=True)
class UnifiedActionCfg(ActionTermCfg):
    training: bool=False
    def build(self,env): return UnifiedAction(self,env)


class UnifiedAction(ActionTerm):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.legs=self._entity.find_joints(JOINTS,preserve_order=True)[0]
        self.wheels=self._entity.find_joints(WHEELS,preserve_order=True)[0]
        self.processor=ActionProcessor(env.num_envs,env.device,cfg.training)

    @property
    def action_dim(self): return 16
    @property
    def raw_action(self): return self.processor.raw
    def process_actions(self,actions): self.processor.process(actions)
    def apply_actions(self):
        target=self.processor.target
        bias=self._entity.data.encoder_bias[:,self.legs]
        self._entity.set_joint_position_target(target[:,:12]-bias,joint_ids=self.legs)
        self._entity.set_joint_velocity_target(target[:,12:],joint_ids=self.wheels)
    def reset(self,env_ids=None):
        if isinstance(env_ids,slice): env_ids=torch.arange(self.num_envs,device=self.device)[env_ids]
        self.processor.reset(env_ids)


def edit_bounded(self,spec,names):
    BuiltinPositionActuator.edit_spec(self,spec,names)
    for act in spec.actuators:
        if act.target in names:
            act.inheritrange=0.
            act.ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE
            act.ctrlrange=spec.joint(act.target).range


class BoundedPositionCfg(BuiltinPositionActuatorCfg):
    def build(self,entity,target_ids,target_names):
        instance=super().build(entity,target_ids,target_names)
        instance.edit_spec=MethodType(edit_bounded,instance)
        return instance


def apply_training_zero(cfg):
    """Apply the permanent zero using the selected MXZ assembly (never legacy).

    The legacy helper replaces the entity with another physical profile. This
    helper preserves MXZ and uses the same versioned reference JSON by name.
    """
    from .mxz.robot_cfg import get_robot_cfg
    asset=get_robot_cfg()
    asset=replace(asset,init_state=replace(asset.init_state,
        joint_pos={**{name:float(value) for name,value in zip(JOINTS,REFERENCE)},**{name:0. for name in WHEELS}}))
    cfg.scene.entities['robot']=asset
    return cfg


def apply_unified_actions(cfg):
    # Explicit MXZ physical profile. Do not inherit the old local 30/20/5 asset.
    apply_training_zero(cfg)
    asset=cfg.scene.entities['robot']
    groups=tuple(BoundedPositionCfg(**vars(a)) if isinstance(a,BuiltinPositionActuatorCfg) else a
                 for a in asset.articulation.actuators)
    cfg.scene.entities['robot']=replace(asset,articulation=replace(asset.articulation,actuators=groups))
    training=bool(getattr(cfg,'unified_training',cfg.observations['actor'].enable_corruption))
    cfg.unified_training=training
    cfg.actions={'unified':UnifiedActionCfg(entity_name='robot',training=training)}
    cfg.unified_action_spec=get_action_spec()
    return cfg


def validate_action_contract(env):
    """Check compiled physics as well as the claimed action version."""
    import numpy as np
    from .spec import get_robot_spec
    model=env.sim.mj_model
    if model.nu!=16: raise ValueError('Requires exactly 16 managed actuators')
    np.testing.assert_allclose(model.body_mass.sum(),25.1,atol=1e-5)
    terms=env.action_manager._terms
    if list(terms)!=['unified'] or not isinstance(terms['unified'],UnifiedAction):
        raise ValueError('Requires canonical A-16-v1 action processor')
    processor=terms['unified'].processor
    torch.testing.assert_close(processor.reference,torch.tensor(REFERENCE+(0.,)*4,device=env.device))
    torch.testing.assert_close(processor.scale,torch.tensor(SCALES+(10.,)*4,device=env.device))
    for i,name in enumerate(JOINTS+WHEELS):
        jid=model.joint('robot/'+name).id
        aids=np.flatnonzero(model.actuator_trnid[:,0]==jid)
        if len(aids)!=1: raise ValueError(f'Duplicate/missing actuator: {name}')
        aid=int(aids[0])
        effort=60. if 'calf' in name else 15. if 'wheel' in name else 40.
        if not model.actuator_forcelimited[aid]: raise ValueError('Motor force limit disabled')
        np.testing.assert_allclose(model.actuator_forcerange[aid],[-effort,effort])
        if i<12:
            np.testing.assert_allclose(model.jnt_range[jid],BOUNDS[i])
            if not model.jnt_limited[jid] or not model.actuator_ctrllimited[aid]: raise ValueError('Joint/servo limit disabled')
            np.testing.assert_allclose(model.actuator_ctrlrange[aid],BOUNDS[i])
            kp=150. if 'calf' in name else 80.
            np.testing.assert_allclose(model.actuator_gainprm[aid,0],kp)
            np.testing.assert_allclose(model.actuator_biasprm[aid,1:3],[-kp,-3.5])
        else:
            np.testing.assert_allclose(model.actuator_gainprm[aid,0],1.)
            np.testing.assert_allclose(model.actuator_biasprm[aid,2],-1.)
    if abs(env.physics_dt-.005)>1e-9 or env.cfg.decimation!=4: raise ValueError('Physical timestep mismatch')
    return get_robot_spec()
