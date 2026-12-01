"""Independent diagnostic scenes, NOT a high-wall skill reward or trained model."""
import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.envs import mdp
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.tasks.registry import register_mjlab_task, list_tasks
from wheelleg_unified.examples import make_example
from wheelleg_unified.competition_terrains import RCWallTerrainCfg
from wheelleg_unified.mxz.config.rl_cfg import walk_turn_ppo_runner_cfg
from wheelleg_unified.spec import JOINTS, WHEELS, BOUNDS
from .actions import apply_unified_actions
from .observations import apply_motor_load_obs


def make_task(height=0.,num_envs=4,training=False,seed=42):
    if not 0<=height<=.30: raise ValueError('Wall height must be 0..0.30 m')
    cfg=make_example('flat',num_envs,training,seed)
    apply_unified_actions(cfg); apply_motor_load_obs(cfg)
    if height:
        terrain=RCWallTerrainCfg(proportion=1.,wall_height_range=(height,height),
            wall_length_frac=.5,wall_centers_x=(2.3,))
        cfg.scene.terrain=TerrainEntityCfg(terrain_type='generator',num_envs=num_envs,
            terrain_generator=TerrainGeneratorCfg(size=(30.,1.6),num_rows=1,num_cols=1,
                border_width=20.,curriculum=False,seed=seed,sub_terrains={'wall':terrain}))
    cfg.motor_load_wall_height=height
    cfg.episode_length_s=10.
    # Diagnostic-only costs; no world-height lift reward, old turn shaping or
    # wall-completion claim. Retain base-contact/orientation/NaN terminations.
    cfg.rewards={
        'actuator_effort':RewardTermCfg(func=mdp.joint_torques_l2,weight=-2e-5),
        'action_rate':RewardTermCfg(func=mdp.action_rate_l2,weight=-.01),
    }
    cfg.terminations['physical_abort']=TerminationTermCfg(func=PhysicsAudit,params={})
    command=cfg.commands['twist']
    command.fraction_straight=1.; command.fraction_turn_in_place=0.
    command.fraction_arc=0.; command.fraction_lateral=0.;command.rel_standing_envs=0.
    command.ranges.lin_vel_x=(.3,.3);command.ranges.lin_vel_y=(0.,0.);command.ranges.ang_vel_z=(0.,0.)
    cfg.events['reset_base'].params['pose_range']={key:(0.,0.) for key in ('x','y','z','yaw')}
    cfg.events['reset_base'].params['velocity_range']={key:(0.,0.) for key in ('x','y','z')}
    return cfg


class PhysicsAudit:
    """Capture pre-reset state. No masking physical penetration with target checks."""
    def __init__(self,cfg,env):
        self.env=env;self.asset=env.scene['robot']
        self.ids=self.asset.find_joints(JOINTS+WHEELS,preserve_order=True)[0]
        self.bounds=torch.tensor(BOUNDS,device=env.device)
        env._load_v2_audit=self; self.last={};self.max_penetration=0.
    def reset(self,env_ids=None):pass #Preserve terminal evidence for the wrapper.
    def __call__(self,env):
        data=self.asset.data;q=data.joint_pos[:,self.ids[:12]]
        target=env.action_manager._terms['unified'].processor.target
        penetration=torch.maximum(self.bounds[:,0]-q,q-self.bounds[:,1]).clamp_min(0).amax(1)
        finite=torch.isfinite(q).all(1)&torch.isfinite(data.joint_vel[:,self.ids]).all(1)
        finite&=torch.isfinite(data.qfrc_actuator[:,self.ids]).all(1)&torch.isfinite(data.root_link_pos_w).all(1)
        target_ok=torch.isfinite(target).all(1)&(target[:,12:].abs()<=20.+1e-6).all(1)
        target_ok&=((target[:,:12]>=self.bounds[:,0]-1e-6)&(target[:,:12]<=self.bounds[:,1]+1e-6)).all(1)
        self.last={'penetration':penetration.clone(),'finite':finite.clone(),'target_ok':target_ok.clone(),
            'joint_pos':q.clone(),'target':target.clone(),'torque':data.qfrc_actuator[:,self.ids].clone()}
        self.max_penetration=max(self.max_penetration,float(penetration.max()))
        return ~finite|~target_ok|(penetration>.01)


class DiagnosticWrapper(RslRlVecEnvWrapper):
    def __init__(self,env):super().__init__(env,clip_actions=None)
    def step(self,action):
        result=super().step(action);d=self.env._load_v2_audit.last
        if not d['finite'].all() or not d['target_ok'].all() or d['penetration'].max()>.01:
            error=RuntimeError('Physical audit failed: nonfinite/target error/actual penetration >0.01rad')
            error.diagnostic={k:v.cpu() for k,v in d.items()};raise error
        return result


def agent_config():
    cfg=walk_turn_ppo_runner_cfg('motor_load_v2_interface_only')
    cfg.upload_model=False;cfg.clip_actions=None
    cfg.actor.distribution_cfg['init_std']=.05
    cfg.algorithm.learning_rate=1e-4;cfg.algorithm.schedule='fixed'
    return cfg


def register_tasks():
    from .checkpoints import MotorLoadRunner
    for label,height in (('Flat',0.),('Wall3cm',.03)):
        name=f'Robot-16DOF-MotorLoad-{label}-v2'
        if name not in list_tasks():
            register_mjlab_task(task_id=name,env_cfg=make_task(height,256,True),
                play_env_cfg=make_task(height,1,False),rl_cfg=agent_config(),runner_cls=MotorLoadRunner)
