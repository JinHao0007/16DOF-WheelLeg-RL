"""mjlab adapter with one shared, per-control-step observation snapshot."""
import torch
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import ContactSensorCfg, ContactMatch
from .spec import FIELDS, SLICES, JOINTS, WHEELS, LEGS, REFERENCE, get_obs_spec
from .sensors import UnifiedPerceptionCfg


class ObservationState:
    def __init__(self,env):
        self.env=env
        self.asset=env.scene['robot']
        self.leg_ids=self.asset.find_joints(JOINTS,preserve_order=True)[0]
        self.wheel_ids=self.asset.find_joints(WHEELS,preserve_order=True)[0]
        contact=env.scene['unified_contact']
        names=[n.rsplit('/',1)[-1] for n in contact.primary_names]
        self.contact_ids=[names.index(f'{l}_wheel_Link') for l in LEGS]
        self.ref=torch.tensor(REFERENCE,device=env.device)
        self.actor=torch.zeros(env.num_envs,346,device=env.device)
        self.critic=torch.zeros(env.num_envs,349,device=env.device)
        self.last=torch.full((env.num_envs,),-1,device=env.device,dtype=torch.long)

    def reset(self,ids=None):
        ids=slice(None) if ids is None else ids
        self.last[ids]=-1
        self.actor[ids]=0
        self.critic[ids]=0

    def compute(self):
        env=self.env
        due=self.last!=env.common_step_counter
        if not due.any(): return
        ids=due.nonzero(as_tuple=False).squeeze(-1)
        data=self.asset.data
        sensor=env.scene['unified_perception'].data
        # Manager records last submitted action by the time the next observation
        # is computed. Using prev_action here would add an unintended extra step.
        values={'base_ang_vel':data.root_link_ang_vel_b[ids],
            'projected_gravity':data.projected_gravity_b[ids],
            'command':env.command_manager.get_command('twist')[ids],
            'joint_pos':data.joint_pos[ids][:,self.leg_ids]-self.ref,
            'joint_vel':data.joint_vel[ids][:,self.leg_ids],
            'wheel_vel':data.joint_vel[ids][:,self.wheel_ids],
            'actions':env.action_manager.action[ids],
            'height_scan':sensor['height_scan'][ids],
            # Native mj_contact sensors report primary->secondary wrench. For
            # wheel(primary)/terrain(secondary), negative z is upward support
            # ON the wheel; convert to the force-on-robot convention explicitly.
            'wheel_contact':(-env.scene['unified_contact'].data.force[ids][:,self.contact_ids,2]>10.).float(),
            'wheel_obstacle_geom':sensor['wheel_obstacle_geom'][ids],
            'overhead_clearance':sensor['overhead_clearance'][ids]}
        noise={'base_ang_vel':.2,'projected_gravity':.05,'joint_pos':.01,'joint_vel':1.5,'wheel_vel':1.}
        scales={'base_ang_vel':.25,'joint_vel':.05,'wheel_vel':.05}
        training=bool(getattr(env.cfg,'unified_training',False))
        for name,_ in FIELDS:
            start,end=SLICES[name]
            clean=values[name]
            observed=clean
            if training and name in noise:
                observed=clean+(torch.rand_like(clean)*2-1)*noise[name]
            scale=scales.get(name,1.)
            self.actor[ids,start:end]=observed*scale
            self.critic[ids,start:end]=clean*scale
        self.critic[ids,346:]=data.root_link_lin_vel_b[ids]*2
        if not torch.isfinite(self.actor[ids]).all() or not torch.isfinite(self.critic[ids]).all():
            raise ValueError('Nonfinite unified observation; policy must not advance')
        self.last[ids]=env.common_step_counter


class UnifiedObservationTerm:
    def __init__(self,cfg,env):
        self.env=env
        if not hasattr(env,'_unified_observation_state'):
            env._unified_observation_state=ObservationState(env)
        self.state=env._unified_observation_state
    def __call__(self,env,field,critic=False):
        self.state.compute()
        tensor=self.state.critic if critic else self.state.actor
        a,b=(346,349) if field=='base_lin_vel' else SLICES[field]
        return tensor[:,a:b]
    def reset(self,env_ids=None): self.state.reset(env_ids)


def apply_unified_obs(cfg):
    if not hasattr(cfg,'unified_training'):
        cfg.unified_training=bool(cfg.observations['actor'].enable_corruption)
    names={s.name:s for s in cfg.scene.sensors if s.name not in ('unified_perception','unified_contact','height_scanner')}
    names['unified_perception']=UnifiedPerceptionCfg(training=bool(getattr(cfg,'unified_training',False)))
    names['unified_contact']=ContactSensorCfg(name='unified_contact',
        primary=ContactMatch(mode='body',pattern=tuple(f'{l}_wheel_Link' for l in LEGS),entity='robot'),
        secondary=ContactMatch(mode='body',pattern='terrain'),fields=('found','force'),reduce='netforce')
    cfg.scene.sensors=tuple(names.values())
    groups={}
    for group in ('actor','critic'):
        terms={name:ObservationTermCfg(func=UnifiedObservationTerm,params={'field':name,'critic':group=='critic'}) for name,_ in FIELDS}
        if group=='critic': terms['base_lin_vel']=ObservationTermCfg(func=UnifiedObservationTerm,params={'field':'base_lin_vel','critic':True})
        # Noise is applied once in the snapshot, not by each term/read.
        groups[group]=ObservationGroupCfg(terms=terms,concatenate_terms=True,enable_corruption=False)
    cfg.observations=groups
    cfg.unified_obs_spec=get_obs_spec()
    return cfg


def validate_observation_contract(env):
    if abs(env.step_dt-.02)>1e-9: raise ValueError('U-346-v1 requires 50Hz')
    obs=env.get_observations()
    expected=[n for n,_ in FIELDS]
    if env.observation_manager.active_terms['actor']!=expected: raise ValueError('Actor field order')
    if env.observation_manager.active_terms['critic']!=expected+['base_lin_vel']: raise ValueError('Critic field order')
    if obs['actor'].shape!=(env.num_envs,346) or obs['critic'].shape!=(env.num_envs,349): raise ValueError('Observation shape')
    for value in obs.values():
        if value.dtype!=torch.float32 or not torch.isfinite(value).all(): raise ValueError('Observation dtype/finite')
    if env.action_manager.total_action_dim!=16: raise ValueError('Action dimension')
    for group in ('actor','critic'):
        expected_fields=expected+(['base_lin_vel'] if group=='critic' else [])
        configs=env.observation_manager._group_obs_term_cfgs[group]
        for name,term in zip(expected_fields,configs,strict=True):
            if not isinstance(term.func,UnifiedObservationTerm) or term.params!={'field':name,'critic':group=='critic'}:
                raise ValueError(f'Observation implementation mismatch: {group}/{name}')
            if term.scale is not None or term.clip is not None or term.noise is not None or term.history_length or term.delay_max_lag:
                raise ValueError('Per-task transformations of shared observations are forbidden')
    if getattr(env.cfg,'unified_obs_spec',{}).get('hash')!=get_obs_spec()['hash']: raise ValueError('Observation contract changed')
    from .actions import UnifiedAction
    from .spec import get_action_spec
    if list(env.action_manager._terms)!=['unified'] or not isinstance(env.action_manager._terms['unified'],UnifiedAction):
        raise ValueError('Requires canonical A-16-v1 action processor')
    if getattr(env.cfg,'unified_action_spec',{}).get('hash')!=get_action_spec()['hash']: raise ValueError('Action contract changed')
    from .actions import validate_action_contract
    validate_action_contract(env)
    return {'actor_dim':346,'critic_dim':349,'action_dim':16,'control_hz':50,
            'obs_contract_hash':get_obs_spec()['hash']}
