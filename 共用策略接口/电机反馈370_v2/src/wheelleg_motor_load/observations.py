"""mjlab370/373 adapter reuses exactly the canonical346 snapshot."""
import torch
from mjlab.managers.observation_manager import ObservationGroupCfg,ObservationTermCfg
from wheelleg_unified.observations import ObservationState,apply_unified_obs
from wheelleg_unified.spec import FIELDS,JOINTS,WHEELS
from wheelleg_unified.actions import validate_action_contract
from .core import MotorLoadEncoder,BlockageConfig
from .spec import EXTRA_FIELDS,LOAD_SLICES,get_motor_load_obs_spec

class MotorLoadObservationState:
    def __init__(self,env):
        self.env=env;self.asset=env.scene['robot']
        if not hasattr(env,'_unified_observation_state'):env._unified_observation_state=ObservationState(env)
        self.base=env._unified_observation_state
        self.encoder=MotorLoadEncoder(env.num_envs,env.device,env.cfg.motor_load_config)
        self.ids=self.asset.find_joints(JOINTS+WHEELS,preserve_order=True)[0]
        self.wheels=self.asset.find_joints(WHEELS,preserve_order=True)[0]
        self.actor=torch.zeros(env.num_envs,370,device=env.device)
        self.critic=torch.zeros(env.num_envs,373,device=env.device)
        self.last=torch.full((env.num_envs,),-1,device=env.device,dtype=torch.long)

    def reset(self,env_ids=None):
        ids=slice(None) if env_ids is None else env_ids
        self.base.reset(env_ids);self.encoder.reset(env_ids)
        self.actor[ids]=0;self.critic[ids]=0;self.last[ids]=-1

    def compute(self):
        env=self.env;step=int(env.common_step_counter);due=self.last!=step
        if not due.any():return
        self.base.compute()
        processor=env.action_manager._terms['unified'].processor
        extra=self.encoder.update(self.asset.data.qfrc_actuator[:,self.ids],processor.target[:,12:],
            self.asset.data.joint_vel[:,self.wheels],env.command_manager.get_command('twist'),step)
        #Never observe pre-reset motor load as a fresh post-reset measurement.
        fresh=env.episode_length_buf==0
        extra[fresh]=0.;self.encoder.reset(fresh.nonzero(as_tuple=False).flatten())
        self.actor[due,:346]=self.base.actor[due];self.actor[due,346:]=extra[due]
        self.critic[due,:346]=self.base.critic[due,:346];self.critic[due,346:370]=extra[due]
        self.critic[due,370:373]=self.base.critic[due,346:349]
        if not torch.isfinite(self.actor[due]).all() or not torch.isfinite(self.critic[due]).all():
            raise ValueError('Nonfinite motor-load observation')
        self.last[due]=step

class MotorLoadTerm:
    def __init__(self,cfg,env):
        if not hasattr(env,'_motor_load_observation_state'):env._motor_load_observation_state=MotorLoadObservationState(env)
        self.state=env._motor_load_observation_state
    def __call__(self,env,field,critic=False):
        self.state.compute();value=self.state.critic if critic else self.state.actor
        start,end=LOAD_SLICES[field];return value[:,start:end]
    def reset(self,env_ids=None):self.state.reset(env_ids)

def apply_motor_load_obs(cfg,config=None):
    apply_unified_obs(cfg)
    cfg.motor_load_config=config or BlockageConfig()
    cfg.motor_load_obs_spec=get_motor_load_obs_spec(cfg.motor_load_config)
    groups={}
    for name in ('actor','critic'):
        fields=[field for field,_ in (*FIELDS,*EXTRA_FIELDS)]
        if name=='critic':fields+=['base_lin_vel']
        terms={field:ObservationTermCfg(func=MotorLoadTerm,params={'field':field,'critic':name=='critic'}) for field in fields}
        groups[name]=ObservationGroupCfg(terms=terms,concatenate_terms=True,enable_corruption=False)
    cfg.observations=groups
    return cfg

def validate_motor_load_contract(env):
    if abs(env.step_dt-.02)>1e-9:raise ValueError('U-370-Load-v1 requires50Hz')
    spec=get_motor_load_obs_spec(env.cfg.motor_load_config)
    if env.cfg.motor_load_obs_spec['hash']!=spec['hash']:raise ValueError('Load contract hash')
    obs=env.get_observations();state=env._motor_load_observation_state
    for name,width in (('actor',370),('critic',373)):
        fields=[field for field,_ in (*FIELDS,*EXTRA_FIELDS)]+(['base_lin_vel'] if name=='critic' else [])
        if env.observation_manager.active_terms[name]!=fields:raise ValueError('Motor-load field order')
        if obs[name].shape!=(env.num_envs,width) or not torch.isfinite(obs[name]).all():raise ValueError('Motor-load shape/finite')
        configs=env.observation_manager._group_obs_term_cfgs[name]
        for field,term in zip(fields,configs,strict=True):
            if not isinstance(term.func,MotorLoadTerm) or term.params!={'field':field,'critic':name=='critic'}:
                raise ValueError('Motor-load implementation mismatch')
            if term.scale is not None or term.clip is not None or term.noise is not None or term.history_length or term.delay_max_lag:
                raise ValueError('Per-task observation transformations forbidden')
    torch.testing.assert_close(obs['actor'][:,:346],state.base.actor,atol=0,rtol=0)
    torch.testing.assert_close(obs['critic'][:,:346],state.base.critic[:,:346],atol=0,rtol=0)
    torch.testing.assert_close(obs['critic'][:,370:],state.base.critic[:,346:],atol=0,rtol=0)
    validate_action_contract(env)
    return {'OBS_SPEC_ID':spec['OBS_SPEC_ID'],'actor_dim':370,'critic_dim':373,'action_dim':16,'obs_contract_hash':spec['hash']}
