"""U-370-Load-v1 appends24 measurements without changing the old prefix."""
from dataclasses import asdict
from wheelleg_unified.spec import (get_obs_spec,get_action_spec,checkpoint_metadata as legacy_metadata,
    JOINTS,WHEELS,FIELDS,SLICES,digest)
from .core import BlockageConfig,TORQUE_LIMITS

EXTRA_FIELDS=(('motor_torque',16),('wheel_speed_target',4),('wheel_blockage',4))
LOAD_SLICES={**SLICES,'motor_torque':(346,362),'wheel_speed_target':(362,366),
             'wheel_blockage':(366,370),'base_lin_vel':(370,373)}

def get_motor_load_obs_spec(config=None):
    cfg=config or BlockageConfig()
    value={'OBS_SPEC_ID':'U-370-Load-v1','actor_dim':370,'critic_dim':373,'action_dim':16,
        'control_hz':50,'legacy_prefix':get_obs_spec(),
        'fields':[{'name':name,'slice':list(LOAD_SLICES[name]),'dim':width} for name,width in (*FIELDS,*EXTRA_FIELDS)],
        'critic_extra':{'name':'base_lin_vel','slice':[370,373],'scale':2.,'frame':'body'},
        'torque':{'order':list(JOINTS+WHEELS),'input_units':'Nm at joint output, signed in canonical joint axis',
            'normalizers_nm':list(TORQUE_LIMITS),'clip':[-1.,1.],
            'sim_source':'qfrc_actuator: PD/velocity actuator output, NOT external/contact force',
            'filter':'recursive low-pass8Hz at50Hz','extra_noise':'none in interface v1; hardware fidelity not validated'},
        'wheel_target':{'order':list(WHEELS),'input_units':'rad/s','source':'applied target after action delay/FIR/clip',
            'normalizer_rad_s':20.,'previous_control_interval':True},
        'blockage':{'order':list(WHEELS),'encoding':'0/1 persistent suspected obstruction, NOT wall identity',
            'input_sources':['signed filtered drive torque','actual applied wheel target','wheel velocity','motion command'],
            'no_contact_or_terrain_truth':True,'config':asdict(cfg),
            'limitations':['high load on slope/brake may trigger','spinning contact may not trigger',
                'motor-torque ideal servo is mostly determined by target-speed error, not independent tactile measurement'],
            'threshold_provenance':'new engineering defaults; not calibrated team/hardware standard'},
        'timing':'one snapshot/control step; repeat read stable; per-environment reset clears only its history',
        'hardware_freshness':'50Hz acquisition, repeated acquisition timestamp does not advance detector; stale>0.10s raises',
        'policy':'learned lift only; detector never modifies motor actions',
        'compatibility':'new weights/metadata required; legacy346 and53 strictly rejected; no automatic migration'}
    return {**value,'hash':digest(value)}

def checkpoint_metadata(config=None):
    value=legacy_metadata()
    return {**value,'OBS_SPEC_ID':'U-370-Load-v1','actor_dim':370,'critic_dim':373,
        'obs_contract_hash':get_motor_load_obs_spec(config)['hash']}
