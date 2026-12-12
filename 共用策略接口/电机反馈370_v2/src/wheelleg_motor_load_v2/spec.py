"""Independent 60/19 Nm robot, action and load-observation contracts."""
from copy import deepcopy
from dataclasses import asdict
from wheelleg_unified.spec import (
    ROOT, JOINTS, WHEELS, FIELDS, SLICES, digest,
    get_obs_spec as legacy_obs_spec, get_action_spec as legacy_action_spec,
    get_robot_spec as legacy_robot_spec,
)
from .core import BlockageConfig, TORQUE_LIMITS

# 2026-12-13 维度精简（370 -> 346）：删除 wheel_blockage —— 它是
# wheel_vel + motor_torque + command 的衍生量（信息冗余），且判据是启发式、
# 官方承认会误报。保留 motor_torque（电机原生测量值，删了反而更差）。
EXTRA_FIELDS = (('motor_torque',16), ('wheel_speed_target',4))
LOAD_SLICES = {**SLICES, 'motor_torque':(326,342), 'wheel_speed_target':(342,346),
               'base_lin_vel':(346,349)}


def get_robot_spec():
    source = deepcopy(legacy_robot_spec())
    value = {**source, 'model':'MXZ-60-19-v1',
             'source_model':source['model'], 'torque_limits_nm':list(TORQUE_LIMITS),
             'torque_nm':{'hip_thigh':60., 'calf':60., 'wheel':19.},
             'torque_basis':'user-confirmed maximum joint-side output torque; continuous rating not established',
             'profile_implementation':'wheelleg_motor_load_v2.actions-v1'}
    return {**value, 'hash':digest(value)}


def get_action_spec():
    value = deepcopy(legacy_action_spec()); value.pop('hash')
    value.update(ACTION_SPEC_ID='A-16-v2', robot_hash=get_robot_spec()['hash'],
                 torque_limits_nm=list(TORQUE_LIMITS))
    return {**value, 'hash':digest(value)}


def get_obs_spec(config=None):
    config = config or BlockageConfig()
    value = {
        'OBS_SPEC_ID':'U-346-Load-v3', 'actor_dim':346, 'critic_dim':349,
        'action_dim':16, 'control_hz':50, 'legacy_prefix':legacy_obs_spec(),
        'fields':[{'name':name,'slice':list(LOAD_SLICES[name]),'dim':width}
                  for name,width in (*FIELDS,*EXTRA_FIELDS)],
        'critic_extra':{'name':'base_lin_vel','slice':[346,349],'scale':2.,'frame':'body'},
        'motor_torque':{'order':list(JOINTS+WHEELS),'units':'joint-side signed Nm',
            'normalizers_nm':list(TORQUE_LIMITS),'clip':[-1.,1.],
            'filter':'recursive low-pass 8Hz at 50Hz; alpha=1-exp(-2*pi*fc/50)',
            'source':'qfrc_actuator, motor output, NOT independently measured contact force',
            'noise':'none added in v2; hardware fidelity unvalidated'},
        'wheel_speed_target':{'order':list(WHEELS),'units':'rad/s','normalizer':20.,
            'source':'previous applied control interval, after delay/FIR/clip'},
        'wheel_blockage':{'order':list(WHEELS),'encoding':'0/1 suspected sustained obstruction',
            'config':asdict(config),'threshold_provenance':'engineering defaults, not hardware-calibrated',
            'sources':['filtered signed torque','applied wheel target','wheel speed','motion command'],
            'limitations':['slope/braking may trigger','spinning contact may not trigger',
                           'rear wheels may stall when the front is blocked',
                           'ideal velocity-servo torque largely follows speed error']},
        'timing':'one snapshot per control step; repeated reads stable; per-environment reset isolation',
        'reset':'additional 24 values zero until first post-reset control interval',
        'external':'50Hz acquisition; duplicate timestamps cached; gap resets evidence; age>0.10s raises',
        'policy':'detector never overrides actions; terrain/contact truth excluded from added actor fields',
        'compatibility':'strict v2 metadata and network-shape checks; no automatic legacy migration',
    }
    return {**value,'hash':digest(value)}


get_motor_load_obs_spec = get_obs_spec


def checkpoint_metadata(config=None):
    return {'OBS_SPEC_ID':'U-346-Load-v3','ACTION_SPEC_ID':'A-16-v2',
            'ROBOT_SPEC_ID':'MXZ-60-19-v1','actor_dim':346,'critic_dim':349,'action_dim':16,
            'obs_contract_hash':get_obs_spec(config)['hash'],
            'action_contract_hash':get_action_spec()['hash'],
            'robot_config_hash':get_robot_spec()['hash']}
