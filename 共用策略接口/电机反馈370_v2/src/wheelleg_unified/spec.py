"""Versioned, dependency-free policy and robot contracts."""
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
LEGS = ('FR', 'FL', 'RL', 'RR')
JOINTS = tuple(f'{leg}_{part}_joint' for leg in LEGS for part in ('hip', 'thigh', 'calf'))
WHEELS = tuple(f'{leg}_wheel_joint' for leg in LEGS)
ZERO = json.loads((ROOT/'assets/16dof/training_zero.json').read_text(encoding='utf-8'))
REFERENCE = tuple(ZERO['joint_reference_rad'][n] for n in JOINTS)
XML = ROOT/'assets/unified_mxz/16DOF-URDF/mujoco/16DOF-URDF-training.xml'
_joints = {j.attrib['name']: j for j in ET.parse(XML).iter('joint')}
BOUNDS = tuple(tuple(map(float, _joints[n].attrib['range'].split())) for n in JOINTS)
SCALES = (.125, .25, .25)*4
# 2026-12-13 维度精简：wheel_contact(4) / wheel_obstacle_geom(12) /
# overhead_clearance(4) 已从观测删除——真机上拿不到或可推算（详见
# docs/维度精简说明-370到346-1213.md）。奖励函数仍直接读 env 传感器，不受影响。
FIELDS = [('base_ang_vel',3), ('projected_gravity',3), ('command',3),
          ('joint_pos',12), ('joint_vel',12), ('wheel_vel',4), ('actions',16),
          ('height_scan',273)]
SLICES = {}
_cursor = 0
for _name, _width in FIELDS:
    SLICES[_name] = (_cursor, _cursor+_width)
    _cursor += _width
assert _cursor == 326


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                                     allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def asset_fingerprint():
    provenance=json.loads((ROOT/'assets/unified_mxz/SOURCE.json').read_text(encoding='utf-8'))
    return digest({record['path']:hashlib.sha256((ROOT/'assets/unified_mxz'/record['path']).read_bytes()).hexdigest()
                   for record in provenance['files']})


def get_robot_spec():
    return {'model':'MXZ-16DOF-7f97d153', 'zero':ZERO['version'], 'limits':ZERO['limits_version'],
            'mass_kg':25.1, 'joint_order':list(JOINTS+WHEELS), 'reference_rad':list(REFERENCE),
            'joint_bounds_rad':[list(b) for b in BOUNDS], 'wheel_radius_m':.0839,
            'torque_nm':{'hip_thigh':40., 'calf':60., 'wheel':15.},
            'pd':{'hip_thigh':[80.,3.5], 'calf':[150.,3.5], 'wheel_velocity_gain':1.},
            'assembly':'source actuators/floor removed; base collision halfwidth .125m; thigh outward .035m',
            'assembly_source_sha256':digest({name:hashlib.sha256((ROOT/'src/wheelleg_unified/mxz'/name).read_bytes()).hexdigest()
                                             for name in ('robot_cfg.py','naming.py')}),
            'initial_base_height_m':.3362,'assets_sha256':asset_fingerprint()}


def get_obs_spec():
    spec = {'OBS_SPEC_ID':'U-326-v1', 'implementation':'wheelleg-unified-1',
            'actor_dim':326, 'critic_dim':329, 'control_hz':50,
            'fields':[{'name':n,'slice':list(SLICES[n]),'dim':d} for n,d in FIELDS],
            'critic_extra':{'name':'base_lin_vel','slice':[326,329],'scale':2.,'frame':'body'},
            'joint_order':list(JOINTS), 'wheel_order':list(WHEELS),
            'proprio':{'omega_scale':.25, 'gravity':'body-frame unit gravity',
                'command_units':['m/s','m/s','rad/s'], 'joint_pos':'model angle minus reference, rad',
                'joint_velocity_scale':.05, 'wheel_velocity_scale':.05,
                'actions':'previous submitted raw 16D policy action before per-term clipping, delay and filter',
                'reference_rad':list(REFERENCE),
                'actor_raw_noise_uniform':{'base_ang_vel':.2,'projected_gravity':.05,'joint_pos':.01,'joint_vel':1.5,'wheel_vel':1.},
                'critic_proprio_noise':False},
            'height':{'rows':13,'cols':21,'resolution_m':.08,'x_min':-.8,'y_min':-.5,
                'flatten':'row(y) then col(x); x contiguous', 'yaw_aligned':True,
                'units':'base_z - hit_z, m', 'clip':[-1.,1.], 'miss':1.,'max_ray_m':5.,
                'period_s':.1,'train_uniform_noise_m':.03,'noise_shared_actor_critic':True},
            'contact':{'frame':'world, force ON wheel; negate native primary-to-secondary sensor wrench', 'positive_up_force_threshold_n':10.,'comparison':'>','hz':50},
            'obstacle':{'source':'unclipped noisy height and valid mask at acquisition time',
                'search_dx_m':[0.,.8], 'search_abs_dy_m':.12,'min_jump_m':.08,
                'adjacency':'x-adjacent cells; location at their midpoint',
                'dh':'left height-minus-ground minus right height-minus-ground; positive rise in ground',
                'tie_break':'minimum dx, then abs(dy), then row-major index',
                'normalizers_m':[.8,.5,.5],'clip':[[0.,1.],[-1.,1.],[-1.,1.]],'miss':[1.,0.,0.]},
            'overhead':{'origin':'wheel center + world z * (radius + .02m)', 'direction':'world +z',
                'max_m':1.,'miss':1.,'period_s':.1,'exclude':'all robot visual/collision geoms; include terrain group0'},
            'external':{'max_age_s':.3,'invalid_frame':'raise before policy step; status side channel'},
            'compatibility':'No unverified legacy330 equivalence claim; fixed layout alone does not identify semantics.'}
    return {**deepcopy(spec), 'hash':digest(spec)}


def get_action_spec():
    spec = {'ACTION_SPEC_ID':'A-16-v1','action_dim':16,'order':list(JOINTS+WHEELS),
            'control_hz':50,'physics_dt':.005,'decimation':4,'reference_rad':list(REFERENCE),
            'leg_scale_rad':list(SCALES),'leg_bounds_rad':[list(b) for b in BOUNDS],
            'wheel_scale_rad_s':10.,'wheel_bounds_rad_s':[-20.,20.],
            'pipeline':['finite check','raw physical-equivalent clip','delay','two-tap FIR','scale+reference','target clip','servo'],
            'filter':{'type':'two-tap FIR on delayed raw action; previous delayed raw (not previous filtered)',
                      'alpha':'1-exp(-2*pi*cutoff/50)','leg_cutoff_hz':5.,'wheel_cutoff_hz':15.},
            'delay':{'train_steps':[0,2],'sample':'per env, separate leg/wheel groups, on reset','eval_steps':0},
            'reset':'raw/history/filter zero; physical target reference and zero wheel speed',
            'robot_hash':digest(get_robot_spec())}
    return {**deepcopy(spec), 'hash':digest(spec)}


def checkpoint_metadata():
    return {'OBS_SPEC_ID':'U-326-v1','ACTION_SPEC_ID':'A-16-v1','actor_dim':326,'critic_dim':329,
            'action_dim':16,'obs_contract_hash':get_obs_spec()['hash'],
            'action_contract_hash':get_action_spec()['hash'],'robot_config_hash':digest(get_robot_spec())}
