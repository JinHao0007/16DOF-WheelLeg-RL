"""MXZ hybrid controller adapted by joint name to the revised 16DOG asset."""
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, mdp
from mjlab.managers import ObservationTermCfg, RewardTermCfg
from mjlab.tasks.velocity.mdp.rewards import feet_air_time

ROOT = Path(__file__).resolve().parent
TRANSFER = ROOT.parent / 'transfer_flat'
sys.path.insert(0, str(TRANSFER))

from model import REF, SCALES, STAND_KEY, environment_cfg, load_xml, make_transfer_xml
from flat.robot_cfg import CONTROL_JOINTS, LEG_JOINTS, WHEEL_JOINTS
from flat.task import FlatCommand, FlatCommandCfg, PhysicalStop, outward_limit_cost

SOURCE = ROOT.parents[2] / '16DOF-WheelLeg-RL' / '.cache/mxz_7f97d153/source/站立行走转弯/mxz'
CHECKPOINT = SOURCE / 'checkpoints/model_1795.pt'
SHA256 = 'e4bdaa2653842d700a9b03594ba30fd7e01736254071cf19d4339fb7d2f2c9c5'
DT = .02
RAMP_STEPS = 15
ALPHA = 1. - np.exp(-2. * np.pi * 5. / 50.)


def make_model():
    fallback_xml, metadata = make_transfer_xml()
    tree = ET.fromstring(fallback_xml)
    tree.set('model', '16DOG-mxz-walk-turn')
    for actuator in tree.findall('actuator/position'):
        actuator.set('kp', '150' if '_calf_' in actuator.get('joint') else '80')
        actuator.set('kv', '3.5')
    for actuator in tree.findall('actuator/velocity'):
        actuator.set('kv', '1')
    ET.indent(tree)
    return ET.tostring(tree, encoding='unicode') + '\n', metadata


def native_preflight(xml):
    model = load_xml(xml).compile()
    data = mj.MjData(model)
    key = model.key(STAND_KEY).id
    motors = [model.actuator(n + '_ctrl').id for n in CONTROL_JOINTS]
    legs = [model.joint(n) for n in LEG_JOINTS]
    q_indices = [int(j.qposadr[0]) for j in legs]
    bounds = np.array([j.range for j in legs])
    wheel_ids = [model.geom(n.replace('_joint', '_Link_collision')).id for n in WHEEL_JOINTS]
    floor = model.geom('floor').id
    base = model.body('base').id
    def reset():
        mj.mj_resetDataKeyframe(model, data, key)
        mj.mj_forward(model, data)

    def step():
        mj.mj_step(model, data)
        q = data.qpos[q_indices]
        over = max(0., float(np.maximum(bounds[:, 0]-q, q-bounds[:, 1]).max()))
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or over > .01:
            raise PhysicalStop('native preflight physics', {'penetration_rad':torch.tensor([over]),
                'qpos':torch.from_numpy(data.qpos.copy()), 'qvel':torch.from_numpy(data.qvel.copy()),
                'ctrl':torch.from_numpy(data.ctrl.copy()), 'time_s':data.time})
        return over

    reset()
    radii, signs = [], []
    for joint_name, geom_id in zip(WHEEL_JOINTS, wheel_ids, strict=True):
        mesh_id = model.geom_dataid[geom_id]
        start = model.mesh_vertadr[mesh_id]
        vertices = model.mesh_vert[start:start+model.mesh_vertnum[mesh_id]]
        body = model.joint(joint_name).bodyid[0]
        z = vertices @ data.geom_xmat[geom_id].reshape(3,3)[2] + data.geom_xpos[geom_id,2]
        radii.append(float(data.xpos[body,2] - z.min()))
        signs.append(float(np.sign(data.xaxis[model.joint(joint_name).id,1])))
    assert min(radii) > .06 and max(radii) < .11 and all(abs(x) == 1. for x in signs)
    supports, body_contacts, heights, max_over = set(), set(), [], 0.
    for frame in range(2000):
        max_over = max(max_over, step())
        for contact in data.contact:
            if floor not in (contact.geom1, contact.geom2):
                continue
            other = contact.geom2 if contact.geom1 == floor else contact.geom1
            if other not in wheel_ids:
                body_contacts.add(model.geom(other).name)
            elif frame >= 1750:
                supports.add(other)
        if frame >= 1750:
            heights.append(data.qpos[2])
    assert len(supports) == 4 and not body_contacts and max_over == 0
    height = float(np.mean(heights))

    trials = []
    for speed in (.4, .8, -.4):
        def test(gain):
            reset()
            samples, max_over = [], 0.
            data.ctrl[motors[12:]] = speed * gain * np.array(signs) / radii
            for frame in range(1750):
                max_over = max(step(), max_over)
                if frame >= 750:
                    v = np.zeros(6)
                    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_XBODY, base, v, 1)
                    samples.append(v[[3,4,2]])
            values = np.stack(samples)
            return {'speed':speed, 'gain':float(gain), 'velocity':values.mean(0).tolist(),
                'mae':abs(values-[speed,0,0]).mean(0).tolist(), 'max_over_rad':max_over,
                'ok':bool(max_over == 0 and data.qpos[2] > .15 and data.xmat[base,8] > .707)}
        measured = [test(gain) for gain in (.95,1.10,1.25,1.40,1.55,1.70)]
        best = min(measured, key=lambda row:(not row['ok'], row['mae'][0]))
        assert best['ok'] and best['mae'][0] <= .1, measured
        trials.append({'selected':best, 'trials':measured})
    return {'stand_seconds':4., 'stand_contacts': sorted(model.geom(i).name for i in supports),
        'stand_height_m':height,'wheel_radii_m':radii,'wheel_forward_sign':signs,'feedforward':trials}


class TrainingCommand(FlatCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stage = 1

    def _resample_command(self, ids):
        side = torch.where(ids % 2 == 0, 1., -1.)
        magnitude = torch.empty(len(ids), device=self.device).uniform_(.4,.8)
        pure = ids % 8 < 2
        phase = self.command_counter[ids] % 3
        turning = pure | (phase == 1)
        speed = torch.zeros_like(magnitude)
        if self.stage == 2:
            speed = torch.where((phase == 2) & (ids % 8 >= 4), torch.where(ids % 8 < 6, .4,-.4), 0.)
        self.targets[ids,0] = torch.where(turning, 0., speed)
        self.targets[ids,2] = turning * side * magnitude
        self.time_left[ids] = torch.where(turning, 5., torch.where(phase == 0, 2., 3.))


@dataclass(kw_only=True)
class TrainingCommandCfg(FlatCommandCfg):
    def build(self, env):
        return TrainingCommand(self, env)


class HybridEnv(ManagerBasedRlEnv):
    def __init__(self, cfg, device, calibration, *, training=False, target_margin=.07):
        super().__init__(cfg, device=device)
        self.training = training
        self.target_margin = target_margin
        self.indices = torch.arange(self.num_envs, device=device)
        self.radii = self.tensor(calibration['wheel_radii_m'])
        self.signs = self.tensor(calibration['wheel_forward_sign'])
        self.feedforward = self.tensor([r['selected']['gain'] for r in calibration['feedforward']])
        self.leg_scale = self.tensor(SCALES[:12].tolist())
        self.ref = self.tensor(REF.tolist())
        self.applied = torch.zeros((self.num_envs,16), device=device)
        self.policy_history = torch.zeros_like(self.applied)
        self.exit_legs = torch.zeros_like(self.applied[:,:12])
        self.delay_line = torch.zeros((3,self.num_envs,12), device=device)
        self.previous_delayed = torch.zeros_like(self.applied[:,:12])
        self.delay = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.was_turning = torch.zeros_like(self.delay,dtype=torch.bool)
        self.ramp = torch.full_like(self.delay, RAMP_STEPS)
        self.requested_targets = self.ref.expand_as(self.applied).clone()
        self.shift_counts = torch.zeros(2, dtype=torch.long, device=device)

    def tensor(self, x):
        return torch.tensor(x, device=self.device, dtype=torch.float32)

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if not hasattr(self, 'delay_line'):
            return
        ids = slice(None) if env_ids is None else env_ids
        self.applied[ids] = 0.
        self.policy_history[ids] = 0.
        self.exit_legs[ids] = 0.
        self.delay_line[:,ids] = 0.
        self.previous_delayed[ids] = 0.
        self.was_turning[ids] = False
        self.ramp[ids] = RAMP_STEPS
        if self.training:
            self.delay[ids] = torch.randint(0,3,self.delay[ids].shape,device=self.device)

    def ready_to_turn(self):
        turn = self.command_manager.get_command('twist')[:, 2].abs() >= .1
        return turn & (self.applied[:,12:].abs().amax(1) <= 1e-6)

    def step(self, action):
        command = self.command_manager.get_command('twist')
        turn = command[:,2].abs() >= .1
        left_turn = self.was_turning & ~turn
        self.shift_counts += torch.stack(((~self.was_turning & turn).sum(), left_turn.sum()))
        self.exit_legs.copy_(torch.where(left_turn[:,None], self.applied[:,:12],self.exit_legs))
        self.ramp.copy_(torch.where(left_turn, 1, (self.ramp+1).clamp_max(RAMP_STEPS)))
        phase = self.ramp.float() / RAMP_STEPS
        desired = torch.where(command[:,0]<0, self.feedforward[2], torch.lerp(self.feedforward[0],self.feedforward[1],
                              ((command[:,0]-.4)/.4).clamp(0,1)))
        target_wheel = command[:,0,None]*desired[:,None]*self.signs / self.radii
        target_wheel = torch.where(turn[:,None],0.,target_wheel*phase[:,None]).clamp(-30,30)
        previous = self.applied[:,12:]*SCALES[12]
        wheel = previous + (target_wheel-previous).clamp(-2.,2.)
        turning = turn & (wheel.abs().amax(1) <= 1e-6)
        # During the wheel-braking step, fill history with a stationary leg request.
        raw = torch.where(turning[:,None],action[:,:12],0.)
        self.delay_line[0].copy_(self.delay_line[1])
        self.delay_line[1].copy_(self.delay_line[2])
        self.delay_line[2].copy_(raw)
        delayed = self.delay_line[2-self.delay,self.indices]
        filtered = ALPHA*delayed + (1-ALPHA)*self.previous_delayed
        self.previous_delayed.copy_(delayed)
        legs = torch.where(turning[:,None],filtered,torch.where(turn[:,None],0.,self.exit_legs*(1-phase[:,None])))
        requested = self.ref[:12]+legs*self.leg_scale
        bounds = self.physics_audit.bounds
        position = requested.clamp(bounds[...,0]+self.target_margin,bounds[...,1]-self.target_margin)
        sent = torch.cat(((position-self.ref[:12])/self.leg_scale,wheel/SCALES[12]),1)
        self.requested_targets.copy_(torch.cat((requested,wheel),1))
        # Match the source observation: the previous hybrid request before leg filtering.
        self.policy_history[:,:12].copy_(raw)
        self.policy_history[:,12:].copy_(wheel/10.)
        self.applied.copy_(sent)
        self.was_turning.copy_(turn)
        return super().step(sent)


def wheel_contact(env):
    sensor = env.scene['wheel_ground'].data
    if not hasattr(env, 'contact_reorder'):
        model = env.sim.mj_model
        geoms = [model.geom('robot/' + n.replace('_joint','_Link_collision')).id for n in WHEEL_JOINTS]
        env.contact_reorder = [sorted(geoms).index(i) for i in geoms]
    return sensor.found.reshape(env.num_envs,4).gt(0).float()[:,env.contact_reorder]


def previous_hybrid_action(env):
    return env.policy_history if hasattr(env,'policy_history') else env.action_manager.action


def heading_tracking(env, axis, std):
    robot = env.scene['robot'].data
    actual = robot.root_link_lin_vel_b[:,axis] if axis<2 else robot.root_link_ang_vel_b[:,2]
    command = env.command_manager.get_command('twist')[:,axis]
    return torch.exp(-((actual-command)/std).square())


def height_cost(env, target):
    return (env.scene['robot'].data.root_link_pos_w[:,2]-target).square()


def lateral_cost(env):
    return env.scene['robot'].data.root_link_lin_vel_b[:,1].square()


def posture_cost(env):
    audit = env.physics_audit
    data = audit.robot.data
    return (data.joint_pos[:,audit.leg_ids]-data.default_joint_pos[:,audit.leg_ids]).square().sum(1)


def setup(xml, output, n, seed, calibration, *, training=False, hybrid=True):
    cfg = environment_cfg(n,seed,output,xml=xml,wheel_contact=True)
    if not hybrid:
        return ManagerBasedRlEnv(cfg,device='cuda:0')
    for group in ('actor','critic'):
        cfg.observations[group].terms['last_action'] = ObservationTermCfg(func=previous_hybrid_action)
    cfg.observations['critic'].terms['wheel_contact'] = ObservationTermCfg(func=wheel_contact)
    cfg.scene.sensors = tuple(replace(s,track_air_time=True) if s.name=='wheel_ground' else s for s in cfg.scene.sensors)
    if training:
        cfg.commands['twist'] = TrainingCommandCfg(resampling_time_range=(2.,5.))
        cfg.rewards.update(track_vx=RewardTermCfg(func=heading_tracking,weight=.6,params={'axis':0,'std':.25}),
            track_vy=RewardTermCfg(func=heading_tracking,weight=1.5,params={'axis':1,'std':.25}),
            track_yaw=RewardTermCfg(func=heading_tracking,weight=3.,params={'axis':2,'std':.25}),
            height=RewardTermCfg(func=height_cost,weight=-40.,params={'target':calibration['stand_height_m']}),
            lateral=RewardTermCfg(func=lateral_cost,weight=-4.),
            wheel_contact=RewardTermCfg(func=lambda env: wheel_contact(env).mean(1),weight=.5),
            air_time=RewardTermCfg(func=feet_air_time,weight=1.,params={'sensor_name':'wheel_ground','threshold_min':.1,
                'threshold_max':.5,'command_name':'twist','command_threshold':.1}),
            posture=RewardTermCfg(func=posture_cost,weight=-5.),
            joint_acc=RewardTermCfg(func=mdp.joint_acc_l2,weight=-5e-7),
            outward_limit=RewardTermCfg(func=outward_limit_cost,weight=-4.))
    return HybridEnv(cfg,'cuda:0',calibration,training=training)
