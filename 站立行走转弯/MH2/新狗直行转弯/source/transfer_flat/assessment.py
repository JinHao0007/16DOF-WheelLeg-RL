"""Evaluate both plants with identical commands, seeds, and acceptance criteria."""
from dataclasses import dataclass
from math import radians

import numpy as np
import torch
from tensordict import TensorDict

from flat.robot_cfg import CONTROL_JOINTS, WHEEL_JOINTS
from flat.task import OBSERVATION_WIDTHS, PhysicalStop, mirrored_leg_error
from flat.train import COMMANDS, ERROR_LIMITS, check_time, checked_action, write_json
from model import REF, SCALES

ZERO = (0., 0., 0.)
DT = .02
TURN_END = 250


@dataclass(frozen=True)
class Scenario:
    name: str
    first: tuple
    second: tuple | None = None
    recovery: bool = False
    timed_commands: tuple[tuple[int, tuple], ...] = ()

    def schedule(self):
        if self.timed_commands:
            return ((0, self.first), *self.timed_commands)
        if self.second is not None:
            return ((0, self.first), (TURN_END, self.second))
        return ((0, self.first),)


SCENARIOS = tuple(Scenario(name, cmd) for name, cmd in COMMANDS.items()) + (
    Scenario('forward_stop', COMMANDS['forward04'], ZERO),
    Scenario('left_forward', COMMANDS['left08'], COMMANDS['forward04'], True),
    Scenario('left_backward', COMMANDS['left08'], COMMANDS['backward04'], True),
    Scenario('right_forward', COMMANDS['right08'], COMMANDS['forward04'], True),
    Scenario('right_backward', COMMANDS['right08'], COMMANDS['backward04'], True),
)
SMALL = (Scenario('stand', ZERO), Scenario('small_forward', (.1, 0., 0.)),
         Scenario('small_backward', (-.1, 0., 0.)), Scenario('small_left', (0., 0., .2)),
         Scenario('small_right', (0., 0., -.2)))
FOUNDATION = ('stand', 'forward04', 'forward08', 'backward04', 'forward_stop')


def ids_for(env):
    model = env.sim.mj_model
    name_to_motor = [model.actuator(f'robot/{name}_ctrl').id for name in CONTROL_JOINTS]
    robot = env.scene['robot']
    joints, _ = robot.find_joints(CONTROL_JOINTS, preserve_order=True)
    return robot, joints, name_to_motor


def pinned_observation(env, commands):
    env.command_manager.get_term('twist').pin(commands)
    manager = env.observation_manager
    fresh = {name: manager.compute_group(name, update_history=False) for name in ('actor', 'critic')}
    return TensorDict(fresh, batch_size=[env.num_envs], device=env.device)


def verify_interface(env, height, *, critic_width=56):
    robot, joints, motors = ids_for(env)
    device = env.device
    ref = torch.as_tensor(REF, device=device, dtype=torch.float32)
    scale = torch.as_tensor(SCALES, device=device, dtype=torch.float32)
    env.reset()
    obs = pinned_observation(env, torch.zeros((env.num_envs, 3), device=device))
    assert obs['actor'].shape == (env.num_envs, 53) and obs['critic'].shape == (env.num_envs, critic_width)
    assert tuple(env.observation_manager.active_terms['actor']) == tuple(OBSERVATION_WIDTHS)
    torch.testing.assert_close(robot.data.joint_pos[:, joints], ref.expand(env.num_envs, -1))
    torch.testing.assert_close(robot.data.root_link_pos_w[:, 2], torch.full((env.num_envs,), height, device=device))
    torch.testing.assert_close(robot.data.joint_vel, torch.zeros_like(robot.data.joint_vel))
    probes = torch.cat((torch.zeros((1,16), device=device), torch.eye(16, device=device) * .1,
                        torch.eye(16, device=device) * -.1))
    for probe in probes:
        actions = probe.expand(env.num_envs, -1)
        env.action_manager.process_action(actions)
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        torch.testing.assert_close(env.sim.data.ctrl[:, motors], (ref + probe * scale).expand_as(actions))
    # Inject uniquely identifiable joint velocities and angles to check policy input order too.
    q = env.sim.data.qpos.clone()
    qd = env.sim.data.qvel.clone()
    model = env.sim.mj_model
    q_indices = [int(model.joint(f'robot/{n}').qposadr[0]) for n in CONTROL_JOINTS]
    qd_indices = [int(model.joint(f'robot/{n}').dofadr[0]) for n in CONTROL_JOINTS]
    pos_delta = torch.arange(1, 17, device=device, dtype=torch.float32) * .005
    velocities = torch.arange(1, 17, device=device, dtype=torch.float32) * .1
    env.sim.data.qpos[:, q_indices] = q[:, q_indices] + pos_delta
    env.sim.data.qvel[:, qd_indices] = velocities
    env.sim.forward()
    env.scene.update(0.)
    actor = env.observation_manager.compute_group('actor', update_history=False)
    torch.testing.assert_close(actor[:, 9:21], pos_delta[:12].expand(env.num_envs, -1), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actor[:, 21:37], (velocities * .05).expand(env.num_envs, -1))
    cmd = torch.tensor((.10, 0., .2), device=device).expand(env.num_envs, -1)
    torch.testing.assert_close(pinned_observation(env, cmd)['actor'][:, 6:9], cmd)
    env.reset()
    return {'dimensions': [53, critic_width, 16], 'observation_order_verified': True,
            'target_probes_verified': 33, 'policy_joint_order': CONTROL_JOINTS}


def summarize(scenarios, cases):
    values = {}
    for scene in scenarios:
        rows = cases[scene.name]
        segments = []
        for index in range(len(scene.schedule())):
            errors = [r['mae'][index] for r in rows if not r['fall'] and r['mae'][index] is not None]
            segments.append(np.mean(errors, axis=0).tolist() if errors else None)
        falls = sum(r['fall'] for r in rows)
        incomplete = sum(not r['complete'] for r in rows)
        over = max((r['penetration_rad'] for r in rows), default=0.)
        recovered = sum(r['recovery_s'] is not None for r in rows) if scene.recovery else None
        passed = (bool(rows) and falls == 0 and incomplete == 0 and over == 0. and
                  all(mae is not None and all(e <= t for e, t in zip(mae, ERROR_LIMITS, strict=True)) for mae in segments) and
                  (recovered is None or recovered >= 31))
        values[scene.name] = {'episodes': len(rows), 'falls': falls, 'incomplete': incomplete,
            'max_penetration_rad': over, 'mae': segments, 'recovered': recovered, 'passed': passed}
    return values


@torch.inference_mode()
def evaluate(env, runner, folder, tag, deadline, *, scenarios=SCENARIOS, seeds=(7521, 7522), trials=16,
             frames=500, record_targets=False, policy=None):
    runner.alg.eval_mode()
    device = env.device
    n = env.num_envs
    assert n == len(scenarios) * trials
    robot, joints, motors = ids_for(env)
    model = env.sim.mj_model
    schedules = [dict(s.schedule()) for s in scenarios]
    command_frames = sorted({frame for schedule in schedules for frame in schedule})
    assert command_frames[-1] < frames
    commands = {}
    current = [s.first for s in scenarios]
    for frame in command_frames:
        current = [schedule.get(frame, cmd) for schedule, cmd in zip(schedules, current, strict=True)]
        commands[frame] = torch.tensor(current, device=device).repeat_interleave(trials, 0)
    initial = commands[0]
    second = commands.get(TURN_END, initial)
    selected = torch.arange(0, n, trials, device=device)
    geom_ids = [model.geom('robot/' + name.replace('_joint', '_Link_collision')).id for name in WHEEL_JOINTS]
    origins = env.scene.env_origins[selected].cpu().numpy()
    ref = torch.as_tensor(REF, device=device, dtype=torch.float32)
    scale = torch.as_tensor(SCALES, device=device, dtype=torch.float32)
    cases = {s.name: [] for s in scenarios}
    stats = []
    audit = env.physics_audit
    for seed in seeds:
        env.reset(seed=seed)
        audit.clear()
        command = initial
        obs = pinned_observation(env, command)
        active = torch.ones(n, device=device, dtype=torch.bool)
        flags = torch.zeros(n, device=device, dtype=torch.bool)
        series = {key: [] for key in ('velocity', 'valid', 'mirror_rad', 'clip', 'angles', 'wheels')}
        targets = []
        poses = []
        tracks = []
        stop = None
        for frame in range(frames):
            if frame % 50 == 0:
                check_time(deadline)
            if frame and frame in commands:
                command = commands[frame]
                obs = pinned_observation(env, command)
            action = checked_action(runner.alg.actor(obs) if policy is None else policy(obs))
            action = torch.where(active[:,None], action, 0.)
            try:
                values, _, terminated, _, _ = env.step(action)
            except PhysicalStop as error:
                stop = error
                stop.evidence.update({'tag': tag, 'seed': seed, 'control_frame': frame,
                                      'scenarios': [s.name for s in scenarios], 'trials_per_seed': trials})
                break
            flags |= terminated & active
            active &= ~terminated
            obs = TensorDict(values, batch_size=[n], device=device)
            angles = robot.data.joint_pos[:, joints]
            mirror = mirrored_leg_error(angles[:,:12])[:,0].abs().amax(1)
            velocity = torch.cat((robot.data.root_link_lin_vel_b[:,:2], robot.data.root_link_ang_vel_b[:,2:3]), 1)
            target = env.sim.data.ctrl[:, motors]
            requested = ref + scale * action if policy is None else env.requested_targets
            clip = (requested - target).abs() > 1e-5
            if record_targets:
                targets.append(target.clone())
            wheel_contact = env.scene['wheel_ground'].data.found.reshape(n, 4).gt(0)
            for key, value in zip(series, (velocity, active, mirror, clip, angles, wheel_contact), strict=True):
                series[key].append(value.clone())
            if seed == seeds[0]:
                poses.append(env.sim.data.qpos[selected].clone())
                tracks.append(active[selected].clone())
        if poses:
            qpos = torch.stack(poses).cpu().numpy()
            qpos[:,:,:3] -= origins
            replay = folder / f'{tag}_replay.npz'
            np.savez_compressed(replay, qpos=qpos, valid=torch.stack(tracks).cpu().numpy(),
                                modes=[s.name for s in scenarios], dt=DT)
        trace = {key: torch.stack(data).cpu().numpy() for key, data in series.items() if data}
        if targets:
            trace['targets'] = torch.stack(targets).cpu().numpy()
        over = audit.penetration.cpu().numpy().copy()
        if stop is not None:
            ids = stop.evidence['env_ids'].numpy()
            over[ids] = np.maximum(over[ids], stop.evidence['penetration_rad'].numpy())
        stats.append({**audit.report(), 'seed': seed, 'frames': len(series['valid'])})
        friction = env.sim.model.geom_friction[:, geom_ids, 0].cpu().numpy()
        np.savez_compressed(folder / f'{tag}_{seed}.npz', dt=DT, joint_order=CONTROL_JOINTS,
                            friction=friction, names=[s.name for s in scenarios],
                            first=initial.cpu().numpy(), second=second.cpu().numpy(),
                            command_frames=command_frames,
                            command_values=torch.stack(tuple(commands.values())).cpu().numpy(), **trace)
        falls = flags.cpu().numpy()
        for scene_index, scene in enumerate(scenarios):
            for episode in range(trials):
                i = scene_index * trials + episode
                valid = trace['valid'][:,i] if trace else np.empty(0, dtype=bool)
                count = int(valid.sum())
                mae, signed = [], []
                schedule = scene.schedule()
                ends = [start for start, _ in schedule[1:]] + [frames]
                for (start, target), end in zip(schedule, ends, strict=True):
                    actual = trace['velocity'][start + 50:min(end,count),i] if trace else np.empty((0,3))
                    mae.append(abs(actual-target).mean(0).tolist() if len(actual) else None)
                    signed.append(actual.mean(0).tolist() if len(actual) else None)
                recovery = None
                if scene.recovery and count >= TURN_END+50:
                    good = trace['mirror_rad'][TURN_END:count,i] <= radians(8)
                    for onset in range(min(50, len(good)-49)):
                        if good[onset:onset+50].all():
                            recovery = (onset+1)*DT
                            break
                cases[scene.name].append({'seed': seed, 'episode': episode, 'complete': count == frames,
                    'frames': count, 'fall': bool(falls[i]), 'penetration_rad': float(over[i]), 'mae': mae,
                    'mean_signed_velocity': signed, 'recovery_s': recovery,
                    'clips_per_axis': trace['clip'][:count,i].sum(0).tolist() if count else None,
                    'contact_fraction_per_wheel_in_model_order': trace['wheels'][:count,i].mean(0).tolist() if count else None})
        if stop is not None:
            write_json(folder / f'{tag}.json', {'modes': summarize(scenarios, cases), 'episodes': cases,
                                                'physics': stats, 'safe': False, 'passed': False, 'hard_stop': True})
            raise stop
    rows = summarize(scenarios, cases)
    safe = all(r['falls'] == 0 and r['max_penetration_rad'] == 0. and r['incomplete'] == 0 for r in rows.values())
    report = {'modes': rows, 'episodes': cases, 'physics': stats, 'safe': safe,
              'passed': safe and all(r['passed'] for r in rows.values())}
    write_json(folder / f'{tag}.json', report)
    return report


def rank(report):
    rows = report['modes']
    basic_passed = sum(rows[n]['passed'] for n in FOUNDATION)
    passed = sum(r['passed'] for r in rows.values())
    deficit = sum(max(31-r['recovered'],0) for r in rows.values() if r['recovered'] is not None)
    error = sum(max(e/t-1, 0.) for r in rows.values() for mae in r['mae']
                for e, t in zip((mae if mae is not None else (100.,100.,100.)), ERROR_LIMITS))
    return (not report['safe'], -basic_passed, -passed, deficit, error)
