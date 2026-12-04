"""Fine-tune the 494-update checkpoint for smoother starts, turns, and stops."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RewardTermCfg
from scipy.signal import welch

from flat.robot_cfg import CONTROL_JOINTS
from flat.task import PhysicalStop, velocity_tracking
from flat.train import COMMANDS, DEVICE, EVAL_SEEDS, EPISODES_PER_SEED, SEED, copy_checkpoint, ppo_update, save, write_json
from assessment import SCENARIOS, ZERO, Scenario, evaluate, rank
from model import ROOT, TransferCommand, TransferCommandCfg, environment_cfg, recovery_cost
from train import digest, pair_friction, warm_start

SOURCE = ROOT / 'runs/transfer_04'
TURNS = ('left08', 'right08')
ASSESS = SCENARIOS + tuple(Scenario(f'{name}_start_stop', ZERO, timed_commands=(
    (100, COMMANDS[name]), (350, ZERO))) for name in TURNS)
SMOOTH_WEIGHT = -.15
UPDATES = 100


class SmoothTurnCommand(TransferCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.yaw_range = (.6, .8)
        self.stop_duration = torch.zeros_like(self.time_left)
        self.start_stop_counts = torch.zeros(2, dtype=torch.long, device=self.device)

    def _resample_command(self, env_ids):
        start_stop = (env_ids >= 72) & (env_ids < 88)
        ids = env_ids[start_stop]
        self.stop_duration[env_ids] = 0.
        super()._resample_command(env_ids[~start_stop])
        if not len(ids):
            return
        phase = self.command_counter[ids] % 3
        left = ids < 80
        magnitude = torch.empty(len(ids), device=self.device).uniform_(*self.yaw_range)
        self.targets[ids, 0] = 0.
        self.targets[ids, 2] = (phase == 1) * torch.where(left, magnitude, -magnitude)
        self.time_left[ids] = torch.where(phase == 0, 2., torch.where(phase == 1, 5., 3.))
        self.stop_duration[ids] = torch.where(phase == 2, 3., 0.)
        self.start_stop_counts += torch.stack(((left & (phase == 2)).sum(), (~left & (phase == 2)).sum()))


@dataclass(kw_only=True)
class SmoothTurnCommandCfg(TransferCommandCfg):
    def build(self, env):
        return SmoothTurnCommand(self, env)


def target_smoothness(env):
    command = env.command_manager.get_term('twist')
    turning = (command.command[:, 2].abs() > .05) & (command.command[:, 0].abs() < .05)
    after_turn = torch.maximum(command.straight_duration, command.stop_duration)
    recovering = (after_turn > 0) & ((after_turn - command.time_left) < 2.)
    action = env.action_manager
    legs = action.get_term('leg_pos')
    bounds = env.physics_audit.bounds
    now, previous, older = (
        (raw[:, :12] * legs.scale + legs.offset).clamp(bounds[..., 0], bounds[..., 1])
        for raw in (action.action, action.prev_action, action.prev_prev_action)
    )
    second_difference = (now - 2 * previous + older) / .10
    return (turning | recovering) * second_difference.abs().clamp(max=4.).square().mean(1)


def turn_tracking(env):
    command = env.command_manager.get_command('twist')
    pure_turn = (command[:, 2].abs() > .05) & (command[:, 0].abs() < .05)
    return pure_turn * velocity_tracking(env, 2, .40)


@contextmanager
def environment(xml, output, n, *, training=False, retune=False):
    cfg = environment_cfg(n, SEED if training else EVAL_SEEDS[0], output, xml=xml,
                          training=training, wheel_contact=not training)
    if training:
        cfg.commands['twist'] = SmoothTurnCommandCfg(resampling_time_range=(2., 5.))
        cfg.rewards['target_smoothness'] = RewardTermCfg(func=target_smoothness, weight=SMOOTH_WEIGHT)
        if retune:
            cfg.rewards['turn_tracking'] = RewardTermCfg(func=turn_tracking, weight=2.)
            cfg.rewards['post_turn_recovery'] = RewardTermCfg(func=recovery_cost, weight=-.65)
    env = ManagerBasedRlEnv(cfg, device=DEVICE)
    try:
        yield env
    finally:
        env.close()


def band_degrees(samples):
    frequency, power = welch(samples, fs=50., axis=0, nperseg=50)
    band = (frequency >= 8.) & (frequency <= 24.)
    return float(np.rad2deg(np.sqrt(power[band].sum(axis=0) * (frequency[1] - frequency[0]))).mean())


def measure_shake(folder, tag):
    rows = {scene: {'actual': [], 'target': []} for scene in TURNS}
    for seed in EVAL_SEEDS:
        with np.load(folder / f'{tag}_{seed}.npz') as trace:
            names = trace['names'].tolist()
            for scene in TURNS:
                start = names.index(scene) * EPISODES_PER_SEED
                subset = slice(start, start + EPISODES_PER_SEED)
                good = trace['valid'][:, subset].all(axis=0)
                if good.any():
                    for key, field in [('actual', 'angles'), ('target', 'targets')]:
                        rows[scene][key].append(band_degrees(trace[field][50:, subset, :12][:, good, :]))
    return {scene: {key: float(np.mean(values)) if values else None for key, values in row.items()}
            for scene, row in rows.items()}


def assess(env, runner, output, tag, deadline, reference=None):
    report = evaluate(env, runner, output, tag, deadline, scenarios=ASSESS, record_targets=True)
    report['shake_deg_rms_8_24hz'] = measure_shake(output, tag)
    if reference:
        pair_friction(output, 'baseline', tag)
        report['reduction'] = {scene: {key: (1 - value / reference[scene][key]) if value is not None else None
                                      for key, value in row.items()}
                               for scene, row in report['shake_deg_rms_8_24hz'].items()}
        report['smooth_passed'] = all(row['actual'] is not None and row['actual'] >= .30
                                      for row in report['reduction'].values())
        report['accepted'] = report['passed'] and report['smooth_passed']
    write_json(output / f'{tag}.json', report)
    return report


def train_candidate(xml, output, source_weights, contract, status, deadline, tag, updates, *, retune=False):
    with environment(xml, output, 128, training=True, retune=retune) as env:
        wrapper, runner = warm_start(env, source_weights)
        obs, _ = wrapper.reset()
        runner.alg.train_mode()
        command = env.command_manager.get_term('twist')
        if retune:
            command.yaw_range = (.7, .8)
        latest = output / f'{tag}.pt'
        status(tag, update=0)
        try:
            with (output / f'{tag}_ppo.jsonl').open('w', encoding='utf-8', buffering=1) as log:
                for update in range(1, updates+1):
                    obs, metrics = ppo_update(runner, wrapper, obs, deadline)
                    log.write(json.dumps({'update':update, **metrics}, allow_nan=False) + '\n')
                    if update % 25 == 0:
                        save(runner, latest, contract)
                    if update % 10 == 0 or update == updates:
                        status(tag, update=update, training_physics=env.physics_audit.report(),
                               turn_to_straight_counts=command.transition_counts.tolist(),
                               turn_to_stop_counts=command.start_stop_counts.tolist())
        except (PhysicalStop, TimeoutError):
            if runner.current_learning_iteration:
                save(runner, latest, contract)
            status(tag, update=runner.current_learning_iteration, training_physics=env.physics_audit.report())
            raise


def with_damping(xml):
    root = ET.fromstring(xml)
    for actuator in root.findall('./actuator/position'):
        actuator.set('kv', '.25')
    return ET.tostring(root, encoding='unicode')


def continue_run(output, previous, *, damping=False):
    """Evaluate another candidate against both saved, matched 32-episode references."""
    previous = (ROOT / previous).resolve()
    assert previous.is_relative_to(ROOT)
    old_state = json.loads((previous / 'state.json').read_text(encoding='utf-8'))
    assert old_state['phase'] == 'finished' and old_state['candidate'] == 'smooth_0100'
    checkpoint = previous / 'candidate.pt'
    checkpoint_hash = digest(checkpoint)
    assert checkpoint_hash == digest(previous / 'smooth_0100.pt')
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert weights['iter'] == UPDATES
    asset = SOURCE / 'transfer_45_90.xml'
    xml = asset.read_text(encoding='utf-8')
    contract = weights['infos']['contract']
    assert contract['asset_sha256'] == digest(asset) and tuple(contract['actions']) == CONTROL_JOINTS
    contract = {**contract, 'name':'16DOG-smooth-turn-followup', 'parent_checkpoint':str(checkpoint),
                'parent_sha256':checkpoint_hash, 'parent_iteration':UPDATES, 'turn_speed_curriculum':[[0,.7,.8]],
                'lineage_updates_after_transfer':200, 'extra_turn_tracking_weight':2.,
                'post_turn_recovery_weight':-.65, 'comparison_run':str(previous)}
    tag = 'damped_0100' if damping else 'followup_0100'
    model_name = 'damped_model.mjb' if damping else 'model.mjb'
    if damping:
        xml = with_damping(xml)
        damped_asset = output / 'damped_model.xml'
        damped_asset.write_text(xml, encoding='utf-8')
        contract.update(asset_sha256=digest(damped_asset), leg_velocity_damping=.25)
    started = time.monotonic()
    deadline = started + 1800
    state = {}

    def status(phase, **data):
        state.update(data, phase=phase, elapsed_s=round(time.monotonic()-started, 1))
        write_json(output / 'state.json', state)
        print('STATUS', state, flush=True)

    write_json(output / 'contract.json', contract)
    status('checking_parent', update=0)
    try:
        for reference_tag in ('baseline', 'smooth_0100'):
            for suffix in ('.json', '_replay.npz', *(f'_{seed}.npz' for seed in EVAL_SEEDS)):
                source = previous / f'{reference_tag}{suffix}'
                (output / source.name).write_bytes(source.read_bytes())
        pair_friction(output, 'baseline', 'smooth_0100')
        baseline = json.loads((output / 'baseline.json').read_text(encoding='utf-8'))
        prior = json.loads((output / 'smooth_0100.json').read_text(encoding='utf-8'))
        assert baseline['safe'] and prior['safe']
        reference = baseline['shake_deg_rms_8_24hz']
        if damping:
            (output / 'model.mjb').write_bytes((previous / 'model.mjb').read_bytes())
        train_candidate(xml, output, weights, contract, status, deadline-300, tag, UPDATES, retune=True)
        status('evaluating')
        n = len(ASSESS) * EPISODES_PER_SEED
        with environment(xml, output, n) as env:
            trained = torch.load(output / f'{tag}.pt', map_location='cpu', weights_only=True)
            assert trained['iter'] == UPDATES
            _, evaluator = warm_start(env, trained)
            model = env.sim.mj_model
            leg_motors = [model.actuator(f'robot/{joint}_ctrl').id for joint in CONTROL_JOINTS[:12]]
            np.testing.assert_allclose(model.actuator_biasprm[leg_motors, 2], -contract['leg_velocity_damping'])
            mj.mj_saveModel(model, str(output / model_name))
            result = assess(env, evaluator, output, tag, deadline, reference)
        if result['safe']:
            copy_checkpoint(output / f'{tag}.pt', output / 'candidate.pt')
        status('finished', candidate=tag if result['safe'] else None, accepted=result['accepted'],
               compared_with_previous=rank(result) < rank(prior), damping_tested=damping)
    except PhysicalStop as exc:
        torch.save({**exc.evidence, 'reason':str(exc), 'phase':state['phase']}, output / 'physical_stop.pt')
        status('physical_stop', stopped_during=state['phase'], reason=str(exc))
    except TimeoutError as exc:
        status('timeout', stopped_during=state['phase'], reason=str(exc))
    except Exception as exc:
        status('error', stopped_during=state['phase'], reason=repr(exc))
        raise
    finally:
        assert digest(checkpoint) == checkpoint_hash


def run(output):
    checkpoint = SOURCE / 'best.pt'
    source_hash = digest(checkpoint)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    asset = SOURCE / 'transfer_45_90.xml'
    source_contract = weights['infos']['contract']
    assert weights['iter'] == 494 and source_contract['asset_sha256'] == digest(asset)
    assert tuple(source_contract['actions']) == CONTROL_JOINTS
    xml = asset.read_text(encoding='utf-8')
    started = time.monotonic()
    deadline = started + 1800
    state = {}

    def status(phase, **data):
        state.update(data, phase=phase, elapsed_s=round(time.monotonic()-started, 1))
        write_json(output / 'state.json', state)
        print('STATUS', state, flush=True)

    contract = {**source_contract, 'name': '16DOG-smooth-turn', 'parent_checkpoint':str(checkpoint),
                'parent_sha256':source_hash, 'parent_iteration':494, 'max_updates':UPDATES,
                'target_second_difference_weight':SMOOTH_WEIGHT, 'turn_speed_curriculum': [[0,.6,.8]],
                'turn_stop_schedule_s':[2,5,3], 'leg_velocity_damping':0.}
    write_json(output / 'contract.json', contract)
    status('baseline')
    try:
        n = len(ASSESS) * EPISODES_PER_SEED
        with environment(xml, output, n) as env:
            _, evaluator = warm_start(env, weights)
            model = env.sim.mj_model
            assert np.all(model.actuator_biasprm[:, 2][[model.actuator(f'robot/{j}_ctrl').id for j in CONTROL_JOINTS[:12]]] == 0.)
            mj.mj_saveModel(model, str(output / 'model.mjb'))
            baseline = assess(env, evaluator, output, 'baseline', deadline)
        if not baseline['safe']:
            status('baseline_unsafe')
            return
        reference = baseline['shake_deg_rms_8_24hz']
        train_candidate(xml, output, weights, contract, status, deadline-300, 'smooth_0100', UPDATES)
        status('evaluate_smooth')
        with environment(xml, output, n) as env:
            smooth_weights = torch.load(output / 'smooth_0100.pt', map_location='cpu', weights_only=True)
            assert smooth_weights['iter'] == UPDATES
            _, evaluator = warm_start(env, smooth_weights)
            smooth = assess(env, evaluator, output, 'smooth_0100', deadline, reference)
        candidates = {'smooth_0100':smooth}
        target_smoother = all(r['target'] is not None and r['target'] >= .30 for r in smooth['reduction'].values())
        if smooth['safe'] and target_smoother and not smooth['smooth_passed']:
            damped = with_damping(xml)
            damped_asset = output / 'damped_model.xml'
            damped_asset.write_text(damped, encoding='utf-8')
            damping_contract = {**contract, 'asset_sha256':digest(damped_asset), 'leg_velocity_damping':.25}
            train_candidate(damped, output, weights, damping_contract, status, deadline-300, 'damped_0100', UPDATES)
            status('evaluate_damped')
            with environment(damped, output, n) as env:
                damped_weights = torch.load(output / 'damped_0100.pt', map_location='cpu', weights_only=True)
                assert damped_weights['iter'] == UPDATES
                _, evaluator = warm_start(env, damped_weights)
                mj.mj_saveModel(env.sim.mj_model, str(output / 'damped_model.mjb'))
                candidates['damped_0100'] = assess(env, evaluator, output, 'damped_0100', deadline, reference)
        safe = {tag: row for tag, row in candidates.items() if row['safe']}
        best = min(safe, key=lambda tag: (not safe[tag]['accepted'], *rank(safe[tag]))) if safe else None
        if best:
            copy_checkpoint(output / f'{best}.pt', output / 'candidate.pt')
        status('finished', candidate=best, accepted=bool(best and safe[best]['accepted']), damping_tested='damped_0100' in candidates)
    except PhysicalStop as exc:
        torch.save({**exc.evidence, 'reason':str(exc), 'phase':state['phase']}, output / 'physical_stop.pt')
        status('physical_stop', stopped_during=state['phase'], reason=str(exc))
    except TimeoutError as exc:
        status('timeout', stopped_during=state['phase'], reason=str(exc))
    except Exception as exc:
        status('error', stopped_during=state['phase'], reason=repr(exc))
        raise
    finally:
        assert digest(checkpoint) == source_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--continue-from', type=Path, help='Completed first smooth-turn run')
    parser.add_argument('--damping', action='store_true', help='Use 0.25 N m s/rad of leg velocity damping in the follow-up')
    args = parser.parse_args()
    if args.damping and not args.continue_from:
        parser.error('--damping requires --continue-from')
    output = (ROOT / args.output).resolve()
    if output == ROOT or not output.is_relative_to(ROOT):
        parser.error('Use a new run directory inside this experiment')
    output.mkdir(parents=True)
    if args.continue_from:
        continue_run(output, args.continue_from, damping=args.damping)
    else:
        run(output)


if __name__ == '__main__':
    main()
