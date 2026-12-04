"""Run the revised-model preflight, matched evaluations, and bounded PPO transfer."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from math import log
from pathlib import Path
import time

import mujoco as mj
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from flat.task import PhysicalStop
from flat.train import DEVICE, EVAL_SEEDS, EPISODES_PER_SEED, SEED, copy_checkpoint, make_runner, ppo_update, save, write_json
from flat.turn import SOURCE, load_networks, read_checkpoint
from assessment import SCENARIOS, SMALL, evaluate, rank, verify_interface
from model import PROJECT, ROOT, SOURCE_MODEL, environment_cfg, make_transfer_xml, native_checks

PARENT_CHECKPOINT = SOURCE / 'best.pt'
UPDATES = 500
BUDGET = 1800
RESERVE = 300


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def environment(n, seed, output, **kwargs):
    env = ManagerBasedRlEnv(environment_cfg(n, seed, output, **kwargs), device=DEVICE)
    try:
        yield env
    finally:
        env.close()


def warm_start(env, weights):
    wrapper, runner = make_runner(env, learning_rate=1e-4)
    load_networks(runner, weights)
    assert runner.cfg['num_steps_per_env'] == 24
    assert not runner.alg.optimizer.state and runner.current_learning_iteration == 0
    with torch.no_grad():
        runner.alg.actor.distribution.log_std_param.fill_(log(.10))
    return wrapper, runner


def ppo_smoke(xml, output, contract, weights, deadline):
    with environment(4, SEED + 1, output, xml=xml, training=True) as env:
        wrapper, runner = warm_start(env, weights)
        obs, _ = wrapper.reset()
        runner.alg.train_mode()
        losses = []
        for _ in range(2):
            obs, metrics = ppo_update(runner, wrapper, obs, deadline)
            losses.append(metrics)
        path = output / 'smoke.pt'
        save(runner, path, contract)
        runner.alg.eval_mode()
        restored = make_runner(env, learning_rate=1e-4)[1]
        restored.load(str(path), load_cfg={'actor': True, 'critic': True, 'optimizer': True, 'iteration': True}, map_location=DEVICE)
        restored.alg.eval_mode()
        with torch.inference_mode():
            torch.testing.assert_close(restored.alg.actor(obs), runner.alg.actor(obs), atol=0, rtol=0)
            torch.testing.assert_close(restored.alg.critic(obs), runner.alg.critic(obs), atol=0, rtol=0)
        assert restored.current_learning_iteration == 2 and restored.alg.optimizer.state
        write_json(output / 'ppo_smoke.json', {'updates': 2, 'checkpoint_reload_exact': True,
            'losses': losses, 'physics': env.physics_audit.report()})


def pair_friction(output, left, right):
    for seed in EVAL_SEEDS:
        with np.load(output / f'{left}_{seed}.npz') as a, np.load(output / f'{right}_{seed}.npz') as b:
            np.testing.assert_array_equal(a['friction'], b['friction'])


def run(output, *, resume_preflight=False):
    previous = None
    discarded_updates = 0
    if resume_preflight:
        previous = json.loads((output / 'state.json').read_text(encoding='utf-8'))
        assert previous['phase'] == 'error' and previous['iteration'] == 0
        assert previous['stopped_during'] == 'training'
        log_path = output / 'ppo.jsonl'
        previous_log = log_path.read_text(encoding='utf-8')
        discarded_updates = len(previous_log.splitlines())
        assert discarded_updates < 25
        (output / 'preflight_attempt_ppo.jsonl').write_text(previous_log, encoding='utf-8')
        assert json.loads((output / 'small.json').read_text(encoding='utf-8'))['safe']
        assert json.loads((output / 'ppo_smoke.json').read_text(encoding='utf-8'))['checkpoint_reload_exact']
        write_json(output / 'preflight_attempt_state.json', previous)
    started = time.monotonic() - (previous['elapsed_s'] if previous else 0.)
    deadline = started + BUDGET
    update_limit = UPDATES - discarded_updates
    state = {'iteration': 0, 'best_iteration': None, 'last_evaluation': None,
             'discarded_updates': discarded_updates, 'run_update_limit': update_limit}
    def status(phase, **extra):
        state.update(extra, phase=phase, elapsed_s=round(time.monotonic()-started, 2))
        write_json(output / 'state.json', state)
        print('STATUS', state, flush=True)

    status('preparing')
    weights, parent = read_checkpoint(PARENT_CHECKPOINT, 500)
    parent_hash = digest(PARENT_CHECKPOINT)
    xml, model_info = make_transfer_xml()
    asset = output / 'transfer_45_90.xml'
    if resume_preflight:
        assert asset.read_text(encoding='utf-8') == xml
    else:
        asset.write_text(xml, encoding='utf-8')
    contract = {**parent, 'name': '16DOG-transfer-flat', 'init': 'warm_start',
        'asset_sha256': digest(asset), 'source_model_sha256': digest(SOURCE_MODEL),
        'source_model': str(SOURCE_MODEL), 'parent_checkpoint': str(PARENT_CHECKPOINT),
        'parent_sha256': parent_hash, 'parent_iteration': 500, 'new_optimizer': True,
        'mesh_sha256': {p.name:digest(p) for p in sorted((PROJECT / 'meshes_visual').glob('*.STL'))},
        'max_updates': UPDATES, 'training_budget_seconds': BUDGET, 'reserved_seconds': RESERVE,
        'learning_rate': 1e-4, 'initial_actor_std': .10, 'policy_control_gains': [80, 8],
        'wheel_speed_limit_rad_s': 30., 'turn_speed_curriculum': [[0, .4, .6], [100, .6, .8]],
        **model_info}
    if resume_preflight:
        recorded = json.loads((output / 'contract.json').read_text(encoding='utf-8'))
        assert recorded == json.loads(json.dumps(contract))
    else:
        write_json(output / 'contract.json', contract)
    training_env = None
    runner = None
    try:
        n = len(SCENARIOS) * EPISODES_PER_SEED
        if not resume_preflight:
            status('native_checks')
            write_json(output / 'native_checks.json', native_checks(xml))
            status('small_command_inference')
            with environment(len(SMALL)*4, EVAL_SEEDS[0], output, xml=xml, wheel_contact=True) as env:
                write_json(output / 'interface.json', verify_interface(env, model_info['stand_height_m']))
                mj.mj_saveModel(env.sim.mj_model, str(output / 'model.mjb'))
                _, probe = warm_start(env, weights)
                small = evaluate(env, probe, output, 'small', deadline, scenarios=SMALL,
                                 seeds=(EVAL_SEEDS[0],), trials=4, frames=150)
            del probe, env
            if not small['safe']:
                status('small_command_failed')
                return
            status('ppo_smoke')
            ppo_smoke(xml, output, contract, weights, deadline)
            status('old_baseline_evaluation')
            with environment(n, EVAL_SEEDS[0], output, wheel_contact=True) as env:
                _, old_runner = warm_start(env, weights)
                mj.mj_saveModel(env.sim.mj_model, str(output / 'old_model.mjb'))
                evaluate(env, old_runner, output, 'old_0500', deadline)
            del old_runner, env
        with environment(n, EVAL_SEEDS[0], output, xml=xml, wheel_contact=True) as eval_env:
            _, evaluator = warm_start(eval_env, weights)
            initialized = output / 'initial.pt'
            if resume_preflight:
                baseline = json.loads((output / 'new_0000.json').read_text(encoding='utf-8'))
                assert not baseline.get('hard_stop') and initialized.is_file()
            else:
                mj.mj_saveModel(eval_env.sim.mj_model, str(output / 'model.mjb'))
                status('new_baseline_evaluation')
                baseline = evaluate(eval_env, evaluator, output, 'new_0000', deadline)
                save(evaluator, initialized, contract)
            pair_friction(output, 'old_0500', 'new_0000')
            best_rank = None

            def select(report, update, source):
                nonlocal best_rank
                value = rank(report)
                if not report['safe'] or (best_rank is not None and value >= best_rank):
                    return
                best_rank = value
                copy_checkpoint(source, output / 'best.pt')
                replay = output / f'new_{update:04d}_replay.npz'
                (output / 'best_replay.npz').write_bytes(replay.read_bytes())
                write_json(output / 'best_evaluation.json', {'iteration': update, **report})
                state['best_iteration'] = update

            select(baseline, 0, initialized)
            if baseline['passed']:
                status('accepted', last_evaluation=0)
                return

            with environment(128, SEED, output, xml=xml, training=True) as training_env:
                wrapper, runner = warm_start(training_env, weights)
                obs, _ = wrapper.reset()
                runner.alg.train_mode()
                latest = output / 'latest.pt'
                save(runner, latest, contract)
                commands = training_env.command_manager.get_term('twist')
                last_eval = 0
                stop_training = deadline - RESERVE

                def measure(update):
                    status('evaluating', iteration=update)
                    evaluator.alg.load(runner.alg.save(), {'actor': True, 'critic': False}, strict=True)
                    report = evaluate(eval_env, evaluator, output, f'new_{update:04d}', deadline)
                    pair_friction(output, 'new_0000', f'new_{update:04d}')
                    select(report, update, latest)
                    state['last_evaluation'] = update
                    return report['passed']

                status('training', last_evaluation=0)
                with (output / 'ppo.jsonl').open('w', encoding='utf-8', buffering=1) as log_file:
                    while runner.current_learning_iteration < update_limit and time.monotonic() < stop_training:
                        try:
                            obs, metrics = ppo_update(runner, wrapper, obs, stop_training)
                        except TimeoutError:
                            break
                        update = runner.current_learning_iteration
                        state['iteration'] = update
                        log_file.write(json.dumps({'iteration': update, 'elapsed_s': time.monotonic()-started, **metrics}) + '\n')
                        if update == 100:
                            commands.yaw_range = (.6, .8)
                        if update % 25 == 0:
                            save(runner, latest, contract)
                        if update in (100, 250, 500):
                            copy_checkpoint(latest, output / f'checkpoint_{update:04d}.pt')
                            last_eval = update
                            if measure(update):
                                status('accepted', iteration=update, training_physics=training_env.physics_audit.report())
                                return
                        if update % 10 == 0:
                            status('training', iteration=update, transitions=commands.transition_counts.tolist(),
                                   training_physics=training_env.physics_audit.report())
                update = runner.current_learning_iteration
                save(runner, latest, contract)
                if update > 0 and last_eval != update and measure(update):
                    phase = 'accepted'
                else:
                    phase = 'update_limit' if update == update_limit else 'budget_exhausted'
                status(phase, iteration=update, transitions=commands.transition_counts.tolist(),
                       training_physics=training_env.physics_audit.report())
    except PhysicalStop as error:
        where = state['phase']
        torch.save({**error.evidence, 'phase': where, 'reason': str(error)}, output / 'physical_stop.pt')
        if runner is not None:
            save(runner, output / 'latest.pt', contract)
            state['iteration'] = runner.current_learning_iteration
        status('physical_stop', stopped_during=where, reason=str(error))
    except TimeoutError as error:
        status('budget_exhausted', stopped_during=state['phase'], reason=str(error))
    except Exception as error:
        status('error', stopped_during=state['phase'], reason=repr(error))
        raise
    finally:
        assert digest(PARENT_CHECKPOINT) == parent_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume-preflight', action='store_true')
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT) or output == ROOT:
        parser.error('Output must be a new run directory in the experiment')
    if not args.resume_preflight:
        output.mkdir(parents=True)
    run(output, resume_preflight=args.resume_preflight)


if __name__ == '__main__':
    main()
