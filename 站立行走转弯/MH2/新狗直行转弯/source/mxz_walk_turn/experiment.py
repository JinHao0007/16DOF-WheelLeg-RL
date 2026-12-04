"""Run the MXZ source replay, plant preflight, and bounded hybrid PPO training."""
import argparse
from contextlib import closing
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np
import torch
from tensordict import TensorDict

from controller import (CHECKPOINT, ROOT, SHA256, SOURCE, TRANSFER, CONTROL_JOINTS, LEG_JOINTS,
                        REF, WHEEL_JOINTS, ALPHA, load_xml, make_model, native_preflight, setup)
from assessment import evaluate, pinned_observation, verify_interface
from smooth_turn import ASSESS, TURNS, measure_shake
from train import digest
from flat.task import PhysicalStop
from flat.train import (DEVICE, EVAL_SEEDS, SEED, copy_checkpoint, make_runner, ppo_update, save, write_json)

BASELINE = TRANSFER / 'runs/smooth_turn_01'
TRIALS = 16
LIMIT = 800
BUDGET = 7200
RESERVE = 600


def load_reference():
    assert digest(CHECKPOINT) == SHA256
    return torch.load(CHECKPOINT, map_location='cpu', weights_only=True)


def build_runner(env, weights, *, train=False):
    wrapper, runner = make_runner(env, learning_rate=1e-4)
    runner.alg.load(weights, {'actor': True, 'critic': True}, strict=True)
    assert runner.cfg['num_steps_per_env'] == 24
    assert not runner.alg.optimizer.state and runner.current_learning_iteration == 0
    if train:
        with torch.no_grad():
            runner.alg.actor.distribution.log_std_param.fill_(math.log(.12))
    runner.alg.eval_mode()
    return wrapper, runner


@torch.inference_mode()
def source_reference(folder, weights, native_xml):
    """Use the original source environment and measure the exact observation order."""
    package = SOURCE/'src/robot'
    spec = importlib.util.spec_from_file_location('mxz_reference',package/'__init__.py',
                                                 submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    from mxz_reference import naming, STAGE_TURN, walk_turn_env_cfg
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    config = walk_turn_env_cfg(STAGE_TURN, play=True)
    config.scene.num_envs = 1
    config.scene.terrain.num_envs = 1
    config.sim.nan_guard.output_dir = str(folder/'nan_dumps_reference')
    env = ManagerBasedRlEnv(config,device=DEVICE)
    with closing(env):
        wrapped = RslRlVecEnvWrapper(env, clip_actions=None)
        _, runner = make_runner(env)
        runner.alg.load(weights, {'actor':True, 'critic':True}, strict=True)
        runner.alg.eval_mode()
        old_leg = tuple(env.action_manager.get_term('leg_joint_pos').target_names)
        old_wheel = tuple(env.action_manager.get_term('wheel_joint_vel').target_names)
        assert set(old_leg) == set(LEG_JOINTS) and set(old_wheel) == set(WHEEL_JOINTS)
        old_names = old_leg+old_wheel
        native = env.sim.mj_model
        model = load_xml(native_xml).compile()
        for name in CONTROL_JOINTS:
            original = native.joint(f'robot/{name}')
            revised = model.joint(name)
            np.testing.assert_allclose(original.axis, revised.axis, atol=1e-7)
            assert abs(naming.STAND_JOINT_POS_BY_NAME[name] - REF[CONTROL_JOINTS.index(name)]) < 1e-6
        mj.mj_saveModel(native, str(folder/'reference_model.mjb'))
        recordings, masks = [], []
        reference_metrics = {}
        selected = ('forward08','left08_start_stop','right08_start_stop','right_forward')
        for scene in ASSESS:
            if scene.name not in selected:
                continue
            env.reset(seed=EVAL_SEEDS[0])
            origin = env.scene.env_origins[0].cpu().numpy()
            poses, valid, velocities = [], [], []
            failed = False
            schedule = dict(scene.schedule())
            for frame in range(500):
                if frame in schedule:
                    command = schedule[frame]
                    term = env.command_manager.get_term('twist')
                    term.time_left.fill_(float('inf'))
                    term.is_standing_env[:] = False
                    term.is_heading_env[:] = False
                    term.is_world_env[:] = False
                    term.vel_command_b[:] = torch.tensor(command,device=DEVICE)
                    term.vel_command_w[:] = term.vel_command_b
                    obs = TensorDict({name: env.observation_manager.compute_group(name,update_history=False)
                                      for name in ('actor','critic')}, batch_size=[1],device=DEVICE)
                if abs(command[2]) >= .1:
                    action = runner.alg.actor(obs)
                    action[:,12:] = 0.
                else:
                    action = torch.zeros((1,16),device=DEVICE)
                    action[:,12:] = command[0]/naming.WHEEL_RADIUS*1.14/10.
                obs, _, done, _ = wrapped.step(action)
                failed |= bool(done[0])
                poses.append(env.sim.data.qpos[0].clone())
                data = env.scene['robot'].data
                velocities.append(torch.cat((data.root_link_lin_vel_b[0,:2],data.root_link_ang_vel_b[0,2:3])))
                valid.append(not failed)
            trace = torch.stack(poses).cpu().numpy()
            trace[:,:3] -= origin
            recordings.append(trace)
            masks.append(valid)
            values = torch.stack(velocities).cpu().numpy()
            bounds = [*schedule,500]
            reference_metrics[scene.name] = {'complete':not failed,'segment_mae':[
                abs(values[lo+50:hi]-schedule[lo]).mean(0).tolist() for lo,hi in zip(bounds,bounds[1:])]}
        replay_modes = list(reference_metrics)
        np.savez_compressed(folder/'reference_replay.npz', qpos=np.stack(recordings,axis=1),
                            valid=np.stack(masks,axis=1), modes=replay_modes, dt=.02)
        write_json(folder/'reference.json', {'checkpoint_sha256':SHA256, 'source_order':old_names,
                   'source_scenarios':reference_metrics,'replay_seed':EVAL_SEEDS[0]})


@torch.inference_mode()
def map_weights(weights, old_names):
    joints = [old_names.index(name) for name in CONTROL_JOINTS]
    order = [*range(9), *(9+i for i in joints[:12]), *(21+i for i in joints), *(37+i for i in joints)]
    critic_order = [*order, 53,54,55, *(56+i-12 for i in joints[12:])]
    actor = dict(weights['actor_state_dict'])
    critic = dict(weights['critic_state_dict'])
    actor['mlp.0.weight'] = actor['mlp.0.weight'][:,order]
    critic['mlp.0.weight'] = critic['mlp.0.weight'][:,critic_order]
    actor['mlp.6.weight'] = actor['mlp.6.weight'][joints,:]
    actor['mlp.6.bias'] = actor['mlp.6.bias'][joints]
    for name,value in actor.items():
        if 'std' in name and value.shape==(16,):
            actor[name] = value[joints]
    probe = torch.linspace(-.1,.1,8*53).reshape(8,53)
    prediction = probe
    layers = weights['actor_state_dict']
    for i in (0,2,4,6):
        prediction = torch.nn.functional.linear(prediction,layers[f'mlp.{i}.weight'],layers[f'mlp.{i}.bias'])
        if i != 6:
            prediction = torch.nn.functional.elu(prediction)
    interface = {'old_joint_order':old_names,'joint_order':CONTROL_JOINTS,'actor_input_order':order,
        'critic_input_order':critic_order,'action_output_order':joints}
    return {'actor_state_dict':actor,'critic_state_dict':critic}, interface, (probe[:,order],prediction[:,joints])


@torch.inference_mode()
def assess(env, runner, folder, tag, deadline, baseline):
    def policy(observations):
        mask = env.ready_to_turn()
        action = torch.zeros((env.num_envs,16),device=env.device)
        if mask.any():
            action[mask] = runner.alg.actor(observations[mask])
        return action
    result = evaluate(env,runner,folder,tag,deadline,scenarios=ASSESS,record_targets=True,policy=policy)
    result['shake_deg_rms_8_24hz'] = measure_shake(folder,tag)
    result['reduction'] = {name:1-row['actual']/baseline[name]['actual'] if row['actual'] is not None else None
                           for name,row in result['shake_deg_rms_8_24hz'].items()}
    details = {scene.name:{'leg':[], 'turn':[], 'support_changes':[]} for scene in ASSESS}
    for seed in EVAL_SEEDS:
        with np.load(folder/f'{tag}_{seed}.npz') as arrays, np.load(BASELINE/f'baseline_{seed}.npz') as reference:
            np.testing.assert_array_equal(arrays['friction'], reference['friction'])
            for index,scene in enumerate(ASSESS):
                group = slice(index*TRIALS,(index+1)*TRIALS)
                row = details[scene.name]
                schedule = scene.schedule()
                for (start,cmd),end in zip(schedule,[t for t,_ in schedule[1:]]+[500],strict=True):
                    if abs(cmd[2]) >= .1:
                        row['turn'].append(float(np.abs(arrays['targets'][start:end,group,12:]).max()))
                        contact = arrays['wheels'][start+50:end,group]
                        row['support_changes'].extend((contact[1:] != contact[:-1]).sum(axis=0).tolist())
                    else:
                        actual = arrays['angles'][start+50:end,group,:12]
                        target = arrays['targets'][start+50:end,group,:12]
                        assert np.max(abs(target-REF[:12])) < 1e-5
                        row['leg'].append(np.abs(actual-REF[:12]).reshape(-1))
    features = {}
    cut = np.deg2rad(8.)
    for name,row in details.items():
        p95 = float(np.percentile(np.concatenate(row['leg']),95)) if row['leg'] else None
        wheel_peak = max(row['turn']) if row['turn'] else None
        changes = np.asarray(row['support_changes'])
        stepped = int(np.sum((changes>=2).sum(axis=1)>=2)) if len(changes) else None
        features[name] = {'stance_p95_deg':None if p95 is None else float(np.rad2deg(p95)),
            'wheel_target_peak_turn_rad_s':wheel_peak,'stepping_episodes':stepped,
            'pose_passed':(p95 is None or p95<=cut) and (wheel_peak is None or wheel_peak<=1e-6)
                          and (stepped is None or stepped>=31)}
    result['posture'] = features
    result['accepted'] = (result['passed'] and all(v['pose_passed'] for v in features.values()) and
                          all(val is not None and val>=.30 for val in result['reduction'].values()))
    write_json(folder/f'{tag}.json',result)
    return result


def candidate_rank(result):
    from assessment import rank
    return (not result['accepted'], sum(not p['pose_passed'] for p in result['posture'].values()),
            *rank(result), -min(result['reduction'].values()))


def run(output, reference_run=None):
    started = time.monotonic()
    deadline = started+BUDGET
    state = {'update':0,'best':None,'accepted':False}
    def status(phase, **extra):
        state.update(extra,phase=phase,elapsed_s=round(time.monotonic()-started,2))
        write_json(output/'state.json',state)
        print('STATUS',state,flush=True)

    status('preflight')
    runner = None
    contract = None
    try:
        xml, model_info = make_model()
        (output/'model.xml').write_text(xml,encoding='utf-8')
        calibration = native_preflight(xml)
        write_json(output/'calibration.json',calibration)
        status('reference_replay')
        source_weights = load_reference()
        if reference_run:
            assert reference_run.is_relative_to(ROOT)
            for name in ('reference.json','reference_replay.npz','reference_model.mjb'):
                (output/name).write_bytes((reference_run/name).read_bytes())
        else:
            source_reference(output,source_weights,xml)
        source_record = json.loads((output/'reference.json').read_text(encoding='utf-8'))
        assert source_record['checkpoint_sha256']==SHA256
        weights, interface, probe = map_weights(source_weights,source_record['source_order'])
        write_json(output/'mapping.json',interface)
        contract = {'reference_commit':'7f97d153240c22f796c80421e77bf0a86dc0e6f2','reference_sha256':SHA256,
            'model_sha256':digest(output/'model.xml'),'control_hz':50,'physics_dt':.002,'n':512,'steps':24,
            'learning_rate':1e-4,'new_optimizer':True,'action_scales': [.125,.25,.25]*4+[5.]*4,
            'filter_alpha':float(ALPHA),'training_delay_steps':[0,2], 'eval_delay_steps':0,
            'leg_target_margin_rad':.07,'update_budget':LIMIT,'seconds_budget':BUDGET,'reserve_seconds':RESERVE,
            'baseline_494_sha256':digest(TRANSFER/'runs/transfer_04/best.pt'),'model':model_info,'seed':SEED,
            'checkpoints':[0,200,400,600,800],'eval_seeds':EVAL_SEEDS,'trials_per_seed':TRIALS}
        write_json(output/'contract.json',contract)
        baseline = json.loads((BASELINE/'baseline.json').read_text(encoding='utf-8'))['shake_deg_rms_8_24hz']
        status('adapted_baseline')
        with closing(setup(xml,output,len(ASSESS)*TRIALS,EVAL_SEEDS[0],calibration)) as ev:
            _, evaluator = build_runner(ev,weights)
            write_json(output/'interface.json',verify_interface(ev,model_info['stand_height_m'],critic_width=60))
            ev.reset(seed=EVAL_SEEDS[0])
            ob = ev.get_observations()
            assert ob['actor'].shape[1]==53 and ob['critic'].shape[1]==60
            with torch.inference_mode():
                obs,prediction = probe
                got = evaluator.alg.actor(TensorDict({'actor':obs.to(DEVICE)},batch_size=[len(obs)],device=DEVICE))
                torch.testing.assert_close(got.cpu(),prediction,atol=2e-6,rtol=2e-5)
            mj.mj_saveModel(ev.sim.mj_model,str(output/'model.mjb'))
            save(evaluator,output/'adapted_0000.pt',contract)
            original = assess(ev,evaluator,output,'adapted_0000',deadline,baseline)
        best_rank = candidate_rank(original) if original['safe'] else None
        if original['safe']:
            state['best'] = 'adapted_0000'

        status('ppo_smoke')
        with closing(setup(xml,output,8,SEED+1,calibration,training=True)) as env:
            wrapper,smoke = build_runner(env,weights,train=True)
            obs,_ = wrapper.reset()
            obs = pinned_observation(env,torch.tensor([[0.,0.,.6],[0.,0.,-.6]],device=DEVICE).repeat(4,1))
            smoke.alg.train_mode()
            for _ in range(2):
                obs,_ = ppo_update(smoke,wrapper,obs,deadline)
            save(smoke,output/'smoke.pt',contract)
            _, restored = build_runner(env,weights)
            restored.load(str(output/'smoke.pt'),load_cfg={'actor':True,'critic':True,'iteration':True,'optimizer':True},map_location=DEVICE)
            smoke.alg.eval_mode()
            with torch.inference_mode():
                torch.testing.assert_close(restored.alg.actor(obs),smoke.alg.actor(obs),atol=0,rtol=0)
                torch.testing.assert_close(restored.alg.critic(obs),smoke.alg.critic(obs),atol=0,rtol=0)
            assert restored.current_learning_iteration==2 and restored.alg.optimizer.state
            write_json(output/'smoke.json',{'updates':2,'reload_exact':True,'physics':env.physics_audit.report()})
        del smoke, restored, wrapper, env, obs

        last_eval = 0
        def evaluate_checkpoint(update):
            nonlocal best_rank, last_eval
            status('evaluating',update=update)
            tag = f'model_{update:04d}'
            checkpoint = output/f'{tag}.pt'
            save(runner,checkpoint,contract)
            with closing(setup(xml,output,len(ASSESS)*TRIALS,EVAL_SEEDS[0],calibration)) as ev:
                _, evaluator = build_runner(ev,torch.load(checkpoint,map_location='cpu',weights_only=True))
                result = assess(ev,evaluator,output,tag,deadline,baseline)
            last_eval = update
            if result['safe'] and (best_rank is None or candidate_rank(result)<best_rank):
                state['best'] = tag
                best_rank = candidate_rank(result)
                copy_checkpoint(checkpoint,output/'best.pt')
            state['accepted'] = result['accepted']
            return result['accepted']

        status('training',stage=1)
        with closing(setup(xml,output,512,SEED,calibration,training=True)) as env:
            wrapper,runner = build_runner(env,weights,train=True)
            obs,_ = wrapper.reset()
            runner.alg.train_mode()
            with (output/'ppo.jsonl').open('w',encoding='utf-8',buffering=1) as log:
                for update in range(1,LIMIT+1):
                    if time.monotonic()>=deadline-RESERVE:
                        break
                    if update == 401:
                        env.command_manager.get_term('twist').stage = 2
                        status('training',stage=2)
                    try:
                        obs, metrics = ppo_update(runner,wrapper,obs,deadline-RESERVE)
                    except TimeoutError:
                        break
                    state['update'] = update
                    log.write(json.dumps({'update':update,**metrics},allow_nan=False)+'\n')
                    if update%25==0:
                        save(runner,output/'latest.pt',contract)
                    if update%20==0:
                        status('training',physics=env.physics_audit.report(),mode_switches=env.shift_counts.tolist())
                    if update%200==0:
                        if evaluate_checkpoint(update):
                            break
                        status('training')
            completed = runner.current_learning_iteration
            save(runner,output/'latest.pt',contract)
            if completed and completed != last_eval:
                evaluate_checkpoint(completed)
            if state['best']=='adapted_0000':
                copy_checkpoint(output/'adapted_0000.pt',output/'best.pt')
            status('finished',update=completed,physics=env.physics_audit.report())
    except PhysicalStop as exc:
        torch.save({**exc.evidence,'phase':state['phase'],'reason':str(exc)},output/'physical_stop.pt')
        if runner and runner.current_learning_iteration:
            save(runner,output/'latest.pt',contract)
        status('physical_stop',stopped_during=state['phase'],reason=str(exc))
    except TimeoutError as exc:
        status('budget_exhausted',stopped_during=state['phase'],reason=str(exc))
    except Exception as exc:
        status('error',stopped_during=state['phase'],reason=repr(exc))
        raise
    finally:
        assert digest(CHECKPOINT)==SHA256


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference-run',type=Path,help='Reuse a verified original-MXZ replay from an earlier run')
    args = parser.parse_args()
    output = (ROOT/args.output).resolve()
    if output==ROOT or not output.is_relative_to(ROOT):
        parser.error('Use a new run directory inside this experiment')
    output.mkdir(parents=True)
    run(output,(ROOT/args.reference_run).resolve() if args.reference_run else None)
