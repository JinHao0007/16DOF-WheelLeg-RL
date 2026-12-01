"""U-370-Load-v2 contracts and bounded integration checks, NOT a trained policy."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import torch
from mjlab.envs import ManagerBasedRlEnv
from wheelleg_unified.spec import ROOT,get_obs_spec
from wheelleg_motor_load_v2.tasks import DiagnosticWrapper,agent_config,make_task
from wheelleg_unified.examples import make_example
from wheelleg_unified.checkpoints import UnifiedRunner
from mjlab.rl import RslRlVecEnvWrapper
from wheelleg_unified.checkpoints import validate_checkpoint as validate_legacy_checkpoint
from wheelleg_motor_load_v2.spec import get_motor_load_obs_spec
from wheelleg_motor_load_v2.checkpoints import MotorLoadRunner,validate_checkpoint
from wheelleg_motor_load_v2.observations import validate_motor_load_contract
from wheelleg_motor_load_v2.tasks import make_task as make_motor_load_task

p=argparse.ArgumentParser();p.add_argument('mode',choices=('contracts','smoke'))
p.add_argument('--output',default='logs/motor_load_v2/smoke_v1');p.add_argument('--num-envs',type=int,default=4)
p.add_argument('--steps',type=int,default=40);p.add_argument('--ppo-updates',type=int,default=2)
p.add_argument('--device',default='cuda:0');a=p.parse_args()
if not(2<=a.num_envs<=16 and 1<=a.steps<=200 and 0<=a.ppo_updates<=2):p.error('Bounded interface check only:2..16 envs,1..200 steps,0..2 PPO updates')
out=Path(a.output);out=(ROOT/out).resolve() if not out.is_absolute() else out.resolve()
if not out.is_relative_to(ROOT):raise ValueError('All outputs must stay in F project')
out.mkdir(parents=True,exist_ok=False)
def write(name,value):(out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
write('U-370-Load-v2.json',get_motor_load_obs_spec())
if a.mode=='contracts':
    print('MOTOR_LOAD_CONTRACT '+str(out));raise SystemExit
#Use the same precision as current standalone training CLI.
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
report={'trained_lift_policy':False,'examples':[],'old_obs_hash':get_obs_spec()['hash']}
for label,height in (('flat',0.),('wall3cm',.03)):
    env=wrapped=None;start=time.monotonic()
    try:
        env=ManagerBasedRlEnv(make_motor_load_task(height,a.num_envs,True,42),device=a.device)
        wrapped=DiagnosticWrapper(env)
        config=agent_config();config.actor.distribution_cfg['init_std']=.05
        runner=MotorLoadRunner(wrapped,asdict(config),device=a.device)
        for index in range(a.steps):
            submitted=torch.zeros(a.num_envs,16,device=a.device)
            submitted[:,index%16]=.001
            sample,_,done,_=wrapped.step(submitted)
            active=~done.bool()
            torch.testing.assert_close(sample['actor'][active,37:53],submitted[active],atol=0,rtol=0)
            applied=env.action_manager._terms['unified'].processor.target[:,12:]/20.
            torch.testing.assert_close(sample['actor'][active,362:366],applied[active],atol=0,rtol=0)
        contract=validate_motor_load_contract(env)
        snapshot=wrapped.get_observations()['actor'].clone()
        for _ in range(3):torch.testing.assert_close(wrapped.get_observations()['actor'],snapshot,atol=0,rtol=0)
        #Reset one environment and verify other detector histories/observations.
        state=env._motor_load_observation_state
        env.reset(env_ids=torch.tensor([0],device=a.device))
        state.compute()
        torch.testing.assert_close(state.actor[1:],snapshot[1:],atol=0,rtol=0)
        torch.testing.assert_close(state.actor[0,346:],torch.zeros(24,device=a.device),atol=0,rtol=0)
        obs=wrapped.get_observations();runner.alg.train_mode()
        for _ in range(a.ppo_updates):
            with torch.inference_mode():
                for _ in range(runner.cfg['num_steps_per_env']):
                    action=runner.alg.act(obs);obs,reward,done,extras=wrapped.step(action)
                    runner.alg.process_env_step(obs,reward,done,extras)
                runner.alg.compute_returns(obs)
            losses=runner.alg.update()
            if not all(torch.isfinite(torch.tensor(v)) for v in losses.values()):raise ValueError('Nonfinite PPO loss')
            runner.current_learning_iteration+=1
        checkpoint=out/f'{label}_interface_only.pt';runner.save(str(checkpoint),infos={'interface_smoke_only':True,'trained_lift_policy':False})
        obs=wrapped.get_observations()
        with torch.no_grad():before=runner.alg.actor(obs).clone()
        runner.load(str(checkpoint),map_location=a.device)
        with torch.no_grad():torch.testing.assert_close(before,runner.alg.actor(obs),atol=0,rtol=0)
        raw=torch.load(checkpoint,map_location='cpu',weights_only=False);validate_checkpoint(raw)
        for mutation in ('legacy','previous370','robot','shape','hash'):
            damaged={**raw,'extras':dict(raw['extras'])}
            if mutation=='legacy':damaged['extras']['OBS_SPEC_ID']='U-346-v1'
            elif mutation=='previous370':damaged['extras']['OBS_SPEC_ID']='U-370-Load-v1'
            elif mutation=='robot':damaged['extras']['robot_config_hash']='old-40-60-15'
            elif mutation=='hash':damaged['extras']['obs_contract_hash']='wrong'
            else:
                damaged['actor_state_dict']=dict(raw['actor_state_dict'])
                damaged['actor_state_dict']['mlp.0.weight']=torch.zeros(512,346)
            try:validate_checkpoint(damaged)
            except ValueError:pass
            else:raise AssertionError('Invalid checkpoint accepted')
        try:validate_legacy_checkpoint(raw)
        except ValueError:pass
        else:raise AssertionError('New checkpoint accepted by legacy loader')
        report['examples'].append({'task':label,'contract':contract,'zero_action_steps':a.steps,
            'ppo_updates':a.ppo_updates,'strict_roundtrip':True,'repeated_reads':True,'local_reset_isolation':True,
            'previous_action_and_applied_target_timing':True,'reset_additional_features_zero':True,
            'only_interface_check':True,'max_penetration_rad':float(env._load_v2_audit.max_penetration),
            'seconds':time.monotonic()-start})
    except Exception as error:
        if getattr(error,'diagnostic',None):torch.save(error.diagnostic,out/f'{label}_failure.pt')
        report['failure']=f'{type(error).__name__}:{error}';write('result.json',report);raise
    finally:
        if wrapped is not None:wrapped.close()
        if torch.cuda.is_available():torch.cuda.empty_cache()
#Original346 task still builds/steps/validates with its original runner.
env=wrapped=None
try:
    env=ManagerBasedRlEnv(make_example('flat',2,False,42),device=a.device)
    wrapped=RslRlVecEnvWrapper(env,clip_actions=None)
    runner=UnifiedRunner(wrapped,asdict(agent_config()),device=a.device)
    for _ in range(10):wrapped.step(torch.zeros(2,16,device=env.device))
    report['legacy346']={'actor_shape':list(wrapped.get_observations()['actor'].shape),
        'original_obs_hash':get_obs_spec()['hash'],'unchanged':get_obs_spec()['hash']==report['old_obs_hash']}
finally:
    if wrapped is not None:wrapped.close()
report['passed']=True;write('result.json',report)
print('MOTOR_LOAD_SMOKE_PASSED '+str(out),flush=True)
