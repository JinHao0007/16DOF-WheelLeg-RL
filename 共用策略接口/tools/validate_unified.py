"""Check/example viewer for U-346-v1 and A-16-v1; never trains a policy."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))  # Existing dependency-free perception reference.
import numpy as np
import torch
import mujoco
from wheelleg_unified.spec import get_obs_spec,get_action_spec,get_robot_spec,JOINTS,WHEELS,BOUNDS,REFERENCE,checkpoint_metadata
from wheelleg_unified import validate_observation_contract
from wheelleg_unified.examples import make_example,register_examples
from wheelleg_unified.encoding import height_numpy,height_torch,obstacle_numpy,obstacle_torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def physics_check(env):
    m=env.sim.mj_model
    asset=env.scene['robot']
    assert m.nu==16, m.nu
    expected=get_robot_spec()
    records=[]
    for name in JOINTS+WHEELS:
        jid=m.joint('robot/'+name).id
        aids=np.flatnonzero(m.actuator_trnid[:,0]==jid)
        assert len(aids)==1
        aid=int(aids[0])
        torque=60 if 'calf' in name else 15 if 'wheel' in name else 40
        assert m.actuator_forcelimited[aid]
        np.testing.assert_allclose(m.actuator_forcerange[aid],[-torque,torque])
        kp,kd=(150.,3.5) if 'calf' in name else (80.,3.5)
        if 'wheel' not in name:
            idx=JOINTS.index(name)
            np.testing.assert_allclose(m.jnt_range[jid],BOUNDS[idx])
            assert m.actuator_ctrllimited[aid]
            np.testing.assert_allclose(m.actuator_ctrlrange[aid],BOUNDS[idx])
            np.testing.assert_allclose(m.actuator_gainprm[aid,0],kp)
            np.testing.assert_allclose(m.actuator_biasprm[aid,2],-kd)
        else:
            np.testing.assert_allclose(m.actuator_gainprm[aid,0],1.)
        records.append({'joint':name,'actuator':aid,'effort_nm':torque})
    # world and terrain carry no mass; model mass is exactly the robot mass.
    np.testing.assert_allclose(m.body_mass.sum(),expected['mass_kg'],atol=1e-5)
    leg_ids=asset.find_joints(JOINTS,preserve_order=True)[0]
    np.testing.assert_allclose(asset.data.default_joint_pos[0,leg_ids].cpu(),REFERENCE,atol=1e-6)
    return {'actuators':records,'mass_kg':float(m.body_mass.sum())}


def parity(device):
    rng=np.random.default_rng(251129)
    h=rng.uniform(-.8,1.8,(8,13,21)).astype(np.float32)
    valid=rng.random(h.shape)>.2
    w=rng.uniform(-.4,.4,(8,4,2)).astype(np.float32)
    t=torch.tensor(h,device=device)
    v=torch.tensor(valid,device=device)
    np.testing.assert_allclose(height_numpy(h,valid),height_torch(t,v).cpu(),atol=1e-6)
    np.testing.assert_allclose(obstacle_numpy(h,valid,w),obstacle_torch(t,v,torch.tensor(w,device=device)).cpu(),atol=1e-6)
    return 'CPU NumPy / '+device+' Torch parity passed'


@torch.inference_mode()
def check(kind,args):
    cfg=make_example(kind,args.num_envs,args.training)
    cuda=args.device.startswith('cuda')
    free_before,total_memory=torch.cuda.mem_get_info() if cuda else (None,None)
    env=ManagerBasedRlEnv(cfg,device=args.device)
    try:
        env.reset(seed=42)
        report=validate_observation_contract(env)
        report['physics']=physics_check(env)
        p=env.scene['unified_perception']
        term=env.action_manager._terms['unified']
        obs=env.get_observations()
        first=obs['actor'].clone()
        samples=p.samples.clone()
        repeated=env.get_observations()
        torch.testing.assert_close(first,repeated['actor'],rtol=0,atol=0)
        assert torch.equal(samples,p.samples)
        baseline_samples=p.samples.clone()
        held=None
        max_penetration=0.
        fails=0
        env.command_manager.get_term('twist')._resample_command=lambda ids:None
        started=time.perf_counter()
        torch.cuda.reset_peak_memory_stats() if args.device.startswith('cuda') else None
        for i in range(args.steps):
            # Zero policy action is the REFERENCE target, not a trained policy.
            actions=torch.zeros(env.num_envs,16,device=env.device)
            if i==1: actions[:,12:]=.02  # Observable ordering/previous-action probe.
            obs,reward,terminated,truncated,extra=env.step(actions)
            # Each non-reset environment acquires at exactly control steps
            # 5,10,...; repeated actor/critic reads must not advance the clock.
            expected_samples=baseline_samples+(i+1)//5
            assert torch.equal(p.samples,expected_samples), (i,p.samples,expected_samples)
            if held is not None and (i+1)%5:
                torch.testing.assert_close(obs['actor'][:,53:326],held,rtol=0,atol=0)
            held=obs['actor'][:,53:326].clone()
            saved=obs['actor'].clone()
            torch.testing.assert_close(env.get_observations()['actor'],saved,rtol=0,atol=0)
            torch.testing.assert_close(obs['actor'][:,37:53],actions)
            assert torch.isfinite(obs['actor']).all() and torch.isfinite(env.sim.data.qpos).all()
            target=term.processor.target
            assert (target>=term.processor.bounds[:,0]-1e-6).all() and (target<=term.processor.bounds[:,1]+1e-6).all()
            q=env.scene['robot'].data.joint_pos[:,term.legs]
            violation=torch.maximum((term.processor.bounds[:12,0]-q).clamp_min(0),(q-term.processor.bounds[:12,1]).clamp_min(0)).max()
            max_penetration=max(max_penetration,float(violation))
            fails+=int(terminated.sum())
        if args.device.startswith('cuda'): torch.cuda.synchronize()
        elapsed=time.perf_counter()-started
        free_after=torch.cuda.mem_get_info()[0] if cuda else None
        report.update(kind=kind,num_envs=env.num_envs,control_steps=args.steps,wall_seconds=elapsed,
            env_steps_per_second=env.num_envs*args.steps/max(elapsed,1e-6),
            peak_torch_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if args.device.startswith('cuda') else None,
            peak_torch_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if args.device.startswith('cuda') else None,
            device_total_mib=total_memory/2**20 if cuda else None,
            device_used_mib=(total_memory-free_after)/2**20 if cuda else None,
            device_free_delta_mib=(free_before-free_after)/2**20 if cuda else None,
            note='Device-wide usage includes Warp/render allocations and unrelated desktop GPU use; Torch peaks cover only its allocator',
            max_actual_limit_penetration_rad=max_penetration,terminations=fails,
            ray_acquisition_launches=p.acquisition_launches,samples_per_env=p.samples.cpu().tolist(),
            contact_mean=obs['actor'][:,326:330].mean(0).cpu().tolist(),
            upward_force_mean_n=(-env.scene['unified_contact'].data.force.mean(0)).cpu().tolist(),
            overhead_range=[float(obs['actor'][:,342:].min()),float(obs['actor'][:,342:].max())])
        if kind=='flat' and args.steps>=50:
            assert (obs['actor'][:,326:330]>.5).all(), 'Settled wheels should have upward support'
        report['sampling_10hz_verified']=True
        report['repeated_read_snapshot_verified']=True
        report['actuator_routing']=routing_check(env)
        # Reset one environment without changing peers' cached frame or noise.
        if env.num_envs>1:
            saved_height=p.data['height_scan'][1:].clone()
            saved_samples=p.samples[1:].clone()
            env.reset(env_ids=torch.tensor([0],device=env.device))
            env.get_observations()
            torch.testing.assert_close(p.data['height_scan'][1:],saved_height,rtol=0,atol=0)
            assert torch.equal(p.samples[1:],saved_samples)
            report['partial_reset_isolation']=True
        if not args.training:
            report['ray_geometry_probe']=ray_probe(env,kind)
        return report
    finally: env.close()


def routing_check(env):
    """Validate single-joint commands reach the matching compiled actuator."""
    term=env.action_manager._terms['unified']
    processor=term.processor
    saved_delay=processor.delay.clone()
    processor.delay.zero_()
    model=env.sim.mj_model
    for j,name in enumerate(JOINTS+WHEELS):
        processor.reset()
        processor.delay.zero_()
        action=torch.zeros(env.num_envs,16,device=env.device)
        action[:,j]=.1
        env.action_manager.process_action(action)
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        ctrl=env.sim.data.ctrl
        for k,other in enumerate(JOINTS+WHEELS):
            jid=model.joint('robot/'+other).id
            aid=int(np.flatnonzero(model.actuator_trnid[:,0]==jid)[0])
            target=processor.target[:,k]
            torch.testing.assert_close(ctrl[:,aid],target)
        delta=processor.target-processor.reference
        assert (delta[:,j].abs()>1e-7).all()
        assert not torch.cat((delta[:,:j],delta[:,j+1:]),-1).any()
    processor.reset()
    processor.delay.copy_(saved_delay)
    return '16 named joint pulses matched compiled actuator controls'


def ray_probe(env,kind):
    """Compare actual GPU rays with CPU MuJoCo at an obstacle-sensitive pose."""
    asset=env.scene['robot']
    root=torch.cat((asset.data.root_link_pos_w,asset.data.root_link_quat_w,
                    asset.data.root_link_lin_vel_w,asset.data.root_link_ang_vel_w),-1).clone()
    root[:,3:7]=torch.tensor([1.,0.,0.,0.],device=env.device)
    root[:,7:]=0
    root[:,:3]=env.scene.env_origins+torch.tensor([0.,0.,.3362],device=env.device)
    if kind=='wall':
        # An 8cm-thick wall can lie exactly between the 8cm grid samples.
        # Offset the probe by 2cm to test the measured surface, not floating
        # point inclusion of a sample lying exactly on a box edge.
        root[:,0]+=.02
    asset.write_root_state_to_sim(root)
    env.scene.write_data_to_sim()
    env.sim.forward()
    p=env.scene['unified_perception']
    if kind=='lowbar':
        # Source origin is one metre before the near transverse beam.
        # Position an actual front wheel under the beam; do not guess its
        # world x from nominal leg angles after the settling simulation.
        front_x=asset.data.body_link_pos_w[:,p.wheel_ids[0],0].clone()
        root[:,0]+=(env.scene.env_origins[:,0]+1.)-front_x
        asset.write_root_state_to_sim(root)
        env.scene.write_data_to_sim()
        env.sim.forward()
    p.reset()
    data=p.data
    cpu=mujoco.MjData(env.sim.mj_model)
    cpu.qpos[:]=env.sim.data.qpos[0].cpu().numpy()
    cpu.qvel[:]=env.sim.data.qvel[0].cpu().numpy()
    mujoco.mj_forward(env.sim.mj_model,cpu)
    errors=[]
    mask=np.array([1,0,0,0,0,0],dtype=np.uint8)
    for sensor in p.scans:
        origins=sensor._cached_world_origins[0].cpu().numpy()
        directions=sensor._cached_world_rays[0].cpu().numpy()
        expected=[]
        gid=np.zeros(1,dtype=np.int32)
        for origin,direction in zip(origins,directions):
            distance=mujoco.mj_ray(env.sim.mj_model,cpu,origin.astype(np.float64),direction.astype(np.float64),mask,True,-1,gid)
            expected.append(distance if 0<=distance<=sensor.cfg.max_distance else -1.)
            if gid[0]>=0: assert not env.sim.mj_model.geom(int(gid[0])).name.startswith('robot/')
        gpu=sensor.data.distances[0].cpu().numpy()
        np.testing.assert_allclose(gpu,expected,atol=2e-4,rtol=1e-4)
        errors.append(float(np.max(np.abs(gpu-np.asarray(expected)))))
    if kind=='wall':
        assert (data['height_scan'][0]<.15).any(), 'Must see the 30cm wall in the map'
        assert (data['wheel_obstacle_geom'][0].reshape(4,3)[:,2]>.3).any(), 'Wall rise missing'
    if kind=='lowbar':
        assert (data['overhead_clearance'][0]<.4).any(), 'Must see lowbar overhead'
    if kind=='flat':
        assert (data['overhead_clearance']==1).all(), 'Robot self geometry must not block upward rays'
    return {'cpu_gpu_ray_max_error_m':errors,'self_geometry_excluded':True,
            'overhead_min':float(data['overhead_clearance'].min()),'height_min':float(data['height_scan'].min())}


def checkpoint_check(args):
    from mjlab.rl import RslRlVecEnvWrapper
    from wheelleg_unified.checkpoints import UnifiedRunner,validate_checkpoint
    from wheelleg_unified.mxz.config.rl_cfg import walk_turn_ppo_runner_cfg
    env=ManagerBasedRlEnv(make_example('flat',2,False),device=args.device)
    wrapped=RslRlVecEnvWrapper(env)
    path=ROOT/'logs/unified/validation_random_network.pt'
    try:
        agent=walk_turn_ppo_runner_cfg()
        agent.upload_model=False
        runner=UnifiedRunner(wrapped,asdict(agent),device=args.device)
        wrapped.clip_actions=1.
        try: UnifiedRunner(wrapped,asdict(agent),device=args.device)
        except ValueError: pass
        else: raise AssertionError('Forbidden extra global action clip accepted')
        wrapped.clip_actions=None
        runner.save(str(path))
        before=runner.get_inference_policy()(wrapped.get_observations()).clone()
        runner.load(str(path),map_location=args.device)
        after=runner.get_inference_policy()(wrapped.get_observations())
        torch.testing.assert_close(before,after)
        data=torch.load(path,map_location='cpu',weights_only=False)
        data['extras']['actor_dim']=53
        try: validate_checkpoint(data)
        except ValueError: pass
        else: raise AssertionError('Mismatch accepted')
        legacy=torch.load(ROOT/'checkpoints/mxz_robust/final_500_500_plane_eval/turn.pt',map_location='cpu',weights_only=False)
        try: validate_checkpoint(legacy)
        except ValueError: pass
        else: raise AssertionError('Legacy checkpoint accepted')
        return {'roundtrip':True,'wrong_metadata_rejected':True,'legacy53_rejected':True,
                'global_wrapper_action_clip_rejected':True,
                'checkpoint':str(path),'note':'Random untrained network, not a trained locomotion model'}
    finally: env.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task',choices=['all','flat','wall','lowbar'],default='all')
    ap.add_argument('--num-envs',type=int,default=4)
    ap.add_argument('--steps',type=int,default=100)
    ap.add_argument('--training',action='store_true')
    ap.add_argument('--checkpoint-check',action='store_true')
    ap.add_argument('--viewer',action='store_true')
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--output',default='logs/unified/validation.json')
    args=ap.parse_args()
    path=(ROOT/args.output).resolve()
    if not path.is_relative_to(ROOT): raise ValueError('Output must stay in project')
    configure_torch_backends()
    register_examples()
    if args.viewer:
        if args.task=='all': args.task='flat'
        from mjlab.viewer import NativeMujocoViewer
        from mjlab.rl import RslRlVecEnvWrapper
        env=ManagerBasedRlEnv(make_example(args.task,1,False),device=args.device)
        wrapped=RslRlVecEnvWrapper(env)
        try:
            print('Interface demo: ZERO action / reference PD; no trained U-346 policy loaded.',flush=True)
            NativeMujocoViewer(wrapped,lambda obs:torch.zeros(1,16,device=env.device)).run(num_steps=args.steps or None)
        finally: env.close()
        return
    report={'metadata':checkpoint_metadata(),'parity':parity(args.device),'examples':[]}
    for kind in (('flat','wall','lowbar') if args.task=='all' else [args.task]):
        result=check(kind,args)
        report['examples'].append(result)
        write(path,report)
        print(json.dumps(result,ensure_ascii=False),flush=True)
    if args.checkpoint_check: report['checkpoint']=checkpoint_check(args)
    write(path,report)
    write(ROOT/'docs/contracts/U-346-v1.json',get_obs_spec())
    write(ROOT/'docs/contracts/A-16-v1.json',get_action_spec())
    write(ROOT/'docs/contracts/MXZ-robot-v1.json',get_robot_spec())
    print('VALIDATION PASSED',path,flush=True)


if __name__=='__main__': main()
