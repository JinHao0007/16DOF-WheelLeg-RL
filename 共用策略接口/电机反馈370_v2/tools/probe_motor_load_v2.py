"""Bounded physics telemetry, no policy training or learned-lift claim."""
import argparse
import csv
import json
from pathlib import Path
import torch
from mjlab.envs import ManagerBasedRlEnv
from wheelleg_unified.spec import ROOT, WHEELS

from wheelleg_motor_load_v2.tasks import DiagnosticWrapper
from wheelleg_motor_load_v2.tasks import make_task as make_motor_load_task

p=argparse.ArgumentParser()
p.add_argument('--output',required=True)
p.add_argument('--steps',type=int,default=400)
a=p.parse_args()
if not 1<=a.steps<=400:p.error('At most 8 simulated seconds per scene')
out=(ROOT/Path(a.output)).resolve()
if not out.is_relative_to(ROOT):raise ValueError('Output must remain inside project')
out.mkdir(parents=True,exist_ok=False)
report={'policy_training':False,'learned_lift':False,'scenes':[],
        'purpose':'Reference legs + fixed wheel target. Probe detector signal, not obstacle capability.',
        'contact_proxy':'Near wall and horizontal wheel-terrain force >10N; diagnostic proxy only, not wall identity.'}
for label,height in (('flat',0.),('wall12cm',.12)):
    wrapped=None;rows=[];summary={'scene':label,'height_m':height,'blocked_frames':0,
        'near_wall_contact_proxy_frames':0,'overlap_frames':0,'max_penetration_rad':0.,'terminals':[]}
    try:
        env=ManagerBasedRlEnv(make_motor_load_task(height,4,False,73),device='cuda:0')
        wrapped=DiagnosticWrapper(env)
        asset=env.scene['robot'];wheel_ids=asset.find_joints(WHEELS,preserve_order=True)[0]
        body_ids=asset.find_bodies(tuple(n.replace('_joint','_Link') for n in WHEELS),preserve_order=True)[0]
        contact=env.scene['unified_contact']
        contact_names=[n.rsplit('/',1)[-1] for n in contact.primary_names]
        contact_ids=[contact_names.index(n.replace('_joint','_Link')) for n in WHEELS]
        state=env._motor_load_observation_state
        ended=torch.zeros(4,device=env.device,dtype=torch.bool)
        for step in range(a.steps):

            action=torch.zeros(4,16,device=env.device)
            action[:,12:]=.35*min(1.,max(0.,(step-25)/25))
            obs,reward,done,extras=wrapped.step(action)
            d=env._load_v2_audit.last
            d={**d,'wheels':asset.data.body_link_pos_w[:,body_ids]-env.scene.env_origins[:,None,:]}
            summary['max_penetration_rad']=max(summary['max_penetration_rad'],float(d['penetration'].max()))
            #Terminal diagnostics were captured BEFORE reset; live sensors after reset
            #must not be paired with the terminal geometry.
            valid=~ended&~done.bool()
            torque=asset.data.qfrc_actuator[:,state.ids][:,12:]
            speed=asset.data.joint_vel[:,wheel_ids]
            force=-env.scene['unified_contact'].data.force[:,contact_ids,:]
            blocked=state.encoder.blocked
            wheel_x=d['wheels'][:,:,0]
            near=(wheel_x-.76).abs()<.10
            contact_proxy=near&(force[:,:,:2].norm(dim=2)>10)&(height>0)
            summary['blocked_frames']+=int((blocked&valid[:,None]).sum())
            summary['near_wall_contact_proxy_frames']+=int((contact_proxy&valid[:,None]).sum())
            summary['overlap_frames']+=int((blocked&contact_proxy&valid[:,None]).sum())
            for i in valid.nonzero(as_tuple=False).flatten().tolist():
                for j,name in enumerate(WHEELS):
                    rows.append({'step':step+1,'t_s':(step+1)*.02,'env':i,'wheel':name,
                        'x_m':float(wheel_x[i,j]),'height_m':float(d['wheels'][i,j,2]),
                        'target_rad_s':float(d['target'][i,12+j]),'speed_rad_s':float(speed[i,j]),
                        'actuator_torque_nm':float(torque[i,j]),'filtered_torque_nm':float(state.encoder.torque[i,12+j]),
                        'suspected_blockage':int(blocked[i,j]),'horizontal_contact_force_n':float(force[i,j,:2].norm()),
                        'near_wall_contact_proxy':int(contact_proxy[i,j])})
            for i in (done.bool()&~ended).nonzero(as_tuple=False).flatten().tolist():
                summary['terminals'].append({'env':i,'step':step+1,'failed':bool(done[i]),
                    'body_hit':bool(env.termination_manager.get_term('base_ground_contact')[i]),'success':False})
            ended|=done.bool()
            if ended.all():break
        summary['steps_executed']=step+1
    except RuntimeError as error:
        summary['physical_abort']=str(error)
        torch.save(getattr(error,'diagnostic',{}),out/f'{label}_failure.pt')
    finally:
        if wrapped is not None:wrapped.close()
        if rows:
            with (out/f'{label}.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        report['scenes'].append(summary)
        (out/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        torch.cuda.empty_cache()
print(json.dumps(report,ensure_ascii=False,indent=2))