"""Collect actual validation, document provenance and seal the additive release."""
from pathlib import Path
import csv
import hashlib
import importlib.metadata
import json
import shutil
import sys
import torch
import mjlab
import wheelleg_unified
import wheelleg_motor_load_v2
from wheelleg_motor_load_v2.spec import get_obs_spec,get_action_spec,get_robot_spec,checkpoint_metadata

ROOT=Path(__file__).resolve().parents[1]
if ROOT.name!='电机反馈370_v2':raise ValueError('Run the copy inside the standalone delivery')
RESULTS=ROOT/'results'
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
smoke=json.loads((ROOT/'logs/delivery_smoke_v2/result.json').read_text(encoding='utf-8'))
probe=json.loads((ROOT/'logs/delivery_probe_v1/result.json').read_text(encoding='utf-8'))
if not smoke.get('passed'):raise ValueError('Smoke incomplete')
if any('physical_abort' in s or s['max_penetration_rad']>.01 for s in probe['scenes']):raise ValueError('Physics probe failed')
if any(s['steps_executed']!=400 for s in probe['scenes']):raise ValueError('Incomplete eight-second probe')
if probe['scenes'][0]['blocked_frames'] or not probe['scenes'][1]['overlap_frames']:
    raise ValueError('Flat/blocked-wheel diagnostic not demonstrated')
for module in (mjlab,wheelleg_unified,wheelleg_motor_load_v2):
    if not Path(module.__file__).resolve().is_relative_to(ROOT):raise ValueError('Dependency escaped standalone package: '+module.__name__)
for name,value in [('U-370-Load-v2',get_obs_spec()),('A-16-v2',get_action_spec()),('MXZ-60-19-v1',get_robot_spec())]:
    write(ROOT/'docs/contracts'/f'{name}.json',value)
write(RESULTS/'smoke.json',smoke);write(RESULTS/'physics_probe.json',probe)
for name in ('flat.csv','wall12cm.csv'):shutil.copy2(ROOT/'logs/delivery_probe_v1'/name,RESULTS/name)
for name in ('flat_interface_only.pt','wall3cm_interface_only.pt'):
    shutil.copy2(ROOT/'logs/delivery_smoke_v2'/name,RESULTS/name)
versions={}
for name in ('torch','mujoco','mujoco-warp','warp-lang','rsl-rl-lib','numpy','tensordict','matplotlib'):
    versions[name]=importlib.metadata.version(name)
write(RESULTS/'runtime.json',{'python':sys.version,'dependencies':versions,'cuda':torch.version.cuda,
    'gpu':torch.cuda.get_device_name(0),'standalone_import_origins':{
        m.__name__:str(Path(m.__file__).resolve().relative_to(ROOT)).replace('\\','/')
        for m in (mjlab,wheelleg_unified,wheelleg_motor_load_v2)},
    'setup_env_download_retested':False,'note':'Validated with existing compatible interpreter; package modules and mjlab imported from delivery.'})

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,3,figsize=(13,6),sharex=True)
for row,label in enumerate(('flat','wall12cm')):
    with (RESULTS/f'{label}.csv').open(encoding='utf-8') as f:records=list(csv.DictReader(f))
    records=[r for r in records if r['env']=='0' and r['wheel']=='FR_wheel_joint']
    t=[float(r['t_s']) for r in records]
    axes[row,0].plot(t,[float(r['target_rad_s']) for r in records],label='applied target')
    axes[row,0].plot(t,[float(r['speed_rad_s']) for r in records],label='measured speed')
    axes[row,1].plot(t,[float(r['actuator_torque_nm']) for r in records],label='actuator Nm')
    axes[row,1].plot(t,[float(r['filtered_torque_nm']) for r in records],label='filtered Nm')
    axes[row,2].plot(t,[int(r['suspected_blockage']) for r in records],label='suspected blockage')
    axes[row,2].plot(t,[int(r['near_wall_contact_proxy']) for r in records],label='contact proxy',alpha=.7)
    axes[row,0].set_ylabel(label)
for ax in axes.flat:ax.grid(alpha=.25);ax.legend(fontsize=7);ax.set_xlabel('seconds')
fig.tight_layout();fig.savefig(RESULTS/'motor_load_probe.png',dpi=150);plt.close(fig)

report=f'''# 60/19Nm v2接口验收

本包交付U-370-Load-v2 / A-16-v2 / MXZ-60-19-v1，actor370、critic373、动作16。
已完成34项单元/旧接口回归（含CPU/GPU一致性）、平地及3cm墙各4环境40步+2次PPO更新、严格保存恢复和错误契约/形状拒绝。
编译后的16个执行器逐一核对60/19Nm、关节限位、增益、控制周期。smoke实际最大关节限位穿透分别为{[r['max_penetration_rad'] for r in smoke['examples']]}rad。

4环境各8秒固定轮速短测（计数单位为“轮×控制步”，不是独立回合成功率）：
{json.dumps(probe['scenes'],ensure_ascii=False,indent=2)}

接触代理定义为接近墙面且轮-地形水平合力>10N，仅用于离线对照，不能当作墙面真值分类准确率。
受阻信号不是独立触觉，可能在坡面/制动时触发，也可能在轮子空转碰墙时漏报；整机被挡住时后轮也可触发。
本短测没有覆盖摩擦/坡度/载荷变化，不代表实机可靠性。力矩上限是用户确认的关节输出端最大值，连续额定值未核对。

results中的pt只经2次接口更新，明确interface_smoke_only、trained_lift_policy=false，不能作为已训练抬腿或过墙成果。
当前诊断任务没有抬腿奖励或墙体成功事件，后腿合法滑擦与新奖励另行验证。旧参数下的成绩不归入新配置。
所有源模块从独立交付目录导入；采用现有兼容解释器验证，未重新下载整套CUDA依赖。
逐项覆盖检查通过不意味着软件绝无错误。
'''
(ROOT/'docs/VALIDATION.md').write_text(report,encoding='utf-8')
write(RESULTS/'release_identity.json',{'contract':checkpoint_metadata(),'trained_lift_policy':False,
    'network_hidden_dims':[512,256,128],'unit_tests':34,'source_state':'published files identified by MANIFEST.json SHA256',
    'historical_base_commit':'ecac0309908c914e7fc90e057d2d01ffdc398fb8'})
files=[]
for path in sorted(ROOT.rglob('*')):
    relative=path.relative_to(ROOT)
    if not path.is_file() or any(p in ('.cache','.venv','logs','__pycache__') for p in relative.parts) or path.name=='MANIFEST.json':continue
    content=path.read_bytes()
    files.append({'path':relative.as_posix(),'size_bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()})
write(ROOT/'MANIFEST.json',{'obs_spec_id':'U-370-Load-v2','action_spec_id':'A-16-v2',
    'robot_spec_id':'MXZ-60-19-v1','files':files})
print('SEALED',len(files),'files')
