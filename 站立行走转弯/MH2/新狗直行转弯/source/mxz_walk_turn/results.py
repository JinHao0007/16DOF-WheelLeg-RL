"""Summarize MXZ transfer tests and render synchronized three-way replays."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'transfer_flat'))
from report import NAMES, fmt

LABELS = {**NAMES,'left08_start_stop':'站立→左转→停车','right08_start_stop':'站立→右转→停车'}
CLIPS = ('forward08','left08_start_stop','right08_start_stop','right_forward')


def load(folder,name):
    return json.loads((folder/name).read_text(encoding='utf-8'))


def videos(folder, best):
    tags = list(dict.fromkeys(('reference','adapted_0000',best)))
    paths = []
    ffmpeg = get_ffmpeg_exe()
    for mode in CLIPS:
        files = []
        for tag in tags:
            name = folder/f'{tag}_{mode}.mp4'
            if not name.exists():
                subprocess.run([sys.executable,'-B',str(ROOT/'play.py'),'--run',str(folder),
                                '--tag',tag,'--mode',mode,'--video'],check=True)
            files.extend(('-i',str(name)))
        scale = ''.join(f'[{i}:v]scale=640:360,setsar=1[v{i}];' for i in range(len(tags)))
        stack = ''.join(f'[v{i}]' for i in range(len(tags)))+f'hstack=inputs={len(tags)}:shortest=1'
        out = f'compare_{mode}.mp4'
        subprocess.run([ffmpeg,'-y','-v','error',*files,'-filter_complex',scale+stack,
                        '-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/out)],check=True)
        subprocess.run([ffmpeg,'-v','error','-xerror','-i',str(folder/out),'-f','null','-'],check=True)
        paths.append((mode,out))
    return paths


def durations_and_transients(folder, tag):
    """Summarize full transition windows as well as sustained support changes."""
    output={}
    for seed in (7521,7522):
        with np.load(folder/f'{tag}_{seed}.npz') as z:
            for i,name in enumerate(z['names'].tolist()):
                ids=slice(i*16,(i+1)*16)
                commands=z['command_values'][:,i*16]
                starts=z['command_frames']
                change=np.r_[True,(commands[1:]!=commands[:-1]).any(axis=1)]
                starts, commands=starts[change],commands[change]
                cases=output.setdefault(name,{'mae':[], 'release_and_return':[]})
                segment_mae=[]
                for start,end,command in zip(starts,np.r_[starts[1:],500],commands,strict=True):
                    segment_mae.append(np.mean(abs(z['velocity'][start:end,ids]-command),axis=(0,1)))
                    if abs(command[2])>=.1:
                        contact=z['wheels'][start+50:end,ids]
                        # Require at least three consecutive unloaded samples (60 ms)
                        # plus contact both before and after that interval.
                        unloaded=(~contact[:-2]) & (~contact[1:-1]) & (~contact[2:])
                        returned=(unloaded & (np.cumsum(contact,axis=0)[:-2]>0)
                                  & (np.cumsum(contact[::-1],axis=0)[::-1][2:]>0)).any(axis=0)
                        cases['release_and_return'].extend((returned.sum(1)>=2).tolist())
                cases['mae'].append(segment_mae)
    return {name:{'mae_full_segments': np.mean(row['mae'],axis=0).tolist(),
                  'episodes_two_wheels_release_return_60ms':sum(row['release_and_return']) if row['release_and_return'] else None}
            for name,row in output.items()}


def run(folder, render):
    state=load(folder,'state.json')
    calibration=load(folder,'calibration.json') if (folder/'calibration.json').exists() else None
    tags=['adapted_0000',*[p.stem for p in sorted(folder.glob('model_????.json'))]]
    reports={tag:load(folder,tag+'.json') for tag in tags if (folder/(tag+'.json')).exists()}
    best=state.get('best')
    ready=best or ('adapted_0000' if reports.get('adapted_0000',{}).get('safe') else None)
    lines=['# 新版 16DOG 的 MXZ 平地混合控制', '',
           f"PPO 已完成 {state['update']} 次更新。状态 `{state['phase']}`。"
           f"正式验收{'通过' if state['accepted'] else '尚未通过'}。 [运行状态](state.json)", '',
           '直行和倒车使用固定 45°／90° 腿目标和轮速前馈。原地转时轮速目标保持为零，由 MXZ 转向网络控制腿。转后用 0.3 秒恢复参考腿姿，同时逐渐放开轮速。', '']
    if calibration:
        gains='、'.join(f"{x['selected']['speed']:+.1f} m/s ×{x['selected']['gain']:.2f}" for x in calibration['feedforward'])
        lines += [f"新版 4 秒站姿末段四轮均有地面支撑，稳态机身高度 {calibration['stand_height_m']:.4f} m。"
                  f"轮速补偿取 {gains}。 [站姿和轮速标定](calibration.json)", '']
    if (folder/'contract.json').exists():
        lines += ['参考来源为 `7f97d153240c22f796c80421e77bf0a86dc0e6f2` 的 `model_1795.pt`。'
                  '新版按关节名映射，Actor 53、Critic 60、动作 16。 [训练配置](contract.json) · [映射表](mapping.json)', '']
    if (folder/'smoke.json').exists():
        lines += ['两次 PPO 冒烟通过，保存重载后 Actor 和 Critic 的输出逐值一致。 [冒烟验证](smoke.json)', '']
    lines += ['13 个场景各跑 32 回合。表格为每段前后／横向／偏航速度平均绝对误差。'
              '稳态误差扣除段首 1 秒，收腿计时从指令切换当刻开始。下方另列包含起步与切换瞬态的平均误差。', '']
    if reports:
        lines += ['|场景|'+'|'.join(reports)+'|', '|---|'+'---|'*len(reports)]
        for name in LABELS:
            if any(name in r['modes'] for r in reports.values()):
                lines.append(f'|{LABELS[name]}|'+'|'.join(fmt(r['modes'].get(name)) for r in reports.values())+'|')
        lines += ['', '|权重|完成回合|摔倒|实际越限回合|最大越限 rad|左右减抖|总体通过|', '|---|---:|---:|---:|---:|---|---|']
        for tag,report in reports.items():
            cases=[case for entries in report['episodes'].values() for case in entries]
            reduction=report.get('reduction',{})
            delta='／'.join(f'{v:.1%}' if v is not None else '未测' for v in reduction.values()) or '未测'
            lines.append(f"|{tag}|{sum(r['complete'] for r in cases)}/{len(cases)}|{sum(r['fall'] for r in cases)}|"
                         f"{sum(r['penetration_rad']>0 for r in cases)}|{max(r['penetration_rad'] for r in cases):.6f}|{delta}|"
                         f"{'通过' if report.get('accepted') else '待改善'}|")
    if ready and ready in reports:
        chosen=reports[ready]
        lines += ['',f'选中 `{ready}`。 [逐回合验收]({ready}.json)', '',
                  '|场景|直行或停车腿角误差 P95（°）|转向轮目标峰值（rad/s）|至少两轮卸载 60 ms 后再接触的回合|含瞬态分段速度误差|',
                  '|---|---:|---:|---:|---|']
        transients=durations_and_transients(folder,ready)
        (folder/'transients.json').write_text(json.dumps(transients,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        for name,row in chosen['posture'].items():
            p95='—' if row['stance_p95_deg'] is None else f"{row['stance_p95_deg']:.2f}"
            max_target='—' if row['wheel_target_peak_turn_rad_s'] is None else f"{row['wheel_target_peak_turn_rad_s']:.3f}"
            step=transients[name]['episodes_two_wheels_release_return_60ms']
            error=' → '.join('/'.join(f'{v:.3f}' for v in x) for x in transients[name]['mae_full_segments'])
            lines.append(f"|{LABELS.get(name,name)}|{p95}|{max_target}|{str(step)+'/32' if step is not None else '—'}|{error}|")
        if (folder/'best.pt').exists():
            lines += ['', '[最佳权重](best.pt)']
        elif (folder/(ready+'.pt')).exists():
            lines += ['', f'[所选权重]({ready}.pt)']
    if render and ready:
        replay_tag = ready
        if ready == 'adapted_0000':
            replay_tag = next((tag for tag in reversed(reports) if tag.startswith('model_') and reports[tag]['safe']),ready)
        lines += ['', '回放从左到右为原版 MXZ、新版直接迁移、重训对照。相机角度和播放速度一致。'
                  '起停场景第 2 秒开始转向，第 7 秒停车。右转接前进在第 5 秒切换。', '']
        for mode,path in videos(folder,replay_tag):
            lines.append(f'- [{LABELS[mode]}对照]({path})')
    if (folder/'physical_stop.pt').exists():
        lines += ['', '[物理停止现场](physical_stop.pt)']
    lines.append('')
    markdown='\n'.join(lines)
    for path in re.findall(r'\]\(([^)]+)\)',markdown):
        assert (folder/path).exists(),path
    (folder/'REPORT.md').write_text(markdown,encoding='utf-8')
    print(folder/'REPORT.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--videos',action='store_true')
    args=parser.parse_args()
    folder=(ROOT/args.run).resolve()
    assert folder.is_relative_to(ROOT)
    run(folder,args.videos)
