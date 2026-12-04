"""Summarize measured transfer results, including partial or stopped runs."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
NAMES = {'stand':'站立', 'forward04':'前进 0.4', 'forward08':'前进 0.8', 'backward04':'后退 −0.4',
         'left08':'原地左转', 'right08':'原地右转', 'forward_stop':'前进→停车',
         'left_forward':'左转→前进', 'left_backward':'左转→后退',
         'right_forward':'右转→前进', 'right_backward':'右转→后退',
         'small_forward':'小幅前进', 'small_backward':'小幅后退', 'small_left':'小幅左转', 'small_right':'小幅右转'}
PHASE = {'physical_stop':'触发物理停止线', 'small_command_failed':'小指令未通过安全预检',
         'accepted':'通过正式验收', 'update_limit':'达到 500 次更新上限', 'budget_exhausted':'达到时间预算', 'error':'执行出错'}


def load(folder, name):
    path = folder / name
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def fmt(row):
    if row is None:
        return '未测'
    errors = ' → '.join('未测完' if v is None else '/'.join(f'{x:.3f}' for x in v) for v in row['mae'])
    recover = f" · 收腿 {row['recovered']}/{row['episodes']}" if row['recovered'] is not None else ''
    return errors + recover + (' · 通过' if row['passed'] else '')


def fault_details(folder):
    p = folder / 'physical_stop.pt'
    if not p.exists():
        return []
    evidence = torch.load(p, map_location='cpu', weights_only=True)
    path = folder / ('old_model.mjb' if evidence['phase']=='old_baseline_evaluation' else 'model.mjb')
    if 'qpos' not in evidence or not path.exists():
        return [f"保存的异常为 `{evidence['reason']}`。 [原始现场]({p.name})"]
    model = mj.MjModel.from_binary_path(str(path))
    worst = float(evidence['penetration_rad'].max())
    if worst <= 0.:
        return [f"停止阶段 `{evidence['phase']}`，记录的最大关节越限为 {worst:.6f} rad。 [原始现场]({p.name})"]
    i = int(evidence['penetration_rad'].argmax())
    qpos = evidence['qpos'][i].numpy()
    joints = [model.joint(j) for j in range(1, model.njnt) if model.joint(j).limited[0]]
    def over(joint):
        q = qpos[int(joint.qposadr[0])]
        return max(joint.range[0]-q, q-joint.range[1])
    joint = max(joints, key=over)
    actuator = model.actuator(joint.name+'_ctrl')
    q = qpos[int(joint.qposadr[0])]
    target = float(evidence['ctrl'][i, actuator.id])
    env = int(evidence['env_ids'][i])
    command = evidence['command'][i].tolist()
    detail = f'{joint.name} 在环境 {env} 的实际角为 {q:.6f} rad，目标 {target:.6f} rad，限位 {joint.range.tolist()} rad，越限 {worst:.6f} rad。'
    return [f"停止阶段 `{evidence['phase']}`，指令前后／横向／转速为 {command}。{detail} [原始现场]({p.name})"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    folder = (ROOT / args.run).resolve()
    if not folder.is_relative_to(ROOT):
        parser.error('Run must stay in the experiment directory')
    state = load(folder, 'state.json')
    contract = load(folder, 'contract.json')
    assert state and contract
    parent = Path(contract['parent_checkpoint'])
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == contract['parent_sha256']
    small = load(folder, 'small.json')
    old = load(folder, 'old_0500.json')
    new = load(folder, 'new_0000.json')
    best = load(folder, 'best_evaluation.json')
    ppo = load(folder, 'ppo_smoke.json')
    history = sorted(folder.glob('new_[0-9][0-9][0-9][0-9].json'))
    elapsed = state['elapsed_s']/60
    discarded = state.get('discarded_updates',0)
    lines = ['# 新版 16DOG 平地迁移结果', '',
             f"本轮累计运行 {elapsed:.1f} 分钟。{PHASE.get(state['phase'], state['phase'])}。正式 PPO 保留 **{state['iteration']}** 次更新。", '',
             f"站姿高度 {contract['stand_height_m']:.6f} m，模型总质量 {contract['total_mass_kg']:.1f} kg。使用新版几何、惯量、关节限位和网格碰撞，腿位置增益 80，轮速度增益 8，力矩上限 60／19 N·m。策略按关节名接线，沿用 53／56／16 维。原第 500 轮权重已核对 SHA-256。 [模型与权重合同](contract.json)", '']
    if discarded:
        lines += [f"首次正式运行在第 {discarded} 次更新后遇到指令采样空批次。修复后从源权重重新开始，已完成的预检和基线评测继续使用。这 {discarded} 次未纳入候选权重，但计入 500 次总预算。 [首次运行状态](preflight_attempt_state.json)", '']
    if small:
        cases = [row for rows in small['episodes'].values() for row in rows]
        full = sum(row['complete'] for row in cases)
        clipped = np.sum([row['clips_per_axis'] for row in cases if row['clips_per_axis'] is not None],axis=0)
        lines += [f"小指令预检完成 {full}/{len(cases)} 回合，{sum(r['fall'] for r in cases)} 次摔倒；各轴目标截断数为 {np.asarray(clipped).tolist()}，顺序为 FR、FL、RR、RL 的腿三轴，再按同序排四轮。逐帧轨迹包含实际关节角和轮地接触。 [预检指标](small.json) · [预检逐帧数据](small_7521.npz)", '']
    if ppo:
        lines += ['四环境完成两次 PPO 更新。保存重载后 Actor 和 Critic 输出逐值相同。正式训练从第 500 轮重新加载网络并初始化优化器。 [PPO 冒烟](ppo_smoke.json)', '']
    lines += fault_details(folder)
    lines += ['', '## 平地正式对照', '',
              '每种动作两种子共 32 回合。表中是前后／横向／转速平均绝对误差，单位 m/s、m/s、rad/s。切换在第 5 秒，两段各跳过首 1 秒，门槛 0.10／0.10／0.20。收腿要求在切换后 1 秒内左右前腿镜像差进入 8°，并保持至少 1 秒；每项需 31/32。', '',
              '|场景|旧模型第 500 轮|新版迁移起点|新版最佳已评估权重|', '|---|---|---|---|']
    groups = [entry['modes'] if entry else {} for entry in (old, new, best)]
    for name in NAMES:
        if any(name in outcomes for outcomes in groups):
            lines.append(f"|{NAMES[name]}|" + '|'.join(fmt(x.get(name)) for x in groups) + '|')
    if best:
        rows = best['modes']
        ok = [NAMES[k] for k,r in rows.items() if r['passed']]
        miss = [NAMES[k] for k,r in rows.items() if not r['passed']]
        lines += ['', f"新版最佳为迁移后第 **{best['iteration']}** 次更新。完整达标项为 {'、'.join(ok) or '无'}。仍待改善的项目为 {'、'.join(miss) or '无'}。 [最佳权重](best.pt) · [逐回合评测](best_evaluation.json)"]
        passed_full = sum(r['episodes'] - r['incomplete'] for r in rows.values())
        lines += [f"该检查点完成 {passed_full} 回合，摔倒 {sum(r['falls'] for r in rows.values())} 次，最大实际越限 {max(r['max_penetration_rad'] for r in rows.values()):.6f} rad。"]
        lines += ['候选检查点先通过完整运行、零摔倒、零实际越限筛选，再按基础动作通过数、总通过数、收腿缺口、速度超标量选择。']
    elif new:
        lines += ['', '目前没有通过零摔倒、零越限筛选的新版检查点。']
    if history:
        lines += ['', '历次评测 ' + ' · '.join(f'[{p.stem}]({p.name})' for p in history)]
    if old:
        lines += ['', '[旧模型逐回合数据](old_0500.json)']
    physics = state.get('training_physics')
    if physics:
        peak_leg, peak_wheel = physics['peak_leg_wheel_torque_nm']
        sat_leg, sat_wheel = physics['leg_wheel_saturation_fraction']
        lines += ['', f"正式训练逐物理子步统计中，腿／轮峰值力矩为 {peak_leg:.2f}／{peak_wheel:.2f} N·m，饱和样本占比 {sat_leg:.4%}／{sat_wheel:.2%}。最大实际关节越限 {physics['max_penetration_rad']:.6f} rad。 [训练状态](state.json)"]
    videos = sorted(folder.glob('*.mp4'))
    lines += ['', '## 回放', '']
    for video in videos:
        lines.append(f'- [{video.stem}]({video.name})')
    lines += ['', '在实验目录用 PowerShell 打开原生 MuJoCo 回放。', '', '```powershell',
              f"& .\\run.ps1 replay.py --run {folder.relative_to(ROOT).as_posix()} --tag {'best' if best else 'small'} --mode {'left_backward' if best else 'small_left'}", '```', '']
    (folder / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(folder / 'REPORT.md')


if __name__ == '__main__':
    main()
