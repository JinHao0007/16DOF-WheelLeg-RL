# 16DOF 轮腿 · 单木桥（2027 RC）

2027 RoboCon 足式机器人挑战赛「单木桥」障碍的强化学习工程。任务名
`Robot-SingleBeam-RC-v0`，遵循团队公共策略接口 `U-346-v1` / `A-16-v1`。

- 机器人：MXZ 16DOF 轮腿，25.1 kg，轮半径 83.9 mm，轮距 412.2 mm，轴距 600 mm，
  参考站姿（前腿 thigh +45°/calf −90°，后腿 −45°/+90°）base 高 336.2 mm。
- 力矩：hip/thigh 40、calf 60、wheel 15 N·m；PD：80/3.5、小腿 150/3.5、轮 1.0。
- 动作 16 维、控制 50 Hz；观测 actor 346 / critic 349（10 Hz 感知）。

## 障碍规格（2027 规则）

| 项 | 规则值 |
|---|---|
| 桥长 | 3000 mm |
| 桥宽 | 400 mm |
| 桥高 | 100 mm（训练从 20 mm 起爬坡） |
| 表面 | 绿色水性漆，无护栏，地面平整 |

**关键几何事实**：轮胎宽 54 mm，站姿下轮胎内缘 \|y\|≈179 mm < 桥面半宽 200 mm。
所以四轮默认能压住桥面各约 21 mm 宽的条带，横向容差 ±2 cm；这就是本任务的
主要难点——不是爬高，而是「保持中线」。

## 目录

```
src/robot/
  naming.py            关节/几何命名与场地常量（转发 mxz.naming）
  robot_cfg.py         机器人实体配置（转发 mxz.robot_cfg，训练时被统一接口替换）
  terrains/beam.py     RCSingleBeamTerrainCfg：3 m x 0.4 m x 2~10 cm 桥
  mdp/beam.py          进度追踪、支撑奖励、8 条终止、课程
  config/env_cfgs.py   环境总装（五阶段 BEAM_STAGE）
  config/rl_cfg.py     PPO 超参（1000 迭代 / 存盘 100）
scripts/{train,play}.py
tools/                 13 个自检/分析脚本（见下）
assets/                统一接口资产（含 MXZ URDF/net）
16DOF-URDF             -> assets/unified_mxz/16DOF-URDF 的目录联接
single_map/            旧版场地调查素材（仅参考，规则与其不符，勿用于训练）
```

## 训练

```powershell
# 阶段 1：平地，先学会稳定直走
$env:BEAM_STAGE='flat'; .\run_train.ps1

# 之后依次 low -> mid -> full -> final（每阶段 1000 迭代）
```

阶段与难度（每阶段一个**固定**难度，阶梯由阶段本身承担）：

| BEAM_STAGE | difficulty | 桥高 | 桥宽 | lin_vel_x |
|---|---|---|---|---|
| flat | 0 | 无桥 | — | 0.40–0.90 |
| low | 0.35 | 1.4 cm | 58.5 cm | 0.35–0.70 |
| mid | 0.70 | 4.9 cm | 46.4 cm | 0.35–0.70 |
| full | 0.90 | 9.5 cm | 40.4 cm | 0.35–0.70 |
| final | 1.00 | 10.0 cm | 40.0 cm | 0.35–0.72 |

flat 阶段没有桥，`fell_off_side` / `half_feet_on_floor` / `fell_low` 三条规则终止
自动关闭（否则平地就判违规）。

### 两条踩坑记录（都已修，后来者别再踩）

1. **阶段内不再跑地形等级课程**。等级提升时会改写 `terrain.env_origins` 却不传送
   机器人，`x_rel` 突然跳变，既让 `just_crossed` 误触发（实测 `goal_reached`
   4.79/ep 而 `crossed` 只有 0.0023），等级索引还会越界触发
   `CUDA error: device-side assert triggered`。
2. **过桥类指标必须用 `reduce="last"`**。`crossed` 是「周目结束时的状态」，按步
   平均会被摊成 `1/步数`（实测恒等于 1/458 ≈ 0.0022），看起来像从没过桥，
   其实每个周目都过。改成 `reduce="last"` 后同一策略显示 0.99。

## 回放

```powershell
.\run_play.ps1 -checkpoint logs\robot_single_beam_rc\<时间戳>\model_1000.pt
```

固定 10 cm 桥、1 个环境、无噪声、无课程，用 viser 网页看实时画面。

## 训练前自检

```powershell
python tools\train_preflight.py        # 7 项全跑，含 1 迭代 PPO smoke
python tools\train_preflight.py --quick
```

已全部 PASS：观测 346/349、桥尺寸与规则一致、参考站姿能站上三种桥高、
执行器 40/60/15、环境契约 25.1 kg、配置、PPO 迭代。

## 规则校核结论（相对旧 `single_map`）

旧版 `single_map/venue` 把桥宽 0.40→0.32、桥高 0.06→0.10 用同一个 difficulty
反向绑定，取不到「400 mm 宽 + 100 mm 高」的比赛设置；本工程重新实现：桥高、桥宽
各自随难度插值，`final` 阶段正好落在规则尺寸 400 mm × 100 mm。

宽度之所以也要插值：轮距 0.4122 m 比规则桥宽 0.40 m 还宽，四轮不可能同时踩上桥面。
低阶段先用 58 cm 宽桥让策略学会「上桥 + 走完」，再逐阶段收窄到 40 cm 学「窄桥配平」。

## 训练结果（2026-12-05）

五段阶梯共 5000 次迭代，每段 1000 次、2048 并行环境：

| 阶段 | 桥高 × 桥宽 | 过桥率 crossed |
|---|---|---|
| flat | 平地 | — |
| low | 1.4 cm × 58.5 cm | ≈1.00 |
| mid | 4.9 cm × 46.4 cm | 0.991 |
| full | 9.5 cm × 40.4 cm | 0.948 |
| **final** | **10 cm × 40 cm（规则尺寸）** | **1.000** |

最终策略 `final_model_4995.pt`：零侧翻、零落地、零磨蹭，平均 397 步（7.9 s）
走完 3 m 桥，`wheel_support 0.813`。五段权重存在 `checkpoints/`，判读见
`checkpoints/README.md`。

## 在共享仓库里怎么跑（模型复用）

仓库版**不重复保存 59 MB 的 URDF**：模型已在 `站立行走转弯/mxz/16DOF-URDF`，
首次运行前建一次目录联接即可：

```powershell
python tools\link_assets.py     # 建 assets\unified_mxz\16DOF-URDF 联接
python tools\train_preflight.py --quick
.\run_play.ps1 --checkpoint-file checkpoints\final_model_4995.pt
```

`link_assets.py` 找不到仓库模型时会退回复制本机
`共用策略接口/assets/unified_mxz/16DOF-URDF`。