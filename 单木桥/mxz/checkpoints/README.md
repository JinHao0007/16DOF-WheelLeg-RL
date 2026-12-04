# 单木桥 MXZ 阶段权重（Robot-SingleBeam-RC-v0）

五段阶梯训练，每段 1000 次迭代（PPO，2048 并行环境，50 Hz 控制）。
文件名前缀是 `BEAM_STAGE`，数字是 mjlab 的迭代号（续训会在断点上继续累加）。

| 权重文件 | 阶段 | 桥高 × 桥宽 | 迭代 | 过桥率 crossed | 轮子支撑 | 1/2 足着地 | key 结论 |
|---|---|---|---|---|---|---|---|
| `flat_model_999.pt` | flat | 平地 | 0–999 | — | — | — | 学会听 0.40–0.90 m/s 速度指令：`error_vel_xy 0.150`，平均周目 379 步 |
| `low_model_1998.pt` | low | 1.4 cm × 58.5 cm | 999→1998 | ≈1.00（每回 goals 4.58） | 0.574 | 0.000 | 第一次真正爬上桥并走完；`error_vel_xy 0.124` |
| `mid_model_2997.pt` | mid | 4.9 cm × 46.4 cm | 1999→2997 | **0.991** | 0.754 | 0.044 | 高度翻倍后仍然稳，横向开始收窄 |
| `full_model_3996.pt` | full | 9.5 cm × 40.4 cm | 2997→3996 | **0.948** | 0.78 | 0.087 | 接近规则尺寸，出现少量侧翻（0.087/回） |
| `final_model_4995.pt` | final | **10 cm × 40 cm（规则尺寸）** | 3996→4995 | **1.000** | 0.813 | 0.000 | 最终策略：零侧翻、零落地、零磨蹭，平均 397 步（7.9 s）走完 3 m |

`final_model_4995.pt` 的完整判读（TensorBoard 末值）：

- `Episode_Metrics/crossed = 1.0000`、`progress = 1.0000`
- `Episode_Metrics/wheel_support = 0.8133`
- `Episode_Termination/` 全部为 0：`fell_off_side`、`fell_low`、`half_feet_on_floor`、
  `bad_orientation`、`base_ground_contact`、`stalled`、`time_out`
- `Episode_Termination/goal_reached = 5.67`（每回合都成功）
- `Metrics/twist/error_vel_xy = 0.312`、`error_vel_yaw = 0.193`

## 怎么用

回放（viser 窗口里看机器人自己走 10 cm 桥）：

```powershell
.\run_play.ps1 --checkpoint-file checkpoints\final_model_4995.pt
```

继续训练（例如把这段再练 1000 轮）：

```powershell
$env:BEAM_STAGE = 'final'
.\run_train.ps1 --agent.resume True `
  --agent.load_run <本次新建的 run 目录名> `
  --agent.load_checkpoint model_4995.pt --agent.max-iterations 1000
```

注意：`--agent.resume` 需要 mjlab 的 run 目录结构（`model_*.pt` + `params/`），
所以权重请放回 `logs/rsl_rl/robot_single_beam_rc/<run名>/` 再用，本目录只做长期存档。