# 新狗直行转弯

新版 16DOG 的 `mxz_03` 平地训练结果。第 200 次 PPO 更新通过正式仿真验收，13 个场景各 32 回合，共 416 回合，零摔倒、零实际关节越限。四种转后直行的前腿恢复均为 32/32。 [验收报告](REPORT.md)

直行和倒车时，四腿保持 45°／90° 参考站姿，车轮驱动。原地转向时四轮速度目标为零，由策略控制腿迈小步。退出转向后，腿部目标在 0.3 秒内回到参考站姿，轮速目标逐步恢复。

## 回放

- [站立、原地左转、停车](replays/model_0200_left08_start_stop.mp4)
- [站立、原地右转、停车](replays/model_0200_right08_start_stop.mp4)
- [直行 0.8 m/s](replays/model_0200_forward08.mp4)
- [右转后接前进](replays/model_0200_right_forward.mp4)

本机装有 MuJoCo 3.8.1 和 NumPy 时，在本目录运行下列命令即可打开原生窗口。默认选择验收权重的左转回放，窗口会循环播放已记录的仿真状态。

```powershell
python -B .\play.py
python -B .\play.py --mode right08_start_stop
python -B .\play.py --mode forward08
python -B .\play.py --list
```

用 `--tag adapted_0000` 查看迁移后、微调前的同场景回放。原生回放加载压缩保存的原验收模型 `model.mjb.gz`。同时附上仿真源 MJCF 和网格，供查看和接入。报告也提供参考 MXZ、直接迁移和微调策略的三方对照视频。 [模型文件](model) · [全部回放](replays)

## 权重和接线

`best.pt` 是第 200 次更新的完整 PPO 检查点。`latest.pt` 是同轮次训练结束保存的检查点，`adapted_0000.pt` 用于保留微调前的对照。Actor 输入 53 维，Critic 输入 60 维，动作 16 维。运行时配套使用混合控制器、关节名映射和轮速标定。 [权重](weights) · [控制器](source/mxz_walk_turn/controller.py) · [训练契约](evaluation/contract.json) · [关节映射](evaluation/mapping.json) · [轮速标定](evaluation/calibration.json)

`source/` 保留原训练和评测模块，供查看控制逻辑和接回原工程。原训练入口还依赖 `URDF-DOG/flat`、`wheelleg_unified`、新版源模型以及参考 MXZ 权重。上面的回放入口只需本目录与 MuJoCo、NumPy。 [原训练入口](source/mxz_walk_turn/experiment.py) · [逐回合数据](evaluation/model_0200.json)

微调起点来自参考提交的 `model_1795.pt`。 [MXZ 参考提交](https://github.com/JinHao0007/16DOF-WheelLeg-RL/tree/7f97d153240c22f796c80421e77bf0a86dc0e6f2/%E7%AB%99%E7%AB%8B%E8%A1%8C%E8%B5%B0%E8%BD%AC%E5%BC%AF/mxz) · [文件校验和](SHA256SUMS)
