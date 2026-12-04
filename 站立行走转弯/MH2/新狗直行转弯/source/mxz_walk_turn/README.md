# 16DOG 的 MXZ 混合控制

训练和回放使用本机已有的 Windows Python、MuJoCo、mjlab 和 RSL-RL。参考资产来自 `7f97d153240c22f796c80421e77bf0a86dc0e6f2`，模型使用新版 16DOG 的惯量、轮网格和关节限位。完成的实验见 [mxz_03 报告](runs/mxz_03/REPORT.md)。

从 `F:\RC2027\16DOG-URDFxiugaiban\experiments\transfer_flat` 执行。运行结果写入本实验目录，启动脚本沿用 F 盘共享的仿真缓存。

```powershell
& .\run.ps1 ../mxz_walk_turn/experiment.py --output runs/mxz_new --reference-run runs/mxz_03
& .\run.ps1 ../mxz_walk_turn/play.py --run runs/mxz_03 --tag model_0200 --mode right_forward
& .\run.ps1 ../mxz_walk_turn/results.py --run runs/mxz_03 --videos
```

`best.pt` 对应报告所选的检查点。使用时需要同时加载 `controller.py` 中的混合控制、观测映射和 `calibration.json`，网络只负责转向腿部动作。`model.mjb` 与 `*_replay.npz` 可直接做本机 MuJoCo 状态回放。
