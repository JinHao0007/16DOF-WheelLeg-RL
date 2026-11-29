# 发布目录复测（2026-11-29）

本次上传位置：`beifen`分支根目录`共用策略接口/`。

## 实际运行

从中文发布目录通过新相对路径入口运行，使用原项目已有Python3.12/CUDA依赖环境，
通过PYTHONPATH优先加载本包`src`、本包`vendor/mjlab/src`与本包`perception`。
没有重建/下载完整虚拟环境，不把这项检查描述为全新机器安装验收。

```powershell
$env:UNIFIED_PYTHON = 'F:\RC2027\16DOF-WheelLeg-RL\.venv\Scripts\python.exe'
.\run_project_python.ps1 -B tests/test_unified_contract.py
.\run_unified.ps1 --steps 100 --checkpoint-check --output logs/unified/publish_validation.json
```

- 回归：22项测试通过，见`publish_unit_tests.txt`。
- 仿真：flat、wall、lowbar分别4环境×100控制步通过，实际346/349/16维，50Hz控制、10Hz采样。
- 每个场景验证277条CPU/GPU射线、机器人自身排除、16次单关节路由、重复读取与局部reset。
- 质量25.1kg、力矩40/60/15N·m；无NaN、目标越界或实际限位穿透。
- checkpoint保存/重载输出一致；错误元数据、真实旧53维权重及额外全局动作裁剪被拒绝。
- 本包契约与原交付验收记录的观测、动作、机器人哈希一致。
- 4个PowerShell入口语法解析通过；MANIFEST.json覆盖所有交付文件，Git不转换行尾。

逐项数据见`publish_validation.json`。本次复测无学习循环；随机网络样品不代表运动能力。
旧53维turn.pt来自原MH，专门作为不兼容接口的拒绝测试夹具，旧MH目录没有修改。

## 中文路径问题修正

首次直接把CUDA临时目录放在中文包路径内，NVRTC报`invalid PCH directory`。
`environment.ps1`现自动选择最近的英文项目父目录，在其`.cache/unified-runtime/<目录身份>/`
下创建专用环境和缓存，再复测成功。源码/资产/报告仍留在请求的中文文件夹内。
整个仓库必须放在非C盘英文项目目录；没有合适英文项目目录时明确报错，不回落系统临时目录。

## 结果文件说明

`validation.json`、`checkpoint_validation.json`、`training_mode.json`、`performance_256.json`
以及`unit_tests.txt`、`legacy_compatibility.txt`来自原项目验收，按原始内容归档。
`publish_*`为本发布目录的新复测。JSON中的绝对路径保留采集来源，不是队友必须存在的路径。
`validation_random_network.pt`保留原回环随机样品；本次目录复测另在本地忽略的`logs/`生成自己的样品。
不上传虚拟环境、CUDA缓存、系统临时文件或大型训练运行日志。
