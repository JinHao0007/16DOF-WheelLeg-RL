# 共用策略接口：U-346-v1 / A-16-v1

2026-11-29交付。目标为后续“一个模型完成八项障碍”提供同一套观测、动作和机器人身份契约。
本文件夹包含可独立运行的接口源码、MXZ资产、三种示例、验证工具和本次验收记录。
**本次没有训练八项策略。`results/validation_random_network.pt`只是随机网络的保存加载样品。**

## 先运行起来

克隆仓库并切换到`beifen`，进入本文件夹；整个仓库应位于F盘或其他非C盘。
Windows PowerShell，Python3.12，NVIDIA GPU与支持CUDA12.8的驱动：

```powershell
git switch beifen
cd 共用策略接口
# 首次安装：依赖、虚拟环境、临时目录、缓存都留在非C盘项目内
.\setup_env.ps1
# 若Python没有注册到py启动器，可指定实际解释器
# .\setup_env.ps1 -Python 'F:\Python312\python.exe'

# 22项回归检查
.\run_project_python.ps1 -B tests/test_unified_contract.py
# 检查下载后的源码、资产和契约文件字节是否完整
.\run_project_python.ps1 -B tools/verify_delivery.py
# 平地、30cm高墙、低杠，各4环境100步，并验证checkpoint严格保存加载
.\run_unified.ps1 --steps 100 --checkpoint-check
# 训练模式接口检查：噪声、随机延迟；不执行学习循环
.\run_unified.ps1 --training --task flat --num-envs 4 --steps 100 --output logs/unified/training_mode.json
# 原生MuJoCo窗口：零动作参考姿态展示；不是已训练的过墙能力
.\run_unified.ps1 --viewer --task wall --steps 0
```

若已有兼容依赖环境，可跳过安装，当前终端设置：

```powershell
$env:UNIFIED_PYTHON = 'F:\你的环境\.venv\Scripts\python.exe'
.\run_unified.ps1 --steps 100 --checkpoint-check
```

所有启动脚本均从自身路径定位，不依赖原作者的F盘项目位置或发布缓存。
Windows CUDA编译器不能读取中文PCH/缓存/头文件目录，因此脚本自动将虚拟环境与缓存放到最近英文项目父目录下的`.cache/unified-runtime/<目录身份>/`。
例如克隆到`F:\code\wheelleg`时，运行文件落在`F:\code\wheelleg\.cache/`，源码仍在`共用策略接口/`，报告仍在本包`logs/`。
请将仓库本身放在非C盘英文路径；如果从本包向上找不到英文项目目录，脚本会报错，不会退回C盘或磁盘根目录。
`environment.ps1`将本包`src`、`vendor/mjlab/src`和感知参考目录加入PYTHONPATH，使用附带的mjlab源码。
不要在此文件夹运行旧工程的`uv sync`，也无需另行安装PyPI mjlab来替换附带源码。
独立环境的安装步骤已提供；发布前实际复测使用已有相同依赖环境，没有重复下载CUDA依赖。

## 接口与限制

- actor=346、critic=349、动作=16、控制50Hz、地图和净空10Hz。
- 按FR、FL、RL、RR明确命名排序；前12维腿位置，后4维轮速。
- 45°/90°参考角；小腿前腿[-2.7,-1.21]、后腿[1.21,2.7]rad。
- MXZ装配质量25.1kg，hip/thigh、calf、wheel力矩40/60/15N·m。
- 统一动作包含限幅、0～2步分组延迟和两抽头平滑；禁止全局±1二次动作裁剪或专项锁轮。
- checkpoint写入观测/动作/机器人契约哈希，加载同时核对实际网络形状；旧53维策略不能直接加载。
- 10N接触阈值、8cm突变等是本次冻结的实现默认值，不宣称已逐项核对团队旧330维实现。
- 外部感知全无效或超时0.3秒必须暂停策略推进，具体硬件停车控制器需由运行端实现。

详细使用和队友接入代码：[接口说明](docs/UNIFIED_POLICY_INTERFACES.md)。
测试方法、实测性能和限制：[验收报告](docs/UNIFIED_INTERFACE_VALIDATION.md)。
后续八项联合训练必须使用`apply_unified_actions`、`apply_unified_obs`及`UnifiedRunner`，不能各场地私改接口。

## 内容导航

| 路径 | 用途 |
| --- | --- |
| `src/wheelleg_unified/` | 共用编码核心、GPU实现、mjlab适配、统一动作、checkpoint校验 |
| `assets/unified_mxz/` | 实际用到的MXZ XML和网格，SOURCE.json记录来源 |
| `assets/16dof/training_zero.json` | 45°/90°软件参考角及小腿限位 |
| `perception/` | 原有无ROS感知参考实现；单元测试逐项对照 |
| `vendor/mjlab/` | 本次实际验证用的mjlab1.4.0运行源码与Apache-2.0许可证 |
| `tests/`、`tools/` | 接口回归与真实GPU仿真验收入口 |
| `docs/contracts/` | 机器可读观测、动作、机器人契约 |
| `docs/specs/` | 用户提供的统一维度方案原文存档 |
| `results/` | 本次原始验收JSON、文字记录、随机网络回环样品 |
| `checkpoints/mxz_robust/final_500_500_plane_eval/turn.pt` | 原MH旧53维检查夹具，仅验证新加载器会拒绝旧接口；不是新策略 |
| `MANIFEST.json` | 所有交付文件SHA256与契约身份；发布后可逐文件复核 |

原MH发布目录`../站立行走转弯/MH/`保持不变。本包不自动迁移MH，也不提供新训练的运动权重。
本次历史结果从原项目`logs/unified/`归档到`results/`；再次运行会在本包`logs/unified/`生成新结果。
原始JSON保留采集电脑绝对路径作为来源记录，该路径不是运行依赖。

## 已完成验证

22项回归通过；平地/高墙/低杠真实reset/step通过；CPU/GPU射线对照、局部reset、10Hz保持、噪声/延迟和checkpoint严格回环通过。
256环境×1000控制步约9871环境步/秒；当时设备整体显存约1641MiB，包含桌面等其他GPU使用。
计时没有策略推理或梯度更新，不等同PPO训练速度，也没有承诺2048环境容量。
独立发布目录的复测结果见`results/PUBLISH_VALIDATION.md`。

## 依赖来源

`requirements.txt`记录本机验证过的运行库版本。Torch先从CUDA12.8源安装；mjlab直接使用本包源码。
原mjlab的元数据要求mujoco-warp>=3.8.0.3，本次实际验证运行的是3.8.0.2；本包按实际运行版本固定，并通过PYTHONPATH运行相同源码，不宣称它满足原元数据解析条件。
没有执行完整新环境安装验收；运行中若替换MuJoCo/Warp/mjlab版本，须重新验收。
机器人来自MH对应MXZ提交`7f97d153240c22f796c80421e77bf0a86dc0e6f2`；地形源自`87bb82ea95488b877dfe8bd10c612eca8cfe0448`，高墙上限明确为30cm。
`docs/DEPENDENCIES_SOURCE.md`保留原工程依赖来源及mjlab补丁说明。
