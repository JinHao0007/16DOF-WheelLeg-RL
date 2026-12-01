# 电机反馈共用接口：370 / 373 / 16，60 / 19 N·m

这是独立的接口与诊断交付，**没有训练出新的抬腿或30厘米过墙策略**。
旧346维目录和历史权重保持原参数；本目录使用用户确认的关节输出端最大扭矩：12个腿关节60N·m、4个轮19N·m。最大值不等于已核对的持续额定值。

## 快速验证

克隆整个仓库并切换到`beifen`，仓库应位于非C盘英文路径，例如`F:\code\wheelleg`。进入本目录：

```powershell
cd 共用策略接口\电机反馈370_v2
# 首次使用：Python3.12，NVIDIA GPU及CUDA12.8兼容驱动
.\setup_env.ps1
# 也可指定兼容的已有解释器，不需要再次下载CUDA依赖
# $env:UNIFIED_PYTHON = 'F:\your_env\.venv\Scripts\python.exe'

# 文件完整性与34项测试
.\run_project_python.ps1 -PythonArguments @('-B','tools/verify_delivery.py')
.\run_project_python.ps1 -PythonArguments @('-B','-m','unittest','discover','-s','tests','-p','test_*.py','-v')
# 平地、3cm墙各4环境40步、2次PPO接口更新，以及旧346维场景检查
.\run_motor_load_v2.ps1 smoke --num-envs 4 --steps 40 --ppo-updates 2 --output logs/first_smoke
# 固定轮速的平地/12cm墙诊断，各8秒；不进行策略学习
.\run_project_python.ps1 -PythonArguments @('-B','tools/probe_motor_load_v2.py','--output','logs/first_probe')
```

输出目录必须是尚不存在的新目录，不覆盖已有记录。源码、资产、mjlab运行源码均在本目录；启动器不依赖原作者的F盘绝对位置。
Windows CUDA需要英文编译路径，环境脚本在最近的英文项目祖先目录中建立`.cache/unified-runtime/<目录身份>`，缓存和可选虚拟环境仍留在非C盘仓库内。报告保存在本目录的`logs/`。
本包发布前使用已有兼容解释器验证；安装脚本未重新下载整套CUDA依赖。

## 固定布局与契约

| 字段 | actor Python切片 | 含义 |
|---|---|---|
| 原346维 | `[0:346]` | 原统一本体、感知字段，顺序和缩放保持一致 |
| motor_torque | `[346:362]` | 12腿+4轮的有符号电机输出力矩，除以60/19，裁剪±1，8Hz递归低通 |
| wheel_speed_target | `[362:366]` | 上一控制区间实际轮速目标，延迟/两抽头平滑/限幅之后，除以20rad/s |
| wheel_blockage | `[366:370]` | 四轮持续疑似受阻0/1，不是碰墙真值 |

critic前370维按相同字段排列，但原本体字段保持无噪声版本；末尾`[370:373]`为机身线速度×2。
12腿按FR、FL、RL、RR各hip/thigh/calf，最后4轮按FR、FL、RL、RR。

观测`U-370-Load-v2`、动作`A-16-v2`、机器人`MXZ-60-19-v1`。控制50Hz，物理200Hz；感知沿用原10Hz帧缓存。
参考角前腿0/+45/−90度、后腿0/−45/+90度。小腿物理范围前腿`[-2.7,-1.21]`、后腿`[1.21,2.7]rad`。
动作前12维位置、后4维轮速；缩放0.125/0.25/0.25rad和10rad/s，轮目标±20rad/s；原延迟和两抽头FIR不变。
PD：hip/thigh80/3.5，calf150/3.5，轮速度增益1。不得再施加全局±1动作裁剪，也不锁轮。

`assets`中的源XML和冻结的`wheelleg_unified`保留历史值。**v2的实际60/19Nm通过独立实例配置生成，并核对编译后的执行器**；直接打开源XML不是本v2物理配置。

## 队友接入

```python
from wheelleg_motor_load_v2 import (
    apply_unified_actions, apply_motor_load_obs,
    validate_action_contract, validate_motor_load_contract,
    get_obs_spec, get_action_spec, get_robot_spec,
)
from wheelleg_motor_load_v2.checkpoints import MotorLoadRunner

# cfg是基于本包MXZ场景构造的50Hz环境配置。
apply_unified_actions(cfg)
apply_motor_load_obs(cfg)
# 构建env后校验；专用任务不能自行重排或缩放字段。
validate_action_contract(env)
validate_motor_load_contract(env)
# 使用MotorLoadRunner保存/加载，以检查版本、哈希和实际网络形状。
```

最小诊断场景：`wheelleg_motor_load_v2.tasks.make_task(height=0.,num_envs=4,training=False)`。
需要通过mjlab注册表加载时显式调用`wheelleg_motor_load_v2.tasks.register_tasks()`，注册`Robot-16DOF-MotorLoad-Flat-v2`和`Robot-16DOF-MotorLoad-Wall3cm-v2`。
示例网络actor370→512→256→128→16、critic373→512→256→128→1。网络尺寸本身不代表能力。

## 受阻检测与硬件输入

默认50Hz，力矩阈值开启1.5Nm/释放0.9Nm，轮速落后比例开启0.5/释放0.3，持续0.08s确认、0.04s释放，目标变化后等待0.12s。
这些是待标定的工程默认值，不随最大力矩上限自动同比放大。速度目标小于1rad/s或无运动指令时不建立受阻提示。
仿真的`qfrc_actuator`是电机输出，与理想速度伺服误差有关，不是独立的墙面阻力测量；坡面/制动可能误触发，空转碰墙可能漏报，整机被挡住时后轮也可能受阻。
检测器只生成观测，不覆盖策略动作，不会自动命令抬腿。

硬件可用`ExternalMotorFeedback`，输入按同一顺序的关节端有符号Nm、实际应用的轮速目标、实测轮速与运动指令。
电流转力矩的系数、减速比、效率和正负方向由硬件适配器核对，不能直接拿未标定电流代替Nm。
反馈需带同一时钟的采集时间，重复时间戳不重复计时；超过0.10s、未来或缺失反馈会报错，运行端必须停止策略推进并交给自身停车控制器。
新增反馈暂未模拟硬件噪声与驱动通讯延迟，不声明实机适配完成。

## 结果与边界

实测报告见[验收记录](docs/VALIDATION.md)，三个完整机器契约在`docs/contracts/`，示意曲线见[受阻信号曲线](results/motor_load_probe.png)。
`results/*_interface_only.pt`仅用于保存恢复样品，明确`trained_lift_policy=false`，不用于展示已学习的越障动作。
旧53维、346维、370维v1及错误机器人契约均不得直接加载到v2；尺寸相同也不代表兼容，不修改标签绕过校验。
本次未实现后腿滑墙奖励、未完成30cm能力训练、未复测抗干扰。后续按“前腿主动抬轮、后腿依次抬膝、小腿受控滑墙”另行验证。
许可证和第三方源码声明保留于本目录及`vendor/mjlab/`。
